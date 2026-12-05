//! Tree-aligned vector columns: a compaction bootstraps the namespace tree
//! from its postings, a flush assigns to its leaves, a later compaction
//! merges by leaf, and every such segment still reads as an ordinary one.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use kosha_core::{Bm25Params, DocumentId, Field, Footer, SegmentId};
use kosha_segment::{
    KnnRefill, KnnSegmentRanking, SegmentReader, SegmentWriter, VectorSeedPosting, VectorTreePlan,
};
use kosha_vector_spfresh::hierarchy::VectorTree;

const DIM: usize = 16;

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("kosha-vector-tree-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn noise(seed: u64, n: usize) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

fn vector(i: u64) -> Vec<f32> {
    let centre = noise(1_000_000 + i % 40, DIM);
    centre
        .iter()
        .zip(noise(i, DIM))
        .map(|(c, j)| c + 0.3 * j)
        .collect()
}

fn write(
    dir: &Path,
    ids: impl IntoIterator<Item = u64>,
    plan: Option<VectorTreePlan>,
    seeds: Vec<Vec<VectorSeedPosting>>,
) -> (Footer, Option<Arc<VectorTree>>) {
    let mut w = SegmentWriter::new(SegmentId("t".into()), dir.to_path_buf());
    if let Some(plan) = plan {
        w = w.with_vector_tree("emb", plan);
    }
    for i in ids {
        w.add_document(
            DocumentId(format!("doc-{i:05}")),
            vec![
                Field::text("body", format!("d {i}")),
                Field::vector("emb", vector(i)),
            ],
        );
    }
    for group in seeds {
        w.seed_vector_postings("emb", group);
    }
    let written = w.vector_trees_written();
    let footer = w.finalize(Bm25Params::default()).unwrap();
    let tree = written.lock().unwrap().get("emb").cloned();
    (footer, tree)
}

/// `dir`'s postings as compaction seeds, doc_seqs shifted by `offset`.
fn seeds(dir: &Path, offset: u32) -> Vec<VectorSeedPosting> {
    let reader = SegmentReader::open(dir.to_path_buf()).unwrap();
    let layout = reader.vector_posting_layout("emb").unwrap().unwrap();
    let leaves = SegmentReader::vector_posting_leaves(dir, reader.footer(), "emb").map(|l| l.1);
    layout
        .postings
        .into_iter()
        .enumerate()
        .map(|(i, p)| VectorSeedPosting {
            centroid: p.centroid,
            doc_seqs: p.doc_seqs.iter().map(|d| d + offset).collect(),
            dropped: 0,
            leaves: leaves.as_ref().map_or_else(Vec::new, |l| l[i].clone()),
        })
        .collect()
}

fn meta(footer: &Footer) -> &kosha_core::VectorFieldMeta {
    &footer.vector_fields.as_ref().unwrap()[0]
}

#[test]
fn bootstrap_flush_and_compaction_keep_postings_keyed_by_leaf() {
    // A compaction with no tree yet: its postings become version 1's leaves.
    let base = temp_dir("base");
    let plan = |tree: Option<Arc<VectorTree>>, rebalance| VectorTreePlan { tree, rebalance };
    let (footer, tree) = write(&base, 0..3_000, Some(plan(None, false)), vec![]);
    let tree = tree.expect("bootstrap writes a tree");
    assert_eq!(meta(&footer).tree_version, Some(1));
    assert!(meta(&footer).tree_object);
    let (version, leaves) = SegmentReader::vector_posting_leaves(&base, &footer, "emb").unwrap();
    assert_eq!(version, 1);
    let expected: Vec<Vec<u32>> = (0..tree.leaf_count() as u32).map(|i| vec![i]).collect();
    assert_eq!(leaves, expected);
    let stored = SegmentReader::vector_tree(&base, &footer, "emb")
        .unwrap()
        .unwrap();
    assert_eq!(stored.leaf_ids(), tree.leaf_ids());
    assert_eq!(stored.parts().levels.len(), tree.parts().levels.len());
    for &leaf in tree.leaf_ids() {
        let (a, b) = (
            stored.leaf_centroid(leaf).unwrap(),
            tree.leaf_centroid(leaf).unwrap(),
        );
        assert!(a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5));
    }
    // Every leaf is a posting here, so the object holds no leaf centroids.
    let tree_bytes = std::fs::metadata(base.join("vector.tree")).unwrap().len() as usize;
    assert!(
        tree_bytes < tree.leaf_count() * DIM * 4,
        "{tree_bytes} bytes"
    );

    // A flush assigns to the tree's leaves: centroids are leaf centroids and
    // the segment carries no tree object.
    let flush = temp_dir("flush");
    let (footer, _) = write(
        &flush,
        3_000..3_150,
        Some(plan(Some(Arc::clone(&tree)), false)),
        vec![],
    );
    assert_eq!(meta(&footer).tree_version, Some(1));
    assert!(!meta(&footer).tree_object);
    assert!(!flush.join("vector.tree").exists());
    let (_, flush_leaves) = SegmentReader::vector_posting_leaves(&flush, &footer, "emb").unwrap();
    let reader = SegmentReader::open(flush.clone()).unwrap();
    let layout = reader.vector_posting_layout("emb").unwrap().unwrap();
    assert_eq!(layout.postings.len(), flush_leaves.len());
    let parent = |leaf: u32| {
        let parts = tree.parts();
        parts.leaf_parent[parts.leaf_ids.iter().position(|&l| l == leaf).unwrap()]
    };
    for (p, leaves) in layout.postings.iter().zip(&flush_leaves) {
        if let [leaf] = leaves.as_slice() {
            let c = tree.leaf_centroid(*leaf).unwrap();
            let err: f32 = p.centroid.iter().zip(c).map(|(a, b)| (a - b).abs()).sum();
            assert!(err < 1e-4, "a one-leaf posting is centred on its leaf");
        }
        assert!(leaves.iter().all(|&l| parent(l) == parent(leaves[0])));
    }
    assert!(
        flush_leaves.iter().any(|l| l.len() > 1),
        "150 vectors over the tree's leaves leave some too small to stand alone"
    );

    // Routed through the tree, the flush segment answers a planned probe.
    let q = vector(3_123);
    let mut unit = q.clone();
    kosha_vector_spfresh::normalize_in_place(&mut unit);
    let routed = tree.route(&unit, 8);
    let remap = tree.remap(&flush_leaves).unwrap();
    let candidates = remap.postings_for(&routed.leaves);
    let ranking = KnnSegmentRanking::from_candidates(
        flush_leaves.len(),
        &candidates,
        f32::INFINITY,
        candidates.len(),
    );
    let (hits, probed) = reader
        .knn_search_planned_fetching(
            "emb",
            &q,
            5,
            &ranking,
            None,
            KnnRefill::BudgetedSegments,
            None,
        )
        .unwrap()
        .unwrap();
    assert_eq!(probed, candidates.len());
    assert_eq!(hits[0].0, 123, "the query's own document is found");

    // Compaction of both: merge by leaf, LIRE splits the doubled leaves.
    let out = temp_dir("out");
    let (footer, next) = write(
        &out,
        0..3_150,
        Some(plan(Some(Arc::clone(&tree)), true)),
        vec![seeds(&base, 0), seeds(&flush, 3_000)],
    );
    let next = next.unwrap();
    assert!(meta(&footer).tree_object);
    assert_eq!(meta(&footer).tree_version, Some(next.version()));
    let (_, out_leaves) = SegmentReader::vector_posting_leaves(&out, &footer, "emb").unwrap();
    assert!(out_leaves.iter().flatten().all(|l| next.contains_leaf(*l)));
    assert_eq!(
        out_leaves.iter().collect::<HashSet<_>>().len(),
        out_leaves.len()
    );
    let reader = SegmentReader::open(out.clone()).unwrap();
    let layout = reader.vector_posting_layout("emb").unwrap().unwrap();
    let mut all: Vec<u32> = layout
        .postings
        .iter()
        .flat_map(|p| p.doc_seqs.clone())
        .collect();
    all.sort_unstable();
    assert_eq!(all, (0..3_150).collect::<Vec<_>>());
    // The v1 flush segment still resolves under the new tree.
    assert!(next.remap(&flush_leaves).is_some());
    // And it reads as an ordinary segment.
    assert!(reader.knn_search(&q, 5, 16).unwrap().is_ok());
}

#[test]
fn a_tree_of_another_dimension_is_ignored() {
    let dir = temp_dir("dim");
    let other = VectorTree::from_leaves(
        DIM + 1,
        Default::default(),
        vec![(0, vec![1.0; DIM + 1])],
        1,
    )
    .unwrap();
    let plan = VectorTreePlan {
        tree: Some(Arc::new(other)),
        rebalance: false,
    };
    let (footer, tree) = write(&dir, 0..500, Some(plan), vec![]);
    assert!(tree.is_none());
    assert_eq!(meta(&footer).tree_version, None);
    assert!(!dir.join("vector.leaves").exists());
}
