//! Tree-aligned segments end to end: a full compaction bootstraps the
//! namespace vector tree, later flushes assign to its leaves, and a kNN
//! routed through the tree finds what the default planner finds.

use std::collections::HashSet;

use kosha_core::{Document, DocumentId, Field, KnnQuery, Manifest, NamespaceId, SearchQuery};
use kosha_query::Searcher;
use kosha_write::{CompactOptions, Indexer};

const DIM: usize = 16;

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

fn vector(i: usize) -> Vec<f32> {
    let centre = noise(1_000_000 + (i % 50) as u64, DIM);
    centre
        .iter()
        .zip(noise(i as u64, DIM))
        .map(|(c, j)| c + 0.25 * j)
        .collect()
}

fn append(idx: &Indexer, ns: &NamespaceId, range: std::ops::Range<usize>) {
    let docs: Vec<Document> = range
        .map(|i| Document {
            id: DocumentId(format!("doc-{i:05}")),
            fields: vec![Field::vector("emb", vector(i))],
        })
        .collect();
    idx.index_documents(ns.clone(), docs).unwrap();
    idx.flush_namespace(ns).unwrap();
}

fn commit(idx: &Indexer, ns: &NamespaceId) -> Manifest {
    let (_, manifest) = idx.prepare_publication(ns).unwrap().unwrap();
    idx.acknowledge_manifest(ns, &manifest).unwrap();
    manifest
}

fn query(vector: Vec<f32>) -> SearchQuery {
    let mut query: SearchQuery =
        serde_json::from_value(serde_json::json!({"query_text": "", "max_results": 10})).unwrap();
    query.knn = Some(KnnQuery {
        query_text: None,
        embedding_model: None,
        field: "emb".into(),
        vector,
        k: 10,
        num_candidates: 10,
        filter: None,
        scoring: None,
        vectors: None,
        exact: false,
    });
    query
}

fn exact_top10(q: &[f32], n: usize) -> HashSet<String> {
    let unit = |v: &[f32]| {
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.iter().map(|x| x / norm).collect::<Vec<_>>()
    };
    let q = unit(q);
    let mut scored: Vec<(f32, usize)> = (0..n)
        .map(|i| (unit(&vector(i)).iter().zip(&q).map(|(a, b)| a * b).sum(), i))
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    scored
        .iter()
        .take(10)
        .map(|(_, i)| format!("doc-{i:05}"))
        .collect()
}

#[test]
fn tree_routed_knn_matches_the_default_planner_across_flush_and_compaction() {
    let root = tempfile::tempdir().unwrap();
    let ns = NamespaceId("tree".into());
    let idx = Indexer::new(root.path().into())
        .with_wal(false)
        .with_vector_tree(true);
    for batch in 0..3 {
        append(&idx, &ns, batch * 800..(batch + 1) * 800);
    }
    commit(&idx, &ns);
    assert!(
        idx.compact_namespace_with_options(&ns, CompactOptions::full())
            .unwrap()
            .merged
    );
    append(&idx, &ns, 2_400..2_800);
    append(&idx, &ns, 2_800..3_200);
    let manifest = commit(&idx, &ns);
    assert_eq!(
        manifest.segments.len(),
        3,
        "one compacted + two aligned flushes"
    );

    let routed = Searcher::new(root.path().into()).with_knn_tree_routing(true);
    let plain = Searcher::new(root.path().into()).with_knn_tree_routing(false);
    let (mut routed_hits, mut plain_hits) = (0, 0);
    for probe in [7usize, 1_234, 2_500, 3_100, 999] {
        let q = vector(probe);
        let truth = exact_top10(&q, 3_200);
        let (result, stats) = routed
            .search_with_stats(&ns, &manifest, &query(q.clone()), None)
            .unwrap();
        assert_eq!(stats.knn_tree_version, Some(1), "planned through the tree");
        assert!(stats.knn_tree_leaves > 0 && stats.knn_tree_fragments > 0);
        routed_hits += result
            .results
            .iter()
            .filter(|h| truth.contains(&h.doc_id.0))
            .count();
        let (result, stats) = plain
            .search_with_stats(&ns, &manifest, &query(q), None)
            .unwrap();
        assert_eq!(stats.knn_tree_version, None);
        plain_hits += result
            .results
            .iter()
            .filter(|h| truth.contains(&h.doc_id.0))
            .count();
    }
    assert!(routed_hits >= 45, "routed recall {routed_hits}/50");
    assert!(
        routed_hits + 2 >= plain_hits,
        "routed {routed_hits} vs plain {plain_hits}"
    );

    // A second full compaction rebalances the leaves; queries follow the
    // newest tree version the manifest lists.
    assert!(
        idx.compact_namespace_with_options(&ns, CompactOptions::full())
            .unwrap()
            .merged
    );
    let manifest = commit(&idx, &ns);
    let (_, stats) = routed
        .search_with_stats(&ns, &manifest, &query(vector(42)), None)
        .unwrap();
    assert!(stats.knn_tree_version.unwrap() >= 1);
}

#[test]
fn unaligned_segments_keep_the_default_planner() {
    let root = tempfile::tempdir().unwrap();
    let ns = NamespaceId("plain".into());
    let idx = Indexer::new(root.path().into()).with_wal(false);
    append(&idx, &ns, 0..1_200);
    let manifest = commit(&idx, &ns);
    let routed = Searcher::new(root.path().into()).with_knn_tree_routing(true);
    let (result, stats) = routed
        .search_with_stats(&ns, &manifest, &query(vector(5)), None)
        .unwrap();
    assert_eq!(stats.knn_tree_version, None);
    assert_eq!(result.results.len(), 10);
}
