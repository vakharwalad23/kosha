//! Correctness of the namespace vector tree (`hierarchy.rs`): routing,
//! LIRE maintenance with stable leaf ids, the forward table, and
//! leaf-aligned compaction.

use std::collections::{HashMap, HashSet};

use kosha_vector_spfresh::hierarchy::{compact_aligned, NamespaceIndex, TreeConfig, VectorTree};
use kosha_vector_spfresh::{normalize_in_place, ClusterIndexConfig, DeterministicRng};

const DIM: usize = 24;

fn mixture(n: usize, centres: usize, seed: u64, first_id: u32) -> Vec<(u32, Vec<f32>)> {
    let mut rng = DeterministicRng::new(seed);
    let centre_rows: Vec<Vec<f32>> = (0..centres)
        .map(|_| {
            let mut c: Vec<f32> = (0..DIM).map(|_| rng.next_f32_range(-1.0, 1.0)).collect();
            normalize_in_place(&mut c);
            c
        })
        .collect();
    (0..n)
        .map(|i| {
            let c = &centre_rows[rng.next_usize(centres)];
            let mut v: Vec<f32> = c
                .iter()
                .map(|x| x + rng.next_f32_range(-0.15, 0.15))
                .collect();
            normalize_in_place(&mut v);
            (first_id + i as u32, v)
        })
        .collect()
}

fn tree_config(fanout: usize) -> TreeConfig {
    TreeConfig {
        fanout,
        beam_factor: 2.0,
        min_beam: 4,
    }
}

fn leaf_config() -> ClusterIndexConfig {
    let mut cfg = ClusterIndexConfig::new(DIM);
    cfg.target_posting_size = 16;
    cfg.max_posting_size = 32;
    cfg.min_posting_size = 4;
    cfg
}

fn assert_structure(tree: &VectorTree) {
    let parts = tree.parts();
    let leaves: HashSet<u32> = parts.leaf_ids.iter().copied().collect();
    if parts.levels.is_empty() {
        return;
    }
    let mut seen = HashSet::new();
    for (node, children) in parts.levels[0].children.iter().enumerate() {
        for c in children {
            assert!(leaves.contains(c), "level 0 child {c} is not a leaf");
            assert!(seen.insert(*c), "leaf {c} under two nodes");
            let slot = parts.leaf_ids.iter().position(|id| id == c).unwrap();
            assert_eq!(parts.leaf_parent[slot] as usize, node);
        }
    }
    assert_eq!(seen, leaves, "every leaf has exactly one parent");
}

#[test]
fn wide_beam_routing_matches_flat_scan() {
    let data = mixture(4_000, 60, 1, 0);
    let ns = NamespaceIndex::build(&data, leaf_config(), tree_config(8)).unwrap();
    let mut tree = ns.tree().clone();
    assert!(tree.levels() >= 2, "expected a multi-level tree");
    assert_structure(&tree);
    tree.set_config(TreeConfig {
        min_beam: tree.leaf_count(),
        ..tree.config()
    });
    for (_, q) in mixture(50, 60, 2, 0) {
        let flat = tree.route_flat(&q, 10);
        let routed = tree.route(&q, 10);
        assert_eq!(flat.leaves, routed.leaves);
    }
}

#[test]
fn narrow_beam_scores_fewer_centroids_and_finds_most_leaves() {
    let data = mixture(4_000, 60, 3, 0);
    let mut ns = NamespaceIndex::build(&data, leaf_config(), tree_config(8)).unwrap();
    ns.tree_mut().set_config(TreeConfig {
        fanout: 8,
        beam_factor: 4.0,
        min_beam: 8,
    });
    let tree = ns.tree();
    let mut found = 0;
    let mut total = 0;
    for (_, q) in mixture(50, 60, 4, 0) {
        let flat: HashSet<u32> = tree.route_flat(&q, 10).leaves.iter().map(|l| l.0).collect();
        let routed = tree.route(&q, 10);
        assert!(routed.scored < tree.leaf_count());
        found += routed.leaves.iter().filter(|l| flat.contains(&l.0)).count();
        total += 10;
    }
    assert!(found as f64 / total as f64 > 0.8, "found {found}/{total}");
}

#[test]
fn lire_batches_keep_leaf_ids_stable_and_forwarded() {
    let data = mixture(3_000, 40, 5, 0);
    let mut ns = NamespaceIndex::build(&data, leaf_config(), tree_config(8)).unwrap();
    let before = ns.leaf_members();
    let v1 = ns.tree().version();
    let mut next_id = 3_000u32;
    let mut live: HashSet<u32> = data.iter().map(|(id, _)| *id).collect();
    for round in 0..4u64 {
        let inserts = mixture(600, 40, 100 + round, next_id);
        next_id += 600;
        let deletes: Vec<u32> = live
            .iter()
            .copied()
            .filter(|id| id % 7 == round as u32)
            .collect();
        for id in &deletes {
            live.remove(id);
        }
        live.extend(inserts.iter().map(|(id, _)| *id));
        ns.apply_batch(inserts, &deletes).unwrap();
        assert_structure(ns.tree());
    }
    assert!(ns.tree().version() > v1, "splits must bump the version");
    let after = ns.leaf_members();
    let members: HashSet<u32> = after.values().flatten().copied().collect();
    assert_eq!(members, live, "every live id in exactly one current leaf");
    for leaf in after.keys() {
        assert!(ns.tree().contains_leaf(*leaf));
    }
    // A vector a v1 segment stored under leaf L is in some leaf L resolves
    // to, unless LIRE's Reassign moved it to a neighbour.
    let owner: HashMap<u32, u32> = after
        .iter()
        .flat_map(|(leaf, ids)| ids.iter().map(move |id| (*id, *leaf)))
        .collect();
    let (mut covered, mut checked) = (0, 0);
    for (leaf, ids) in &before {
        let resolved: HashSet<u32> = ns.tree().resolve(*leaf).unwrap().into_iter().collect();
        for id in ids.iter().filter(|id| owner.contains_key(id)) {
            checked += 1;
            covered += usize::from(resolved.contains(&owner[id]));
        }
    }
    assert!(covered as f64 / checked as f64 > 0.9, "{covered}/{checked}");
}

#[test]
fn remap_lists_old_postings_under_their_successors() {
    let data = mixture(2_000, 30, 7, 0);
    let mut ns = NamespaceIndex::build(&data, leaf_config(), tree_config(8)).unwrap();
    let old_leaves: Vec<u32> = ns.tree().leaf_ids().to_vec();
    ns.apply_batch(mixture(2_000, 30, 8, 2_000), &[]).unwrap();
    let tree = ns.tree();
    let remap = tree.remap(&old_leaves).unwrap();
    let all: Vec<(u32, f32)> = tree.leaf_ids().iter().map(|&l| (l, 0.0)).collect();
    let postings: Vec<u32> = remap.postings_for(&all).into_iter().map(|p| p.0).collect();
    let mut sorted = postings.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, (0..old_leaves.len() as u32).collect::<Vec<_>>());
    assert!(tree.resolve(u32::MAX - 1).is_none());
}

#[test]
fn aligned_compaction_merges_by_leaf_and_rebalances() {
    let base = mixture(3_000, 40, 9, 0);
    let ns = NamespaceIndex::build(&base, leaf_config(), tree_config(8)).unwrap();
    let mut tree = ns.tree().clone();
    let flush_a = tree.assign_postings(mixture(1_500, 40, 10, 3_000));
    let flush_b = tree.assign_postings(mixture(1_500, 40, 11, 4_500));
    let base_postings = {
        let members = ns.leaf_members();
        let rows: HashMap<u32, Vec<f32>> = base.iter().cloned().collect();
        members
            .into_iter()
            .map(|(leaf, ids)| {
                (
                    leaf,
                    ids.into_iter().map(|id| (id, rows[&id].clone())).collect(),
                )
            })
            .collect::<Vec<_>>()
    };
    let mut groups = base_postings;
    for (leaf, p) in flush_a.into_iter().chain(flush_b) {
        groups.push((leaf, p.entries));
    }
    let v = tree.version();
    let (out, delta) = compact_aligned(&mut tree, groups, leaf_config(), true).unwrap();
    assert!(
        delta.splits > 0,
        "6000 vectors in leaves sized for 3000 must split"
    );
    assert!(tree.version() > v);
    let ids: Vec<u32> = out
        .iter()
        .flat_map(|(_, p)| p.entries.iter().map(|e| e.0))
        .collect();
    let unique: HashSet<u32> = ids.iter().copied().collect();
    assert_eq!(ids.len(), 6_000);
    assert_eq!(unique.len(), 6_000);
    let mut leaves = HashSet::new();
    for (leaf, p) in &out {
        assert!(tree.contains_leaf(*leaf), "output leaf {leaf} is current");
        assert!(leaves.insert(*leaf), "one posting per leaf");
        assert!(p.entries.len() <= leaf_config().max_posting_size);
    }
    assert_structure(&tree);
}
