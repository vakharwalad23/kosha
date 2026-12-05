//! A namespace-wide vector tree: one partition of a namespace's vector
//! space that every segment shares, instead of each segment clustering on
//! its own (see README.md, "Namespace vector tree").
//!
//! [`VectorTree`] is the routing structure a query node holds: leaf
//! centroids with stable ids, balanced-clustered upper levels routed by a
//! beam, and a forward table that maps retired leaf ids to the leaves that
//! took their vectors, so a segment written under an older tree version is
//! still read by leaf id. It holds no member vectors.
//!
//! Leaves are kept balanced by the same LIRE operations as a segment's
//! [`ClusterIndex`]: [`NamespaceIndex`] runs them over every live vector,
//! and [`compact_aligned`] runs them over one compaction's output. Their
//! Split/Merge events become leaf-id changes here, and only the upper
//! nodes above a changed leaf are touched.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::kmeans::balanced_bisect;
use crate::point::{cosine_distance, dot, mean_vector, normalize_in_place};
use crate::posting::{PostingEvent, PostingId};
use crate::rng::DeterministicRng;
use crate::{ClusterIndex, ClusterIndexConfig, PostingSnapshot, VectorIndexError};

/// `parent` of a node or leaf with no level above it.
pub const NO_PARENT: u32 = u32::MAX;

/// Upper-level shape and query-time beam.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TreeConfig {
    /// Children an upper node is built with; a node splits past twice this.
    pub fanout: usize,
    /// Each level keeps `beam_factor * wanted / leaves_under_one_node`
    /// nodes, so the beam widens with the leaves a query asks for.
    pub beam_factor: f32,
    /// Floor on the nodes kept per level.
    pub min_beam: usize,
}

impl Default for TreeConfig {
    fn default() -> Self {
        Self {
            fanout: 64,
            beam_factor: 2.0,
            min_beam: 32,
        }
    }
}

/// One upper level. `children` of a level-0 node are leaf ids; of a
/// level-`l` node, node indexes in level `l - 1`. A node emptied by leaf
/// merges stays as an empty slot and is never routed to.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Level {
    pub centroids: Vec<f32>,
    pub children: Vec<Vec<u32>>,
    pub parent: Vec<u32>,
}

impl Level {
    fn len(&self) -> usize {
        self.children.len()
    }

    fn live(&self) -> usize {
        self.children.iter().filter(|c| !c.is_empty()).count()
    }
}

/// Where a retired leaf's vectors went, and the tree version that retired it.
#[derive(Debug, Clone, PartialEq)]
pub struct Forward {
    pub version: u64,
    pub successors: Vec<u32>,
}

/// Everything a [`VectorTree`] persists; `kosha-segment` encodes it.
#[derive(Debug, Clone, PartialEq)]
pub struct TreeParts {
    pub version: u64,
    pub dim: usize,
    pub config: TreeConfig,
    pub next_leaf: u32,
    pub leaf_ids: Vec<u32>,
    /// Unit-norm, `dim` floats per leaf, in `leaf_ids` order.
    pub leaf_centroids: Vec<f32>,
    pub leaf_parent: Vec<u32>,
    /// `levels[0]` groups leaves; the last level is scored in full.
    pub levels: Vec<Level>,
    pub forward: BTreeMap<u32, Forward>,
}

/// How a flush (or a compaction that does not rebalance) assigns vectors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AssignOptions {
    /// Upper nodes kept per level while routing one vector: it needs one
    /// nearest leaf, not the query beam's hundreds.
    pub beam: usize,
    /// A leaf with fewer members joins the nearest posting under its
    /// level-0 node, so a small segment does not write one tiny posting
    /// per leaf it touches. `1` keeps one posting per leaf.
    pub min_posting: usize,
}

impl Default for AssignOptions {
    fn default() -> Self {
        Self {
            beam: ASSIGN_BEAM,
            min_posting: MIN_SHARED_POSTING,
        }
    }
}

/// Assignment beam. `assign_beam` bench (1,852 leaves): 4 finds the exact
/// nearest leaf for 96% of vectors at 0.13x the cost of beam 32.
pub const ASSIGN_BEAM: usize = 4;
/// Smallest posting a flush writes before leaves share. Churn bench (200k,
/// recall 0.95): 4 halves a flush's postings for 17% more vectors scanned;
/// 16 cuts them 7x for 85% more.
pub const MIN_SHARED_POSTING: usize = 4;

/// Leaves chosen for a query, nearest first, with the centroids scored.
#[derive(Debug, Clone, PartialEq)]
pub struct Routed {
    /// `(leaf id, cosine distance)`, ascending distance.
    pub leaves: Vec<(u32, f32)>,
    pub scored: usize,
}

/// Leaf-set changes from one batch of LIRE maintenance.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TreeDelta {
    pub splits: usize,
    pub merges: usize,
    pub created: usize,
    pub freed: usize,
}

impl TreeDelta {
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct VectorTree {
    parts: TreeParts,
    leaf_slot: HashMap<u32, u32>,
}

impl VectorTree {
    /// Builds upper levels over `leaves` (`(id, centroid)`; centroids are
    /// normalized here). Ids must be unique.
    pub fn from_leaves(
        dim: usize,
        config: TreeConfig,
        leaves: Vec<(u32, Vec<f32>)>,
        version: u64,
    ) -> Result<Self, VectorIndexError> {
        if config.fanout < 2 {
            return Err(VectorIndexError::InvalidConfig("tree fanout must be >= 2"));
        }
        let next_leaf = leaves.iter().map(|(id, _)| id + 1).max().unwrap_or(0);
        let mut parts = TreeParts {
            version,
            dim,
            config,
            next_leaf,
            leaf_ids: Vec::with_capacity(leaves.len()),
            leaf_centroids: Vec::with_capacity(leaves.len() * dim),
            leaf_parent: vec![NO_PARENT; leaves.len()],
            levels: Vec::new(),
            forward: BTreeMap::new(),
        };
        let mut rows = Vec::with_capacity(leaves.len());
        for (id, mut c) in leaves {
            if c.len() != dim {
                return Err(VectorIndexError::DimensionMismatch {
                    expected: dim,
                    got: c.len(),
                });
            }
            normalize_in_place(&mut c);
            parts.leaf_ids.push(id);
            parts.leaf_centroids.extend_from_slice(&c);
            rows.push((id, c));
        }
        let mut tree = Self::from_parts(parts)?;
        while rows.len() > config.fanout {
            let groups = group_rows(&rows, dim, config.fanout)?;
            let level = tree.parts.levels.len();
            let mut next = Level::default();
            for (node, (centroid, members)) in groups.into_iter().enumerate() {
                for &m in &members {
                    if level == 0 {
                        let slot = tree.leaf_slot[&m] as usize;
                        tree.parts.leaf_parent[slot] = node as u32;
                    } else {
                        tree.parts.levels[level - 1].parent[m as usize] = node as u32;
                    }
                }
                next.centroids.extend_from_slice(&centroid);
                next.children.push(members);
                next.parent.push(NO_PARENT);
            }
            rows = next
                .children
                .iter()
                .enumerate()
                .map(|(i, _)| (i as u32, next.centroids[i * dim..(i + 1) * dim].to_vec()))
                .collect();
            tree.parts.levels.push(next);
        }
        Ok(tree)
    }

    /// Rebuilds a tree from persisted parts, checking that they agree.
    pub fn from_parts(parts: TreeParts) -> Result<Self, VectorIndexError> {
        let n = parts.leaf_ids.len();
        let bad = |msg| Err(VectorIndexError::InvalidConfig(msg));
        if parts.dim == 0 || parts.leaf_centroids.len() != n * parts.dim {
            return bad("tree leaf centroids do not match leaf count and dim");
        }
        if parts.leaf_parent.len() != n {
            return bad("tree leaf parents do not match leaf count");
        }
        let mut leaf_slot = HashMap::with_capacity(n);
        for (slot, &id) in parts.leaf_ids.iter().enumerate() {
            if id >= parts.next_leaf || leaf_slot.insert(id, slot as u32).is_some() {
                return bad("tree leaf ids must be unique and below next_leaf");
            }
        }
        for (l, level) in parts.levels.iter().enumerate() {
            let below = if l == 0 {
                None
            } else {
                Some(parts.levels[l - 1].len())
            };
            if level.centroids.len() != level.len() * parts.dim || level.parent.len() != level.len()
            {
                return bad("tree level arrays disagree");
            }
            let child_ok = |c: &u32| match below {
                None => leaf_slot.contains_key(c),
                Some(len) => (*c as usize) < len,
            };
            if !level.children.iter().flatten().all(child_ok) {
                return bad("tree level child out of range");
            }
        }
        Ok(Self { parts, leaf_slot })
    }

    pub fn parts(&self) -> &TreeParts {
        &self.parts
    }

    pub fn version(&self) -> u64 {
        self.parts.version
    }

    pub fn dim(&self) -> usize {
        self.parts.dim
    }

    pub fn config(&self) -> TreeConfig {
        self.parts.config
    }

    /// Query-time beam only; `fanout` takes effect on the next node split.
    pub fn set_config(&mut self, config: TreeConfig) {
        self.parts.config = config;
    }

    pub fn leaf_count(&self) -> usize {
        self.parts.leaf_ids.len()
    }

    pub fn leaf_ids(&self) -> &[u32] {
        &self.parts.leaf_ids
    }

    pub fn levels(&self) -> usize {
        self.parts.levels.len()
    }

    pub fn contains_leaf(&self, id: u32) -> bool {
        self.leaf_slot.contains_key(&id)
    }

    pub fn leaf_centroid(&self, id: u32) -> Option<&[f32]> {
        let slot = *self.leaf_slot.get(&id)? as usize;
        Some(self.leaf_row(slot))
    }

    fn leaf_row(&self, slot: usize) -> &[f32] {
        let d = self.parts.dim;
        &self.parts.leaf_centroids[slot * d..(slot + 1) * d]
    }

    fn node_row(&self, level: usize, node: usize) -> &[f32] {
        let d = self.parts.dim;
        &self.parts.levels[level].centroids[node * d..(node + 1) * d]
    }

    /// The `wanted` nearest leaves to a unit `query`, found by beam search
    /// down the upper levels.
    pub fn route(&self, query: &[f32], wanted: usize) -> Routed {
        self.route_with(query, wanted, self.parts.config.min_beam)
    }

    fn route_with(&self, query: &[f32], wanted: usize, min_beam: usize) -> Routed {
        let levels = &self.parts.levels;
        if levels.is_empty() {
            return self.route_flat(query, wanted);
        }
        let config = self.parts.config;
        let top = levels.len() - 1;
        let mut frontier: Vec<u32> = (0..levels[top].len() as u32).collect();
        let mut scored = 0;
        for l in (0..=top).rev() {
            let level = &levels[l];
            let mut ranked: Vec<(u32, f32)> = frontier
                .iter()
                .filter(|&&n| !level.children[n as usize].is_empty())
                .map(|&n| (n, 1.0 - dot(query, self.node_row(l, n as usize))))
                .collect();
            scored += ranked.len();
            let per_node = self.leaf_count() as f32 / level.live().max(1) as f32;
            let beam = ((config.beam_factor * wanted as f32 / per_node).ceil() as usize)
                .max(min_beam)
                .max(1);
            keep_nearest(&mut ranked, beam);
            frontier = ranked
                .iter()
                .flat_map(|&(n, _)| level.children[n as usize].iter().copied())
                .collect();
        }
        let mut leaves: Vec<(u32, f32)> = frontier
            .into_iter()
            .map(|id| {
                let slot = self.leaf_slot[&id] as usize;
                (id, 1.0 - dot(query, self.leaf_row(slot)))
            })
            .collect();
        scored += leaves.len();
        keep_nearest(&mut leaves, wanted);
        Routed { leaves, scored }
    }

    /// [`Self::route`] by scoring every leaf: exact, and the baseline the
    /// beam is measured against.
    pub fn route_flat(&self, query: &[f32], wanted: usize) -> Routed {
        let mut leaves: Vec<(u32, f32)> = self
            .parts
            .leaf_ids
            .iter()
            .enumerate()
            .map(|(slot, &id)| (id, 1.0 - dot(query, self.leaf_row(slot))))
            .collect();
        let scored = leaves.len();
        keep_nearest(&mut leaves, wanted);
        Routed { leaves, scored }
    }

    /// The leaf a new vector belongs to (a flush assigns, never clusters),
    /// routed with [`AssignOptions::default`]'s beam.
    pub fn assign(&self, vector: &[f32]) -> Option<u32> {
        self.assign_with(vector, AssignOptions::default().beam)
    }

    /// [`Self::assign`] keeping `beam` upper nodes per level.
    pub fn assign_with(&self, vector: &[f32], beam: usize) -> Option<u32> {
        let mut unit = vector.to_vec();
        normalize_in_place(&mut unit);
        self.route_with(&unit, 1, beam.max(1))
            .leaves
            .first()
            .map(|&(id, _)| id)
    }

    /// Groups `vectors` into postings by the leaf each is assigned to; see
    /// [`AssignOptions`] for when leaves share a posting. Each posting
    /// lists the leaves it holds.
    pub fn assign_postings(
        &self,
        vectors: Vec<(u32, Vec<f32>)>,
        options: AssignOptions,
    ) -> Vec<(Vec<u32>, PostingSnapshot)> {
        let mut by_leaf: BTreeMap<u32, Vec<(u32, Vec<f32>)>> = BTreeMap::new();
        for (id, v) in vectors {
            if let Some(leaf) = self.assign_with(&v, options.beam) {
                by_leaf.entry(leaf).or_default().push((id, v));
            }
        }
        self.share_postings(by_leaf, options.min_posting)
    }

    /// Postings for `by_leaf` (current leaf -> members), ordered by level-0
    /// node so neighbouring leaves are adjacent on disk. A leaf with fewer
    /// than `min_posting` members joins the nearest posting under the same
    /// node, until none is that small or the node has one posting left.
    fn share_postings(
        &self,
        by_leaf: BTreeMap<u32, Vec<(u32, Vec<f32>)>>,
        min_posting: usize,
    ) -> Vec<(Vec<u32>, PostingSnapshot)> {
        struct Shared {
            leaves: Vec<u32>,
            centroid_sum: Vec<f32>,
            entries: Vec<(u32, Vec<f32>)>,
        }
        let mut by_node: BTreeMap<u32, Vec<Shared>> = BTreeMap::new();
        for (leaf, entries) in by_leaf {
            let Some(&slot) = self.leaf_slot.get(&leaf) else {
                continue;
            };
            let node = self.parts.leaf_parent[slot as usize];
            by_node.entry(node).or_default().push(Shared {
                leaves: vec![leaf],
                centroid_sum: self.leaf_row(slot as usize).to_vec(),
                entries,
            });
        }
        let mut out = Vec::new();
        for (_, mut postings) in by_node {
            while postings.len() > 1 {
                let (i, smallest) = postings
                    .iter()
                    .enumerate()
                    .map(|(i, p)| (i, p.entries.len()))
                    .min_by_key(|&(_, n)| n)
                    .unwrap();
                if smallest >= min_posting {
                    break;
                }
                let small = postings.swap_remove(i);
                let affinity = |p: &Shared| {
                    dot(&small.centroid_sum, &p.centroid_sum)
                        / dot(&p.centroid_sum, &p.centroid_sum)
                            .sqrt()
                            .max(f32::MIN_POSITIVE)
                };
                let j = (0..postings.len())
                    .max_by(|&a, &b| affinity(&postings[a]).total_cmp(&affinity(&postings[b])))
                    .unwrap();
                let target = &mut postings[j];
                target.leaves.extend(small.leaves);
                target.entries.extend(small.entries);
                for (t, s) in target.centroid_sum.iter_mut().zip(&small.centroid_sum) {
                    *t += s;
                }
            }
            for mut p in postings {
                p.leaves.sort_unstable();
                let posting = if p.leaves.len() == 1 {
                    self.posting(p.leaves[0], p.entries)
                } else {
                    let mut centroid =
                        mean_vector(p.entries.iter().map(|(_, v)| v.as_slice()), self.dim());
                    normalize_in_place(&mut centroid);
                    radius_posting(centroid, p.entries)
                };
                out.push((p.leaves, posting));
            }
        }
        out
    }

    fn posting(&self, leaf: u32, entries: Vec<(u32, Vec<f32>)>) -> PostingSnapshot {
        radius_posting(
            self.leaf_centroid(leaf).expect("current leaf").to_vec(),
            entries,
        )
    }

    /// The current leaves holding what `leaf` held when it was written:
    /// itself while current, else its successors, followed transitively.
    /// `None` when `leaf` is unknown here (forward entry pruned, or a
    /// newer tree wrote it); the caller then reads the segment as an
    /// unaligned one.
    pub fn resolve(&self, leaf: u32) -> Option<Vec<u32>> {
        let mut out = Vec::new();
        let mut stack = vec![leaf];
        while let Some(id) = stack.pop() {
            if self.leaf_slot.contains_key(&id) {
                out.push(id);
            } else {
                stack.extend(&self.parts.forward.get(&id)?.successors);
            }
        }
        out.sort_unstable();
        out.dedup();
        Some(out)
    }

    /// Current leaf -> posting indexes of a segment whose postings were
    /// written for `posting_leaves` (the leaves each posting holds).
    pub fn remap(&self, posting_leaves: &[Vec<u32>]) -> Option<LeafRemap> {
        let mut by_leaf: HashMap<u32, Vec<u32>> = HashMap::new();
        for (posting, leaves) in posting_leaves.iter().enumerate() {
            for &leaf in leaves {
                for current in self.resolve(leaf)? {
                    let list = by_leaf.entry(current).or_default();
                    if list.last() != Some(&(posting as u32)) {
                        list.push(posting as u32);
                    }
                }
            }
        }
        Some(LeafRemap { by_leaf })
    }

    /// Drops forward entries no live segment can need: every segment is at
    /// `oldest_live_version` or later.
    pub fn prune_forward(&mut self, oldest_live_version: u64) {
        self.parts
            .forward
            .retain(|_, f| f.version > oldest_live_version);
    }

    fn alloc_leaf_id(&mut self) -> u32 {
        let id = self.parts.next_leaf;
        self.parts.next_leaf += 1;
        id
    }

    fn push_leaf(&mut self, id: u32, centroid: &[f32], parent: u32) {
        let slot = self.parts.leaf_ids.len() as u32;
        self.parts.leaf_ids.push(id);
        self.parts.leaf_centroids.extend_from_slice(centroid);
        self.parts.leaf_parent.push(parent);
        self.leaf_slot.insert(id, slot);
        if parent != NO_PARENT {
            self.parts.levels[0].children[parent as usize].push(id);
        }
    }

    /// Removes `id`, returning its parent node.
    fn remove_leaf(&mut self, id: u32) -> u32 {
        let Some(slot) = self.leaf_slot.remove(&id) else {
            return NO_PARENT;
        };
        let slot = slot as usize;
        let parent = self.parts.leaf_parent.swap_remove(slot);
        self.parts.leaf_ids.swap_remove(slot);
        let d = self.parts.dim;
        let last = self.parts.leaf_ids.len();
        if slot != last {
            self.parts
                .leaf_centroids
                .copy_within(last * d..(last + 1) * d, slot * d);
            self.leaf_slot
                .insert(self.parts.leaf_ids[slot], slot as u32);
        }
        self.parts.leaf_centroids.truncate(last * d);
        if parent != NO_PARENT {
            self.parts.levels[0].children[parent as usize].retain(|&c| c != id);
        }
        parent
    }

    /// The level-0 node holding `leaf` ([`NO_PARENT`] without upper levels
    /// or for an unknown leaf).
    pub fn leaf_node(&self, leaf: u32) -> u32 {
        self.leaf_slot
            .get(&leaf)
            .map_or(NO_PARENT, |&slot| self.parts.leaf_parent[slot as usize])
    }

    fn set_leaf_centroid(&mut self, id: u32, centroid: &[f32]) -> u32 {
        let slot = self.leaf_slot[&id] as usize;
        let d = self.parts.dim;
        self.parts.leaf_centroids[slot * d..(slot + 1) * d].copy_from_slice(centroid);
        self.parts.leaf_parent[slot]
    }

    /// The level-0 node a new leaf at `centroid` joins.
    fn nearest_level0(&self, centroid: &[f32]) -> u32 {
        let levels = &self.parts.levels;
        if levels.is_empty() {
            return NO_PARENT;
        }
        let beam = self.parts.config.min_beam.max(1);
        let mut frontier: Vec<u32> = (0..levels.last().unwrap().len() as u32).collect();
        for l in (0..levels.len()).rev() {
            let mut ranked: Vec<(u32, f32)> = frontier
                .iter()
                .filter(|&&n| !levels[l].children[n as usize].is_empty())
                .map(|&n| (n, 1.0 - dot(centroid, self.node_row(l, n as usize))))
                .collect();
            if l == 0 {
                keep_nearest(&mut ranked, 1);
                return ranked.first().map_or(0, |&(n, _)| n);
            }
            keep_nearest(&mut ranked, beam);
            frontier = ranked
                .iter()
                .flat_map(|&(n, _)| levels[l].children[n as usize].iter().copied())
                .collect();
        }
        0
    }

    /// Recomputes the centroids of `dirty` level-0 nodes and their
    /// ancestors, splitting any node past `2 * fanout` children and adding
    /// a level when the top grows past it. Untouched nodes are not visited.
    fn refresh(&mut self, mut dirty: BTreeSet<u32>) {
        let fanout = self.parts.config.fanout;
        let dim = self.parts.dim;
        let mut rng = DeterministicRng::new(0x7EE5 ^ self.parts.version);
        let mut l = 0;
        while l < self.parts.levels.len() && !dirty.is_empty() {
            let mut next = BTreeSet::new();
            for node in std::mem::take(&mut dirty) {
                let node = node as usize;
                let mut touched = vec![node];
                if self.parts.levels[l].children[node].len() > 2 * fanout {
                    touched.push(self.split_node(l, node, &mut rng));
                }
                for n in touched {
                    let centroid = self.children_mean(l, n);
                    let d = dim;
                    self.parts.levels[l].centroids[n * d..(n + 1) * d].copy_from_slice(&centroid);
                    let parent = self.parts.levels[l].parent[n];
                    if parent != NO_PARENT {
                        next.insert(parent);
                    }
                }
            }
            dirty = next;
            l += 1;
        }
        let top = self.parts.levels.len();
        if top > 0 && self.parts.levels[top - 1].live() > 2 * fanout {
            self.add_top_level();
        }
    }

    fn children_mean(&self, l: usize, node: usize) -> Vec<f32> {
        let children = &self.parts.levels[l].children[node];
        let mut c = if l == 0 {
            mean_vector(
                children.iter().map(|id| self.leaf_centroid(*id).unwrap()),
                self.parts.dim,
            )
        } else {
            mean_vector(
                children.iter().map(|&n| self.node_row(l - 1, n as usize)),
                self.parts.dim,
            )
        };
        normalize_in_place(&mut c);
        c
    }

    /// Bisects `node`'s children; the new node joins the same parent.
    fn split_node(&mut self, l: usize, node: usize, rng: &mut DeterministicRng) -> usize {
        let dim = self.parts.dim;
        let children = self.parts.levels[l].children[node].clone();
        let rows: Vec<(u32, Vec<f32>)> = children
            .iter()
            .map(|&c| {
                let row = if l == 0 {
                    self.leaf_centroid(c).unwrap().to_vec()
                } else {
                    self.node_row(l - 1, c as usize).to_vec()
                };
                (c, row)
            })
            .collect();
        let members: Vec<(u32, &[f32])> = rows.iter().map(|(c, r)| (*c, r.as_slice())).collect();
        let split = balanced_bisect(&members, dim, &ClusterIndexConfig::new(dim), rng);
        if split.left_ids.is_empty() || split.right_ids.is_empty() {
            return node;
        }
        let parent = self.parts.levels[l].parent[node];
        let new = self.parts.levels[l].len();
        {
            let level = &mut self.parts.levels[l];
            level.children[node] = split.left_ids;
            level.children.push(split.right_ids.clone());
            level.centroids.extend(std::iter::repeat_n(0.0, dim));
            level.parent.push(parent);
        }
        for c in split.right_ids {
            if l == 0 {
                let slot = self.leaf_slot[&c] as usize;
                self.parts.leaf_parent[slot] = new as u32;
            } else {
                self.parts.levels[l - 1].parent[c as usize] = new as u32;
            }
        }
        if parent != NO_PARENT {
            self.parts.levels[l + 1].children[parent as usize].push(new as u32);
        }
        new
    }

    fn add_top_level(&mut self) {
        let dim = self.parts.dim;
        let top = self.parts.levels.len() - 1;
        let rows: Vec<(u32, Vec<f32>)> = (0..self.parts.levels[top].len())
            .filter(|&n| !self.parts.levels[top].children[n].is_empty())
            .map(|n| (n as u32, self.node_row(top, n).to_vec()))
            .collect();
        let Ok(groups) = group_rows(&rows, dim, self.parts.config.fanout) else {
            return;
        };
        let mut level = Level::default();
        for (node, (centroid, members)) in groups.into_iter().enumerate() {
            for &m in &members {
                self.parts.levels[top].parent[m as usize] = node as u32;
            }
            level.centroids.extend_from_slice(&centroid);
            level.children.push(members);
            level.parent.push(NO_PARENT);
        }
        self.parts.levels.push(level);
    }

    /// Turns a batch of LIRE events on `index` into leaf-id changes and
    /// bumps the version if anything changed. `slot_leaf` maps the index's
    /// posting slots to leaf ids and is kept in step.
    fn apply_events(
        &mut self,
        index: &ClusterIndex,
        slot_leaf: &mut Vec<Option<u32>>,
        events: Vec<PostingEvent>,
    ) -> TreeDelta {
        let mut delta = TreeDelta::default();
        if events.is_empty() {
            return delta;
        }
        let version = self.parts.version + 1;
        let dim = self.parts.dim;
        let zero = vec![0.0f32; dim];
        let mut dirty = BTreeSet::new();
        let mut touched: BTreeSet<PostingId> = BTreeSet::new();
        let retire = |tree: &mut Self, old: u32, successors: Vec<u32>| {
            let parent = tree.remove_leaf(old);
            tree.parts.forward.insert(
                old,
                Forward {
                    version,
                    successors,
                },
            );
            parent
        };
        for event in events {
            let need = match event {
                PostingEvent::Split { kept, sibling } => kept.max(sibling),
                PostingEvent::Merged { from, into } => from.max(into),
                PostingEvent::Created(s) | PostingEvent::Freed(s) => s,
            };
            if slot_leaf.len() <= need {
                slot_leaf.resize(need + 1, None);
            }
            match event {
                PostingEvent::Split { kept, sibling } => {
                    let Some(old) = slot_leaf[kept] else { continue };
                    let (a, b) = (self.alloc_leaf_id(), self.alloc_leaf_id());
                    let parent = retire(self, old, vec![a, b]);
                    self.push_leaf(a, &zero, parent);
                    self.push_leaf(b, &zero, parent);
                    slot_leaf[kept] = Some(a);
                    slot_leaf[sibling] = Some(b);
                    touched.extend([kept, sibling]);
                    dirty.insert(parent);
                    delta.splits += 1;
                }
                PostingEvent::Merged { from, into } => {
                    let (Some(f), Some(t)) = (slot_leaf[from].take(), slot_leaf[into]) else {
                        continue;
                    };
                    dirty.insert(retire(self, f, vec![t]));
                    touched.insert(into);
                    delta.merges += 1;
                }
                PostingEvent::Created(slot) => {
                    let id = self.alloc_leaf_id();
                    let centroid = unit_centroid(index, slot).unwrap_or_else(|| zero.clone());
                    let parent = self.nearest_level0(&centroid);
                    self.push_leaf(id, &centroid, parent);
                    slot_leaf[slot] = Some(id);
                    touched.insert(slot);
                    dirty.insert(parent);
                    delta.created += 1;
                }
                PostingEvent::Freed(slot) => {
                    if let Some(f) = slot_leaf[slot].take() {
                        dirty.insert(retire(self, f, Vec::new()));
                        delta.freed += 1;
                    }
                }
            }
        }
        for slot in touched {
            if let (Some(leaf), Some(centroid)) = (slot_leaf[slot], unit_centroid(index, slot)) {
                if self.contains_leaf(leaf) {
                    dirty.insert(self.set_leaf_centroid(leaf, &centroid));
                }
            }
        }
        dirty.remove(&NO_PARENT);
        self.refresh(dirty);
        self.parts.version = version;
        delta
    }
}

/// One segment's postings by current leaf (see [`VectorTree::remap`]).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LeafRemap {
    by_leaf: HashMap<u32, Vec<u32>>,
}

impl LeafRemap {
    /// The segment's postings under `leaves` (a [`Routed::leaves`] list),
    /// each with the distance of the nearest routed leaf that maps to it,
    /// nearest first.
    pub fn postings_for(&self, leaves: &[(u32, f32)]) -> Vec<(u32, f32)> {
        let mut best: HashMap<u32, f32> = HashMap::new();
        for &(leaf, d) in leaves {
            for &p in self.by_leaf.get(&leaf).map_or(&[][..], Vec::as_slice) {
                let e = best.entry(p).or_insert(d);
                *e = e.min(d);
            }
        }
        let mut out: Vec<(u32, f32)> = best.into_iter().collect();
        out.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        out
    }
}

/// LIRE over every live vector of a namespace, with the tree kept in step:
/// the in-memory model of one namespace-wide index updated in place.
#[derive(Debug)]
pub struct NamespaceIndex {
    index: ClusterIndex,
    tree: VectorTree,
    slot_leaf: Vec<Option<u32>>,
}

impl NamespaceIndex {
    pub fn build(
        vectors: &[(u32, Vec<f32>)],
        leaf_config: ClusterIndexConfig,
        tree_config: TreeConfig,
    ) -> Result<Self, VectorIndexError> {
        Self::from_index(ClusterIndex::build(vectors, leaf_config)?, tree_config)
    }

    /// [`Self::build`] from postings already clustered (for example a
    /// segment's, or a cached build): leaf ids follow `postings` order.
    pub fn from_postings(
        postings: Vec<PostingSnapshot>,
        leaf_config: ClusterIndexConfig,
        tree_config: TreeConfig,
    ) -> Result<Self, VectorIndexError> {
        Self::from_index(
            ClusterIndex::from_postings(postings, leaf_config)?,
            tree_config,
        )
    }

    fn from_index(index: ClusterIndex, tree_config: TreeConfig) -> Result<Self, VectorIndexError> {
        let dim = index.config.dim;
        let mut slot_leaf = vec![None; index.postings.len()];
        let mut leaves = Vec::new();
        for (leaf, slot) in index.active_posting_ids().enumerate() {
            slot_leaf[slot] = Some(leaf as u32);
            leaves.push((
                leaf as u32,
                index.postings[slot].as_ref().unwrap().centroid.clone(),
            ));
        }
        let tree = VectorTree::from_leaves(dim, tree_config, leaves, 1)?;
        Ok(Self {
            index,
            tree,
            slot_leaf,
        })
    }

    /// Deletes, then inserts (LIRE Insert/Delete with their inline
    /// Split/Merge/Reassign), then folds the resulting events into the tree.
    pub fn apply_batch(
        &mut self,
        inserts: Vec<(u32, Vec<f32>)>,
        deletes: &[u32],
    ) -> Result<TreeDelta, VectorIndexError> {
        self.index.events = Some(Vec::new());
        for &id in deletes {
            self.index.delete(id);
        }
        let mut result = Ok(());
        for (id, v) in inserts {
            if let Err(e) = self.index.insert(id, v) {
                result = Err(e);
                break;
            }
        }
        let events = self.index.events.take().unwrap_or_default();
        let delta = self
            .tree
            .apply_events(&self.index, &mut self.slot_leaf, events);
        result.map(|()| delta)
    }

    pub fn tree(&self) -> &VectorTree {
        &self.tree
    }

    pub fn tree_mut(&mut self) -> &mut VectorTree {
        &mut self.tree
    }

    pub fn len(&self) -> usize {
        self.index.len()
    }

    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    /// Live member ids of each leaf.
    pub fn leaf_members(&self) -> HashMap<u32, Vec<u32>> {
        self.index
            .active_posting_ids()
            .filter_map(|slot| {
                let leaf = self.slot_leaf.get(slot).copied().flatten()?;
                let p = self.index.postings[slot].as_ref()?;
                Some((leaf, p.live_entries().map(|e| e.id).collect()))
            })
            .collect()
    }
}

/// `(leaf id, members)`: one input posting, or one merged output posting.
pub type LeafGroup = (Vec<u32>, Vec<(u32, Vec<f32>)>);

/// Postings with the current leaves each holds, and what LIRE changed.
pub type AlignedPostings = (Vec<(Vec<u32>, PostingSnapshot)>, TreeDelta);

/// Compaction for leaf-aligned segments: `groups` are the inputs' postings
/// as `(leaf ids written, members)`. Members are regrouped under current
/// leaves (an older leaf's members go to the nearest of its successors),
/// postings with the same leaf merge, and with `rebalance` LIRE then
/// splits and merges leaves by this output's sizes, updating `tree`.
/// Only a compaction holding most of the namespace should rebalance:
/// a partial one would merge leaves that are small only in its inputs.
/// Without `rebalance`, leaves left with fewer than `min_posting` members
/// share postings as a flush does ([`AssignOptions::min_posting`]).
pub fn compact_aligned(
    tree: &mut VectorTree,
    groups: Vec<LeafGroup>,
    leaf_config: ClusterIndexConfig,
    rebalance: bool,
    min_posting: usize,
) -> Result<AlignedPostings, VectorIndexError> {
    let mut buckets: BTreeMap<u32, Vec<(u32, Vec<f32>)>> = BTreeMap::new();
    for (leaves, members) in groups {
        let resolved: Option<Vec<u32>> = leaves
            .iter()
            .map(|&leaf| tree.resolve(leaf))
            .collect::<Option<Vec<_>>>()
            .map(|sets| {
                let mut all: Vec<u32> = sets.into_iter().flatten().collect();
                all.sort_unstable();
                all.dedup();
                all
            });
        match resolved {
            Some(current) if current.len() == 1 => {
                buckets.entry(current[0]).or_default().extend(members);
            }
            Some(current) if !current.is_empty() => {
                for (id, v) in members {
                    let best = current
                        .iter()
                        .copied()
                        .max_by(|&a, &b| {
                            let (ca, cb) = (tree.leaf_centroid(a), tree.leaf_centroid(b));
                            dot(&v, ca.unwrap()).total_cmp(&dot(&v, cb.unwrap()))
                        })
                        .unwrap();
                    buckets.entry(best).or_default().push((id, v));
                }
            }
            _ => {
                for (id, v) in members {
                    if let Some(l) = tree.assign(&v) {
                        buckets.entry(l).or_default().push((id, v));
                    }
                }
            }
        }
    }
    if !rebalance {
        return Ok((
            tree.share_postings(buckets, min_posting),
            TreeDelta::default(),
        ));
    }
    let mut slot_leaf: Vec<Option<u32>> = Vec::with_capacity(buckets.len());
    let snaps: Vec<PostingSnapshot> = buckets
        .into_iter()
        .filter(|(_, m)| !m.is_empty())
        .map(|(leaf, entries)| {
            slot_leaf.push(Some(leaf));
            PostingSnapshot {
                centroid: tree.leaf_centroid(leaf).unwrap().to_vec(),
                entries,
                radius: 0.0,
            }
        })
        .collect();
    let mut index = ClusterIndex::from_postings(snaps, leaf_config)?;
    index.events = Some(Vec::new());
    index.rebalance();
    let events = index.events.take().unwrap_or_default();
    let delta = tree.apply_events(&index, &mut slot_leaf, events);
    let mut out: Vec<(Vec<u32>, PostingSnapshot)> = index
        .active_posting_ids()
        .zip(index.snapshot())
        .filter_map(|(slot, mut snap)| {
            let leaf = slot_leaf.get(slot).copied().flatten()?;
            snap.centroid = tree.leaf_centroid(leaf)?.to_vec();
            snap.radius = snap
                .entries
                .iter()
                .map(|(_, v)| cosine_distance(&snap.centroid, v))
                .fold(0.0f32, f32::max);
            Some((vec![leaf], snap))
        })
        .collect();
    // Tree order: leaves a query beam picks together are adjacent on disk,
    // so their ranged reads coalesce.
    out.sort_by_key(|(leaves, _)| (tree.leaf_node(leaves[0]), leaves[0]));
    Ok((out, delta))
}

fn radius_posting(centroid: Vec<f32>, entries: Vec<(u32, Vec<f32>)>) -> PostingSnapshot {
    let radius = entries
        .iter()
        .map(|(_, v)| cosine_distance(&centroid, v))
        .fold(0.0f32, f32::max);
    PostingSnapshot {
        centroid,
        entries,
        radius,
    }
}

fn unit_centroid(index: &ClusterIndex, slot: PostingId) -> Option<Vec<f32>> {
    let mut c = index.postings.get(slot)?.as_ref()?.centroid.clone();
    normalize_in_place(&mut c);
    Some(c)
}

fn keep_nearest(ranked: &mut Vec<(u32, f32)>, n: usize) {
    let by = |a: &(u32, f32), b: &(u32, f32)| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0));
    if ranked.len() > n && n > 0 {
        ranked.select_nth_unstable_by(n - 1, by);
    }
    ranked.truncate(n);
    ranked.sort_unstable_by(by);
}

/// `(unit centroid, member ids)` of one upper node.
type Group = (Vec<f32>, Vec<u32>);

/// Balanced groups of about `fanout / 2 .. fanout` rows: the same balanced
/// bisection and LIRE rebalance that builds leaves, run over centroids.
fn group_rows(
    rows: &[(u32, Vec<f32>)],
    dim: usize,
    fanout: usize,
) -> Result<Vec<Group>, VectorIndexError> {
    let mut cfg = ClusterIndexConfig::new(dim);
    cfg.max_posting_size = fanout;
    cfg.target_posting_size = (fanout / 2).max(1);
    cfg.min_posting_size = (fanout / 4).max(1);
    cfg.build_refine_rounds = 1;
    let index = ClusterIndex::build(rows, cfg)?;
    Ok(index
        .snapshot()
        .into_iter()
        .map(|p| {
            let mut c = p.centroid;
            normalize_in_place(&mut c);
            (c, p.entries.into_iter().map(|(id, _)| id).collect())
        })
        .collect())
}
