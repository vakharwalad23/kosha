//! On-disk forms of the namespace vector tree
//! (`kosha_vector_spfresh::hierarchy::VectorTree`) and of a segment's
//! per-posting leaf ids.
//!
//! Both are new files: readers that predate them never open them, and a
//! segment with a leaf sidecar is otherwise an ordinary `vector.idx` +
//! `vector.offsets` segment.
//!
//! Tree object (`KVT1`), little-endian, CRC32 of everything before it last:
//! `magic, format, version:u64, dim, fanout, beam_factor:f32, min_beam,
//! next_leaf, n, leaf_ids[n], leaf_parent[n], centroids,
//! levels, {nodes, parent[nodes], centroids[nodes*dim], {len, children}},
//! forwards, {leaf, version:u64, len, successors}, crc32`.
//! `centroids` is `leaf_centroids[n*dim]` in format 1; in format 2 it is
//! `inline, slot[inline], leaf_centroids[inline*dim]` and every other leaf's
//! centroid is the one its single-leaf posting stores in the same
//! segment's `vector.offsets` (a leaf-sized copy of the tree is not kept
//! twice).
//!
//! Leaf sidecar (`KVLF`), postings in `vector.offsets` order: format 2 is
//! `magic, format, tree_version:u64, count, {n, leaf_id[n]} x count` (a
//! posting can hold several leaves); format 1, `... count, leaf_id[count]`
//! with one leaf per posting, is still read.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use kosha_core::{Footer, KoshaError, Manifest, NamespaceId};
pub use kosha_vector_spfresh::hierarchy::VectorTree;
use kosha_vector_spfresh::hierarchy::{Forward, Level, TreeConfig, TreeParts};

pub const VECTOR_TREE_MAGIC: u32 = u32::from_le_bytes(*b"KVT1");
pub const VECTOR_TREE_FORMAT: u32 = 2;
pub const VECTOR_LEAVES_MAGIC: u32 = u32::from_le_bytes(*b"KVLF");
pub const VECTOR_LEAVES_FORMAT: u32 = 2;

/// `KOSHA_VECTOR_TREE=1` (off by default): flushes assign vectors to the
/// namespace tree's leaves and compactions merge postings by leaf.
pub fn vector_tree_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("KOSHA_VECTOR_TREE").is_ok_and(|v| matches!(v.trim(), "1" | "true" | "on"))
    })
}

/// `KOSHA_KNN_TREE_ROUTING=1` (off by default): a kNN whose probed segments
/// are all tree-aligned is planned through the namespace tree.
pub fn knn_tree_routing_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("KOSHA_KNN_TREE_ROUTING")
            .is_ok_and(|v| matches!(v.trim(), "1" | "true" | "on"))
    })
}

/// Where `field`'s current namespace tree lives: of the manifest's
/// segments whose column carries a tree object, the one with the highest
/// `tree_version`. A new version becomes current only when the manifest
/// listing its segment is published, so the manifest CAS orders versions.
pub fn current_tree_holder(
    manifest: &Manifest,
    data_dir: &Path,
    namespace: &NamespaceId,
    field: &str,
) -> Option<(PathBuf, Footer, u64)> {
    let mut best: Option<(PathBuf, Footer, u64)> = None;
    for entry in &manifest.segments {
        let dir = manifest.segment_dir(data_dir, namespace, &entry.segment_id);
        let Some(footer) = manifest.footer_or_read(&entry.segment_id, || {
            crate::SegmentReader::read_footer(&dir).ok()
        }) else {
            continue;
        };
        let version = footer
            .vector_fields
            .iter()
            .flatten()
            .find(|m| m.name == field && m.tree_object)
            .and_then(|m| m.tree_version);
        if let Some(v) = version {
            if best.as_ref().is_none_or(|b| v > b.2) {
                best = Some((dir, footer.into_owned(), v));
            }
        }
    }
    best
}

/// Vector fields any listed segment has a tree object for.
pub fn tree_fields(manifest: &Manifest, data_dir: &Path, namespace: &NamespaceId) -> Vec<String> {
    let mut fields: Vec<String> = manifest
        .segments
        .iter()
        .filter_map(|entry| {
            let dir = manifest.segment_dir(data_dir, namespace, &entry.segment_id);
            manifest.footer_or_read(&entry.segment_id, || {
                crate::SegmentReader::read_footer(&dir).ok()
            })
        })
        .flat_map(|f| {
            f.vector_fields
                .iter()
                .flatten()
                .filter(|m| m.tree_object)
                .map(|m| m.name.clone())
                .collect::<Vec<_>>()
        })
        .collect();
    fields.sort_unstable();
    fields.dedup();
    fields
}

/// Decoded current trees by `(namespace, field)`, so a flush or a query
/// decodes a tree once per version rather than per call.
#[derive(Debug, Default)]
pub struct VectorTreeCache {
    // Held only for the lookup and the insert; decoding runs unlocked.
    trees: Mutex<HashMap<(String, String), Arc<VectorTree>>>,
}

impl VectorTreeCache {
    /// `field`'s current tree in `manifest`, `None` when there is none or
    /// it cannot be read (logged; callers then use the unaligned path).
    pub fn current(
        &self,
        manifest: &Manifest,
        data_dir: &Path,
        namespace: &NamespaceId,
        field: &str,
    ) -> Option<Arc<VectorTree>> {
        let (dir, footer, version) = current_tree_holder(manifest, data_dir, namespace, field)?;
        let key = (namespace.0.clone(), field.to_string());
        if let Some(tree) = self.trees.lock().unwrap().get(&key) {
            if tree.version() == version {
                return Some(Arc::clone(tree));
            }
        }
        let tree = match crate::SegmentReader::vector_tree(&dir, &footer, field) {
            Ok(Some(tree)) if tree.version() == version => Arc::new(tree),
            Ok(_) => return None,
            Err(e) => {
                eprintln!(
                    "WARN: vector tree: ns={} field={field} version={version} unreadable in {} ({e})",
                    namespace.0,
                    dir.display()
                );
                return None;
            }
        };
        self.trees.lock().unwrap().insert(key, Arc::clone(&tree));
        Some(tree)
    }
}

/// `external(leaf)`: the segment stores this leaf's centroid in its own
/// `vector.offsets`, so it is left out here.
pub fn encode_vector_tree(tree: &VectorTree, external: impl Fn(u32) -> bool) -> Vec<u8> {
    let p = tree.parts();
    let inline: Vec<usize> = (0..p.leaf_ids.len())
        .filter(|&s| !external(p.leaf_ids[s]))
        .collect();
    let mut out = Vec::with_capacity(64 + inline.len() * p.dim * 4 + p.leaf_ids.len() * 8);
    put_u32(&mut out, VECTOR_TREE_MAGIC);
    put_u32(&mut out, VECTOR_TREE_FORMAT);
    out.extend_from_slice(&p.version.to_le_bytes());
    put_u32(&mut out, p.dim as u32);
    put_u32(&mut out, p.config.fanout as u32);
    out.extend_from_slice(&p.config.beam_factor.to_le_bytes());
    put_u32(&mut out, p.config.min_beam as u32);
    put_u32(&mut out, p.next_leaf);
    put_u32(&mut out, p.leaf_ids.len() as u32);
    p.leaf_ids.iter().for_each(|&v| put_u32(&mut out, v));
    p.leaf_parent.iter().for_each(|&v| put_u32(&mut out, v));
    put_u32(&mut out, inline.len() as u32);
    inline.iter().for_each(|&s| put_u32(&mut out, s as u32));
    for &s in &inline {
        put_f32s(&mut out, &p.leaf_centroids[s * p.dim..(s + 1) * p.dim]);
    }
    put_u32(&mut out, p.levels.len() as u32);
    for level in &p.levels {
        put_u32(&mut out, level.parent.len() as u32);
        level.parent.iter().for_each(|&v| put_u32(&mut out, v));
        put_f32s(&mut out, &level.centroids);
        for children in &level.children {
            put_u32(&mut out, children.len() as u32);
            children.iter().for_each(|&v| put_u32(&mut out, v));
        }
    }
    put_u32(&mut out, p.forward.len() as u32);
    for (leaf, f) in &p.forward {
        put_u32(&mut out, *leaf);
        out.extend_from_slice(&f.version.to_le_bytes());
        put_u32(&mut out, f.successors.len() as u32);
        f.successors.iter().for_each(|&v| put_u32(&mut out, v));
    }
    let crc = crc32fast::hash(&out);
    put_u32(&mut out, crc);
    out
}

/// `external(leaf)`: the centroid of a leaf the object left out (format 2).
pub fn decode_vector_tree(
    bytes: &[u8],
    external: impl Fn(u32) -> Option<Vec<f32>>,
) -> Result<VectorTree, KoshaError> {
    let corrupt = |what: &str| KoshaError::CorruptSegment(format!("vector tree: {what}"));
    if bytes.len() < 12 {
        return Err(corrupt("truncated"));
    }
    let (body, crc) = bytes.split_at(bytes.len() - 4);
    if crc32fast::hash(body) != u32::from_le_bytes(crc.try_into().unwrap()) {
        return Err(corrupt("checksum mismatch"));
    }
    let mut r = Reader(body);
    if r.u32()? != VECTOR_TREE_MAGIC {
        return Err(corrupt("bad magic"));
    }
    let format = r.u32()?;
    if format != 1 && format != VECTOR_TREE_FORMAT {
        return Err(corrupt(&format!("unknown format {format}")));
    }
    let version = r.u64()?;
    let dim = r.u32()? as usize;
    let config = TreeConfig {
        fanout: r.u32()? as usize,
        beam_factor: r.f32()?,
        min_beam: r.u32()? as usize,
    };
    let next_leaf = r.u32()?;
    let n = r.u32()? as usize;
    let leaf_ids = r.u32s(n)?;
    let leaf_parent = r.u32s(n)?;
    let size = |count: usize| count.checked_mul(dim).ok_or_else(|| corrupt("size"));
    let leaf_centroids = if format == 1 {
        r.f32s(size(n)?)?
    } else {
        let inline = r.u32()? as usize;
        let slots = r.u32s(inline)?;
        let rows = r.f32s(size(inline)?)?;
        let mut have: Vec<Option<&[f32]>> = vec![None; n];
        for (i, &s) in slots.iter().enumerate() {
            *have
                .get_mut(s as usize)
                .ok_or_else(|| corrupt("inline slot"))? = Some(&rows[i * dim..(i + 1) * dim]);
        }
        let mut all = Vec::with_capacity(size(n)?);
        for (slot, row) in have.into_iter().enumerate() {
            match row {
                Some(row) => all.extend_from_slice(row),
                None => {
                    let c = external(leaf_ids[slot])
                        .filter(|c| c.len() == dim)
                        .ok_or_else(|| corrupt("centroid of an external leaf missing"))?;
                    all.extend_from_slice(&c);
                }
            }
        }
        all
    };
    let mut levels = Vec::new();
    for _ in 0..r.u32()? {
        let nodes = r.u32()? as usize;
        let parent = r.u32s(nodes)?;
        let centroids = r.f32s(nodes.checked_mul(dim).ok_or_else(|| corrupt("size"))?)?;
        let mut children = Vec::with_capacity(nodes.min(body.len() / 4));
        for _ in 0..nodes {
            let len = r.u32()? as usize;
            children.push(r.u32s(len)?);
        }
        levels.push(Level {
            centroids,
            children,
            parent,
        });
    }
    let mut forward = BTreeMap::new();
    for _ in 0..r.u32()? {
        let leaf = r.u32()?;
        let version = r.u64()?;
        let len = r.u32()? as usize;
        let successors = r.u32s(len)?;
        forward.insert(
            leaf,
            Forward {
                version,
                successors,
            },
        );
    }
    if !r.0.is_empty() {
        return Err(corrupt("trailing bytes"));
    }
    VectorTree::from_parts(TreeParts {
        version,
        dim,
        config,
        next_leaf,
        leaf_ids,
        leaf_centroids,
        leaf_parent,
        levels,
        forward,
    })
    .map_err(|e| corrupt(&e.to_string()))
}

pub fn encode_vector_leaves(tree_version: u64, leaves: &[Vec<u32>]) -> Vec<u8> {
    let mut out = Vec::with_capacity(20 + leaves.len() * 8);
    put_u32(&mut out, VECTOR_LEAVES_MAGIC);
    put_u32(&mut out, VECTOR_LEAVES_FORMAT);
    out.extend_from_slice(&tree_version.to_le_bytes());
    put_u32(&mut out, leaves.len() as u32);
    for posting in leaves {
        put_u32(&mut out, posting.len() as u32);
        posting.iter().for_each(|&v| put_u32(&mut out, v));
    }
    out
}

/// `(tree version, the leaves of each posting)`.
pub fn decode_vector_leaves(bytes: &[u8]) -> Result<(u64, Vec<Vec<u32>>), KoshaError> {
    let corrupt = |what: &str| KoshaError::CorruptSegment(format!("vector leaves: {what}"));
    let mut r = Reader(bytes);
    if r.u32()? != VECTOR_LEAVES_MAGIC {
        return Err(corrupt("bad magic"));
    }
    let format = r.u32()?;
    let version = r.u64()?;
    let count = r.u32()? as usize;
    let leaves = match format {
        1 => r.u32s(count)?.into_iter().map(|l| vec![l]).collect(),
        VECTOR_LEAVES_FORMAT => {
            let mut out = Vec::with_capacity(count.min(bytes.len() / 4));
            for _ in 0..count {
                let n = r.u32()? as usize;
                out.push(r.u32s(n)?);
            }
            out
        }
        _ => return Err(corrupt(&format!("unknown format {format}"))),
    };
    if !r.0.is_empty() {
        return Err(corrupt("trailing bytes"));
    }
    Ok((version, leaves))
}

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_f32s(out: &mut Vec<u8>, v: &[f32]) {
    v.iter()
        .for_each(|x| out.extend_from_slice(&x.to_le_bytes()));
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], KoshaError> {
        if self.0.len() < n {
            return Err(KoshaError::CorruptSegment(
                "vector tree/leaves: truncated".into(),
            ));
        }
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        Ok(head)
    }
    fn u32(&mut self) -> Result<u32, KoshaError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, KoshaError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, KoshaError> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u32s(&mut self, n: usize) -> Result<Vec<u32>, KoshaError> {
        let bytes = self.take(
            n.checked_mul(4)
                .ok_or_else(|| KoshaError::CorruptSegment("vector tree/leaves: size".into()))?,
        )?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect())
    }
    fn f32s(&mut self, n: usize) -> Result<Vec<f32>, KoshaError> {
        Ok(self.u32s(n)?.into_iter().map(f32::from_bits).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kosha_vector_spfresh::hierarchy::NamespaceIndex;
    use kosha_vector_spfresh::{normalize_in_place, ClusterIndexConfig, DeterministicRng};

    fn tree() -> VectorTree {
        let mut rng = DeterministicRng::new(3);
        let rows: Vec<(u32, Vec<f32>)> = (0..1_500)
            .map(|i| {
                let mut v: Vec<f32> = (0..16).map(|_| rng.next_f32_range(-1.0, 1.0)).collect();
                normalize_in_place(&mut v);
                (i, v)
            })
            .collect();
        let mut cfg = ClusterIndexConfig::new(16);
        cfg.max_posting_size = 24;
        cfg.target_posting_size = 12;
        cfg.min_posting_size = 4;
        let tree_cfg = TreeConfig {
            fanout: 6,
            beam_factor: 2.0,
            min_beam: 3,
        };
        let mut ns = NamespaceIndex::build(&rows[..1_000], cfg, tree_cfg).unwrap();
        ns.apply_batch(rows[1_000..].to_vec(), &[1, 2, 3]).unwrap();
        ns.tree().clone()
    }

    #[test]
    fn tree_round_trips_with_levels_and_forward_entries() {
        let t = tree();
        assert!(t.levels() >= 2);
        assert!(!t.parts().forward.is_empty());
        let bytes = encode_vector_tree(&t, |_| false);
        assert_eq!(decode_vector_tree(&bytes, |_| None).unwrap(), t);
    }

    #[test]
    fn external_leaf_centroids_are_left_out_and_filled_back_in() {
        let t = tree();
        let even = |leaf: u32| leaf.is_multiple_of(2);
        let full = encode_vector_tree(&t, |_| false);
        let slim = encode_vector_tree(&t, even);
        let external = t.leaf_ids().iter().filter(|&&l| even(l)).count();
        assert_eq!(full.len() - slim.len(), external * (t.dim() * 4 + 4));
        let lookup = |leaf: u32| even(leaf).then(|| t.leaf_centroid(leaf).unwrap().to_vec());
        assert_eq!(decode_vector_tree(&slim, lookup).unwrap(), t);
        assert!(
            decode_vector_tree(&slim, |_| None).is_err(),
            "missing centroids refused"
        );
    }

    #[test]
    fn corrupt_or_truncated_trees_are_refused() {
        let bytes = encode_vector_tree(&tree(), |_| false);
        let mut flipped = bytes.clone();
        flipped[40] ^= 1;
        assert!(decode_vector_tree(&flipped, |_| None).is_err());
        assert!(decode_vector_tree(&bytes[..bytes.len() / 2], |_| None).is_err());
        assert!(decode_vector_tree(&[], |_| None).is_err());
    }

    #[test]
    fn leaves_round_trip_and_refuse_garbage() {
        let postings = vec![vec![3], vec![1, 4], vec![1, 5, 9]];
        let bytes = encode_vector_leaves(7, &postings);
        assert_eq!(decode_vector_leaves(&bytes).unwrap(), (7, postings));
        assert!(decode_vector_leaves(&bytes[..bytes.len() - 1]).is_err());
        assert!(decode_vector_leaves(b"KVOF\x01\0\0\0").is_err());
    }

    #[test]
    fn format_one_leaves_still_decode() {
        let mut v1 = Vec::new();
        put_u32(&mut v1, VECTOR_LEAVES_MAGIC);
        put_u32(&mut v1, 1);
        v1.extend_from_slice(&3u64.to_le_bytes());
        put_u32(&mut v1, 2);
        put_u32(&mut v1, 8);
        put_u32(&mut v1, 6);
        assert_eq!(
            decode_vector_leaves(&v1).unwrap(),
            (3, vec![vec![8], vec![6]])
        );
    }
}
