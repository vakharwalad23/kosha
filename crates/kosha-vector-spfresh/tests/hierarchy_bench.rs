//! Ignored benches for the namespace vector tree on real embeddings.
//!
//! Data: a directory from `scripts/bench/prep_dbpedia.py` in
//! `KOSHA_BENCH_DBPEDIA` (`base.f32`, `queries.f32`, `gt100.u32`,
//! `meta.json`); without it, a small synthetic mixture. Every experiment
//! writes a CSV to `KOSHA_BENCH_OUT` (default `target/hierarchy-bench`)
//! and prints the cheapest configuration per recall target.
//!
//! ```sh
//! KOSHA_BENCH_DBPEDIA=/data/dbpedia-200k KOSHA_BENCH_OUT=/results/200k \
//!   cargo test --release -p kosha-vector-spfresh --test hierarchy_bench \
//!   -- --ignored --nocapture --test-threads 1
//! ```
//!
//! `KOSHA_BENCH_BASE` / `KOSHA_BENCH_QUERIES` cap the rows used (ground
//! truth is recomputed when the base is capped). Latency is single-threaded
//! per query unless a column says otherwise; it is in-memory scoring, no I/O.

// kosha-segment's compaction writer, as compaction_merge.rs models it.
#[allow(dead_code)]
#[path = "common/compaction.rs"]
mod compaction;

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::PathBuf;
use std::time::Instant;

use kosha_vector_spfresh::hierarchy::{
    compact_aligned, AssignOptions, LeafGroup, LeafRemap, NamespaceIndex, TreeConfig, VectorTree,
};
use kosha_vector_spfresh::{
    dot, encode_rabitq, mean_vector, normalize_in_place, ClusterIndex, ClusterIndexConfig,
    DeterministicRng, PostingSnapshot, RaBitQCode, RaBitQQuery, RaBitQRotation,
};

const K: usize = 10;
const TARGETS: [f64; 3] = [0.90, 0.95, 0.98];

// ---------------------------------------------------------------- data

struct Data {
    dim: usize,
    base: Vec<f32>,
    queries: Vec<f32>,
    /// Exact top-`K` base rows per query over the whole base.
    gt: Vec<Vec<u32>>,
    name: String,
}

impl Data {
    fn n(&self) -> usize {
        self.base.len() / self.dim
    }
    fn nq(&self) -> usize {
        self.queries.len() / self.dim
    }
    fn row(&self, id: u32) -> &[f32] {
        &self.base[id as usize * self.dim..(id as usize + 1) * self.dim]
    }
    fn query(&self, q: usize) -> &[f32] {
        &self.queries[q * self.dim..(q + 1) * self.dim]
    }
    fn rows(&self, ids: impl IntoIterator<Item = u32>) -> Vec<(u32, Vec<f32>)> {
        ids.into_iter()
            .map(|id| (id, self.row(id).to_vec()))
            .collect()
    }
}

fn env_usize(key: &str) -> Option<usize> {
    std::env::var(key).ok()?.parse().ok()
}

fn read_f32(path: &PathBuf, limit: usize) -> Vec<f32> {
    use std::io::Read;
    let mut bytes = Vec::with_capacity(limit * 4);
    std::fs::File::open(path)
        .and_then(|f| f.take(limit as u64 * 4).read_to_end(&mut bytes))
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn load() -> Data {
    load_with(true)
}

/// [`load`]; without `gt` a capped base skips recomputing ground truth.
fn load_with(gt: bool) -> Data {
    let cap_base = env_usize("KOSHA_BENCH_BASE");
    let cap_q = env_usize("KOSHA_BENCH_QUERIES");
    let Ok(dir) = std::env::var("KOSHA_BENCH_DBPEDIA") else {
        return synthetic(cap_base.unwrap_or(20_000), cap_q.unwrap_or(200));
    };
    let dir = PathBuf::from(dir);
    let meta = std::fs::read_to_string(dir.join("meta.json")).expect("meta.json");
    let field = |key: &str| -> usize {
        let at = meta.find(&format!("\"{key}\"")).expect(key);
        meta[at..]
            .split(':')
            .nth(1)
            .unwrap()
            .trim_start()
            .split(|c: char| !c.is_ascii_digit())
            .next()
            .unwrap()
            .parse()
            .unwrap()
    };
    let (dim, n_full, nq_full) = (field("dim"), field("base"), field("queries"));
    let n = cap_base.unwrap_or(n_full).min(n_full);
    let nq = cap_q.unwrap_or(nq_full).min(nq_full);
    let base = read_f32(&dir.join("base.f32"), n * dim);
    let queries = read_f32(&dir.join("queries.f32"), nq * dim);
    let mut data = Data {
        dim,
        base,
        queries,
        gt: Vec::new(),
        name: format!("dbpedia-{n}"),
    };
    let stored = std::fs::read(dir.join("gt100.u32"))
        .ok()
        .filter(|_| n == n_full);
    data.gt = if let Some(raw) = stored {
        raw.as_chunks::<400>()
            .0
            .iter()
            .take(nq)
            .map(|row| {
                row.as_chunks::<4>()
                    .0
                    .iter()
                    .take(K)
                    .map(|c| u32::from_le_bytes(*c))
                    .collect()
            })
            .collect()
    } else if gt {
        let all: Vec<u32> = (0..n as u32).collect();
        exact_topk(&data, &all, None)
    } else {
        Vec::new()
    };
    data
}

fn synthetic(n: usize, nq: usize) -> Data {
    let dim = 64;
    let mut rng = DeterministicRng::new(42);
    let centres: Vec<Vec<f32>> = (0..256)
        .map(|_| unit((0..dim).map(|_| rng.next_f32_range(-1.0, 1.0)).collect()))
        .collect();
    let sample = |rng: &mut DeterministicRng| {
        let c = &centres[rng.next_usize(centres.len())];
        unit(
            c.iter()
                .map(|x| x + rng.next_f32_range(-0.3, 0.3))
                .collect(),
        )
    };
    let base: Vec<f32> = (0..n).flat_map(|_| sample(&mut rng)).collect();
    let queries: Vec<f32> = (0..nq).flat_map(|_| sample(&mut rng)).collect();
    let mut data = Data {
        dim,
        base,
        queries,
        gt: Vec::new(),
        name: format!("synthetic-{n}"),
    };
    let all: Vec<u32> = (0..n as u32).collect();
    data.gt = exact_topk(&data, &all, None);
    data
}

fn unit(mut v: Vec<f32>) -> Vec<f32> {
    normalize_in_place(&mut v);
    v
}

fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

/// Exact top-`K` among `live` (optionally only rows passing `filter`),
/// one list per query; parallel over queries.
fn exact_topk(data: &Data, live: &[u32], filter: Option<&[bool]>) -> Vec<Vec<u32>> {
    let nq = data.nq();
    let chunk = nq.div_ceil(threads());
    let mut out = vec![Vec::new(); nq];
    std::thread::scope(|s| {
        for (c, slot) in out.chunks_mut(chunk).enumerate() {
            s.spawn(move || {
                for (i, res) in slot.iter_mut().enumerate() {
                    let q = data.query(c * chunk + i);
                    let mut top = TopK::new(K);
                    for &id in live {
                        if filter.is_none_or(|f| f[id as usize]) {
                            top.push(id, dot(q, data.row(id)));
                        }
                    }
                    *res = top.ids();
                }
            });
        }
    });
    out
}

struct TopK {
    k: usize,
    items: Vec<(f32, u32)>,
}

impl TopK {
    fn new(k: usize) -> Self {
        Self {
            k,
            items: Vec::with_capacity(k + 1),
        }
    }
    fn floor(&self) -> f32 {
        if self.items.len() < self.k {
            f32::NEG_INFINITY
        } else {
            self.items[self.k - 1].0
        }
    }
    fn push(&mut self, id: u32, s: f32) {
        if s <= self.floor() {
            return;
        }
        let at = self.items.partition_point(|x| x.0 >= s);
        self.items.insert(at, (s, id));
        self.items.truncate(self.k);
    }
    fn ids(&self) -> Vec<u32> {
        self.items.iter().map(|x| x.1).collect()
    }
}

fn recall(found: &[u32], gt: &[u32]) -> f64 {
    let f: HashSet<u32> = found.iter().copied().collect();
    gt.iter().filter(|id| f.contains(id)).count() as f64 / gt.len().max(1) as f64
}

// ---------------------------------------------------------------- output

struct Csv {
    path: PathBuf,
    out: String,
}

impl Csv {
    fn new(data: &Data, name: &str, header: &str) -> Self {
        let dir = out_dir();
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("{}-{name}.csv", data.name));
        Self {
            path,
            out: format!("{header}\n"),
        }
    }
    fn row(&mut self, line: String) {
        println!("{line}");
        self.out.push_str(&line);
        self.out.push('\n');
    }
}

impl Drop for Csv {
    fn drop(&mut self) {
        std::fs::File::create(&self.path)
            .and_then(|mut f| f.write_all(self.out.as_bytes()))
            .unwrap();
        println!("wrote {}", self.path.display());
    }
}

fn environment() -> String {
    let cpus = std::fs::read_to_string("/sys/fs/cgroup/cpuset.cpus.effective").unwrap_or_default();
    let mem = std::fs::read_to_string("/sys/fs/cgroup/memory.max").unwrap_or_default();
    format!(
        "threads={} cpuset={} memory.max={} arch={}",
        threads(),
        cpus.trim(),
        mem.trim(),
        std::env::consts::ARCH
    )
}

fn peak_rss_mb() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM"))
                .and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok())
        })
        .map_or(0.0, |kb| kb / 1024.0)
}

fn percentile(mut v: Vec<f64>, p: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * p).round() as usize]
}

/// One point of a recall/cost curve.
#[derive(Clone, Debug, Default)]
struct Point {
    label: String,
    budget: usize,
    recall: f64,
    postings: f64,
    fragments: f64,
    reads: f64,
    vectors: f64,
    centroids: f64,
    bytes: f64,
    p50_ms: f64,
    p99_ms: f64,
}

const POINT_HEADER: &str =
    "label,budget,recall,postings,fragments,reads,vectors,centroids,bytes,p50_ms,p99_ms";

/// What one query cost: `fragments` postings read, in `reads` coalesced
/// ranged reads.
struct Cost {
    ids: Vec<u32>,
    postings: usize,
    fragments: usize,
    reads: usize,
    vectors: usize,
    centroids: usize,
    bytes: usize,
}

impl Point {
    fn csv(&self) -> String {
        format!(
            "{},{},{:.4},{:.1},{:.1},{:.1},{:.0},{:.0},{:.0},{:.3},{:.3}",
            self.label,
            self.budget,
            self.recall,
            self.postings,
            self.fragments,
            self.reads,
            self.vectors,
            self.centroids,
            self.bytes,
            self.p50_ms,
            self.p99_ms
        )
    }
}

#[derive(Clone, Copy)]
enum Key {
    Latency,
    Bytes,
}

fn summarize(title: &str, points: &[Point], key: Key) -> String {
    let by = match key {
        Key::Latency => "p50 latency",
        Key::Bytes => "bytes read",
    };
    let mut s = format!("cheapest per recall target ({title}, by {by}):\n");
    let mut labels: Vec<&str> = Vec::new();
    for p in points {
        if !labels.contains(&p.label.as_str()) {
            labels.push(&p.label);
        }
    }
    for label in labels {
        for t in TARGETS {
            let best = points
                .iter()
                .filter(|p| p.label == label && p.recall >= t)
                .min_by(|a, b| match key {
                    Key::Latency => a.p50_ms.total_cmp(&b.p50_ms),
                    Key::Bytes => a.bytes.total_cmp(&b.bytes),
                });
            match best {
                Some(p) => writeln!(
                    s,
                    "  {label} @{t:.2}: budget={} recall={:.4} postings={:.0} fragments={:.0} \
                     reads={:.0} vectors={:.0} centroids={:.0} kb={:.0} p50={:.2}ms p99={:.2}ms",
                    p.budget,
                    p.recall,
                    p.postings,
                    p.fragments,
                    p.reads,
                    p.vectors,
                    p.centroids,
                    p.bytes / 1024.0,
                    p.p50_ms,
                    p.p99_ms
                ),
                None => writeln!(s, "  {label} @{t:.2}: not reached"),
            }
            .unwrap();
        }
    }
    print!("{s}");
    s
}

// ---------------------------------------------------------------- shapes

/// kosha-server merges ranged reads of one file closer than this
/// (`doc_spans` `coalesce_gap`).
const COALESCE_GAP: u64 = 64 * 1024;

/// Ranged reads for postings `sorted` (ascending) of a layout where posting
/// `i` spans bytes `off[i]..off[i + 1]`; `same_file` says whether two
/// postings are in one file.
fn coalesced_reads(
    sorted: &[usize],
    off: &[u64],
    same_file: impl Fn(usize, usize) -> bool,
) -> usize {
    let breaks = sorted
        .windows(2)
        .filter(|w| !same_file(w[0], w[1]) || off[w[1]] - off[w[0] + 1] > COALESCE_GAP)
        .count();
    breaks + usize::from(!sorted.is_empty())
}

/// kosha today: every segment clusters itself; a query ranks every
/// segment's centroids by raw distance (#458) under one global budget.
struct Segmented {
    dim: usize,
    centroids: Vec<f32>,
    members: Vec<Vec<u32>>,
    /// Segment of each posting, and posting byte offsets across segments.
    segment: Vec<u32>,
    off: Vec<u64>,
}

struct Probe {
    ids: Vec<u32>,
    vectors: usize,
    fragments: usize,
    reads: usize,
    centroids: usize,
}

impl Segmented {
    fn new(dim: usize) -> Self {
        Self {
            dim,
            centroids: Vec::new(),
            members: Vec::new(),
            segment: Vec::new(),
            off: vec![0],
        }
    }

    fn build(data: &Data, segments: &[Vec<u32>], cfg: &ClusterIndexConfig) -> Self {
        let mut s = Self::new(data.dim);
        for seg in segments {
            s.add(postings_of(data, &clustered(data, seg, cfg)));
        }
        s
    }

    /// Adds one segment's postings.
    fn add(&mut self, postings: Vec<PostingSnapshot>) {
        let seg = self.segment.last().map_or(0, |s| s + 1);
        let entry = (self.dim * 4 + 4) as u64;
        for p in postings {
            self.centroids.extend(unit(p.centroid));
            let last = *self.off.last().unwrap();
            self.off.push(last + p.entries.len() as u64 * entry);
            self.members
                .push(p.entries.into_iter().map(|e| e.0).collect());
            self.segment.push(seg);
        }
    }

    fn len(&self) -> usize {
        self.members.len()
    }

    fn search(&self, data: &Data, q: &[f32], budget: usize, dead: &[bool]) -> Probe {
        let mut ranked: Vec<(f32, u32)> = self
            .centroids
            .chunks_exact(self.dim)
            .enumerate()
            .map(|(i, c)| (-dot(q, c), i as u32))
            .collect();
        let b = budget.min(ranked.len());
        if b > 0 && b < ranked.len() {
            ranked.select_nth_unstable_by(b - 1, |a, b| a.0.total_cmp(&b.0));
        }
        let mut top = TopK::new(K);
        let mut vectors = 0;
        for &(_, p) in &ranked[..b] {
            for &id in &self.members[p as usize] {
                if !dead[id as usize] {
                    vectors += 1;
                    top.push(id, dot(q, data.row(id)));
                }
            }
        }
        let mut chosen: Vec<usize> = ranked[..b].iter().map(|&(_, p)| p as usize).collect();
        chosen.sort_unstable();
        let reads = coalesced_reads(&chosen, &self.off, |a, b| {
            self.segment[a] == self.segment[b]
        });
        Probe {
            ids: top.ids(),
            vectors,
            fragments: b,
            reads,
            centroids: self.len(),
        }
    }
}

/// Leaf-aligned segments: one namespace tree; each segment stores its
/// vectors as postings keyed by the leaves current when it was written.
struct Aligned {
    tree: VectorTree,
    /// Per segment, in on-disk order: (leaves the posting holds, members).
    segments: Vec<Vec<(Vec<u32>, Vec<u32>)>>,
}

/// What kosha-query keeps per segment for a tree version: the leaf remap,
/// plus posting byte offsets for the read count.
struct SegmentView {
    remap: LeafRemap,
    off: Vec<u64>,
}

impl Aligned {
    fn views(&self, dim: usize) -> Vec<SegmentView> {
        let entry = (dim * 4 + 4) as u64;
        self.segments
            .iter()
            .map(|seg| {
                let leaves: Vec<Vec<u32>> = seg.iter().map(|p| p.0.clone()).collect();
                let mut off = vec![0u64];
                for (_, ids) in seg {
                    off.push(off.last().unwrap() + ids.len() as u64 * entry);
                }
                SegmentView {
                    remap: self
                        .tree
                        .remap(&leaves)
                        .expect("forward table covers the segment"),
                    off,
                }
            })
            .collect()
    }

    fn search(
        &self,
        data: &Data,
        q: &[f32],
        leaves: usize,
        dead: &[bool],
        flat: bool,
        views: &[SegmentView],
    ) -> Probe {
        let routed = if flat {
            self.tree.route_flat(q, leaves)
        } else {
            self.tree.route(q, leaves)
        };
        let mut top = TopK::new(K);
        let (mut vectors, mut fragments, mut reads) = (0, 0, 0);
        for (seg, view) in self.segments.iter().zip(views) {
            let mut chosen: Vec<usize> = view
                .remap
                .postings_for(&routed.leaves)
                .into_iter()
                .map(|(p, _)| p as usize)
                .collect();
            fragments += chosen.len();
            for &p in &chosen {
                for &id in &seg[p].1 {
                    if !dead[id as usize] {
                        vectors += 1;
                        top.push(id, dot(q, data.row(id)));
                    }
                }
            }
            chosen.sort_unstable();
            reads += coalesced_reads(&chosen, &view.off, |_, _| true);
        }
        Probe {
            ids: top.ids(),
            vectors,
            fragments,
            reads,
            centroids: routed.scored,
        }
    }

    /// A segment written by a flush (or a compaction that does not
    /// rebalance) from `postings`.
    fn push_segment(&mut self, postings: Vec<(Vec<u32>, PostingSnapshot)>) {
        self.segments.push(
            postings
                .into_iter()
                .map(|(leaves, p)| (leaves, p.entries.into_iter().map(|e| e.0).collect()))
                .collect(),
        );
    }
}

fn out_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("KOSHA_BENCH_OUT").unwrap_or_else(|_| "target/hierarchy-bench".into()),
    )
}

/// Member ids of each posting of a from-scratch build over `ids`. A build
/// at 1536-d takes minutes single-threaded, so the result is cached in
/// `KOSHA_BENCH_OUT` per data set, id list and posting bounds.
fn clustered(data: &Data, ids: &[u32], cfg: &ClusterIndexConfig) -> Vec<Vec<u32>> {
    let key = ids.iter().fold(
        (ids.len() as u64) ^ ((cfg.max_posting_size as u64) << 40),
        |h, &id| h.wrapping_mul(1_000_003).wrapping_add(id as u64),
    );
    let path = out_dir().join(format!("cache-{}-{key:016x}.u32", data.name));
    if let Ok(bytes) = std::fs::read(&path) {
        let words: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let mut groups = Vec::new();
        let mut at = 0;
        while at < words.len() {
            let len = words[at] as usize;
            groups.push(words[at + 1..at + 1 + len].to_vec());
            at += 1 + len;
        }
        return groups;
    }
    let groups: Vec<Vec<u32>> = ClusterIndex::build(&data.rows(ids.iter().copied()), cfg.clone())
        .unwrap()
        .snapshot()
        .into_iter()
        .map(|p| p.entries.into_iter().map(|e| e.0).collect())
        .collect();
    let mut bytes = Vec::new();
    for g in &groups {
        bytes.extend((g.len() as u32).to_le_bytes());
        g.iter().for_each(|id| bytes.extend(id.to_le_bytes()));
    }
    std::fs::create_dir_all(out_dir()).unwrap();
    std::fs::write(&path, bytes).unwrap();
    groups
}

fn postings_of(data: &Data, groups: &[Vec<u32>]) -> Vec<PostingSnapshot> {
    groups
        .iter()
        .map(|ids| {
            let entries = data.rows(ids.iter().copied());
            PostingSnapshot {
                centroid: mean_vector(entries.iter().map(|e| e.1.as_slice()), data.dim),
                entries,
                radius: 0.0,
            }
        })
        .collect()
}

fn namespace(data: &Data, ids: &[u32], cfg: &ClusterIndexConfig) -> NamespaceIndex {
    let groups = clustered(data, ids, cfg);
    NamespaceIndex::from_postings(postings_of(data, &groups), cfg.clone(), tree_config()).unwrap()
}

fn leaf_config(dim: usize) -> ClusterIndexConfig {
    ClusterIndexConfig::new(dim)
}

fn tree_config() -> TreeConfig {
    TreeConfig {
        fanout: env_usize("KOSHA_BENCH_FANOUT").unwrap_or(64),
        beam_factor: 2.0,
        min_beam: 32,
    }
}

fn split_even(ids: &[u32], parts: usize) -> Vec<Vec<u32>> {
    let chunk = ids.len().div_ceil(parts);
    ids.chunks(chunk).map(<[u32]>::to_vec).collect()
}

fn budgets(total: usize) -> Vec<usize> {
    let mut v: Vec<usize> = [0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.07, 0.10, 0.15]
        .iter()
        .map(|f| ((total as f64 * f).ceil() as usize).max(1))
        .collect();
    v.dedup();
    v
}

/// A [`Cost`] of single-file leaf scans: one read per posting.
fn cost(
    ids: Vec<u32>,
    postings: usize,
    fragments: usize,
    vectors: usize,
    centroids: usize,
    bytes: usize,
) -> Cost {
    Cost {
        ids,
        postings,
        fragments,
        reads: fragments,
        vectors,
        centroids,
        bytes,
    }
}

/// Runs `f` for every query, timing each, and folds the results.
fn measure(
    data: &Data,
    gt: &[Vec<u32>],
    label: &str,
    budget: usize,
    f: impl Fn(&[f32]) -> Cost,
) -> Point {
    let nq = data.nq();
    let mut lat = Vec::with_capacity(nq);
    let mut sums = [0f64; 7];
    for (q, truth) in gt.iter().enumerate().take(nq) {
        let t = Instant::now();
        let c = f(data.query(q));
        lat.push(t.elapsed().as_secs_f64() * 1e3);
        for (s, v) in sums.iter_mut().zip([
            recall(&c.ids, truth),
            c.postings as f64,
            c.fragments as f64,
            c.reads as f64,
            c.vectors as f64,
            c.centroids as f64,
            c.bytes as f64,
        ]) {
            *s += v;
        }
    }
    let m = |i: usize| sums[i] / nq as f64;
    Point {
        label: label.to_string(),
        budget,
        recall: m(0),
        postings: m(1),
        fragments: m(2),
        reads: m(3),
        vectors: m(4),
        centroids: m(5),
        bytes: m(6),
        p50_ms: percentile(lat.clone(), 0.5),
        p99_ms: percentile(lat, 0.99),
    }
}

fn segmented_curve(
    data: &Data,
    gt: &[Vec<u32>],
    label: &str,
    s: &Segmented,
    dead: &[bool],
) -> Vec<Point> {
    let entry = data.dim * 4 + 4;
    budgets(s.len())
        .into_iter()
        .map(|b| {
            measure(data, gt, label, b, |q| {
                let p = s.search(data, q, b, dead);
                Cost {
                    ids: p.ids,
                    postings: b,
                    fragments: p.fragments,
                    reads: p.reads,
                    vectors: p.vectors,
                    centroids: p.centroids,
                    bytes: p.vectors * entry,
                }
            })
        })
        .collect()
}

fn aligned_curve(
    data: &Data,
    gt: &[Vec<u32>],
    label: &str,
    a: &Aligned,
    dead: &[bool],
    flat: bool,
) -> Vec<Point> {
    let entry = data.dim * 4 + 4;
    let views = a.views(data.dim);
    budgets(a.tree.leaf_count())
        .into_iter()
        .map(|b| {
            measure(data, gt, label, b, |q| {
                let p = a.search(data, q, b, dead, flat, &views);
                Cost {
                    ids: p.ids,
                    postings: b,
                    fragments: p.fragments,
                    reads: p.reads,
                    vectors: p.vectors,
                    centroids: p.centroids,
                    bytes: p.vectors * entry,
                }
            })
        })
        .collect()
}

/// The leaf-aligned layout of `segments` under `ns`'s leaves, each segment's
/// postings in tree order as the writer lays them out.
fn aligned_from_namespace(ns: &NamespaceIndex, segments: &[Vec<u32>]) -> Aligned {
    let tree = ns.tree().clone();
    let owner: HashMap<u32, u32> = ns
        .leaf_members()
        .into_iter()
        .flat_map(|(leaf, ids)| ids.into_iter().map(move |id| (id, leaf)))
        .collect();
    let segments = segments
        .iter()
        .map(|seg| {
            let mut by_leaf: HashMap<u32, Vec<u32>> = HashMap::new();
            for id in seg {
                by_leaf.entry(owner[id]).or_default().push(*id);
            }
            let mut v: Vec<(Vec<u32>, Vec<u32>)> =
                by_leaf.into_iter().map(|(l, ids)| (vec![l], ids)).collect();
            v.sort_unstable_by_key(|p| (tree.leaf_node(p.0[0]), p.0[0]));
            v
        })
        .collect();
    Aligned { tree, segments }
}

fn write_points(data: &Data, name: &str, points: &[Point], extra: &str, key: Key) {
    let mut csv = Csv::new(data, name, POINT_HEADER);
    for p in points {
        csv.row(p.csv());
    }
    let summary = summarize(name, points, key);
    let path = csv.path.with_extension("summary.txt");
    std::fs::write(path, format!("{}\n{extra}\n{summary}", environment())).unwrap();
}

// ---------------------------------------------------------------- E1

/// Fragmentation: the same vectors in 1, 4, 16, 64 segments, each
/// clustered on its own, against one namespace tree whose leaves every
/// segment shares (leaf-aligned).
#[test]
#[ignore]
fn fragmentation() {
    let data = load();
    println!("{} {}", data.name, environment());
    let all: Vec<u32> = (0..data.n() as u32).collect();
    let dead = vec![false; data.n()];
    let cfg = leaf_config(data.dim);
    let mut points = Vec::new();
    let mut extra = String::new();
    for parts in [1usize, 4, 16, 64] {
        let t = Instant::now();
        let s = Segmented::build(&data, &split_even(&all, parts), &cfg);
        writeln!(
            extra,
            "segmented/{parts}: {} postings, build {:.1}s",
            s.len(),
            t.elapsed().as_secs_f64()
        )
        .unwrap();
        points.extend(segmented_curve(
            &data,
            &data.gt,
            &format!("segmented/{parts}"),
            &s,
            &dead,
        ));
    }
    let t = Instant::now();
    let ns = namespace(&data, &all, &cfg);
    writeln!(
        extra,
        "tree: {} leaves, {} levels, build {:.1}s, peak_rss {:.0} MB",
        ns.tree().leaf_count(),
        ns.tree().levels(),
        t.elapsed().as_secs_f64(),
        peak_rss_mb()
    )
    .unwrap();
    for parts in [1usize, 16, 64] {
        let a = aligned_from_namespace(&ns, &split_even(&all, parts));
        points.extend(aligned_curve(
            &data,
            &data.gt,
            &format!("aligned/{parts}"),
            &a,
            &dead,
            false,
        ));
    }
    write_points(&data, "fragmentation", &points, &extra, Key::Latency);
}

// ---------------------------------------------------------------- E2/E6

struct Churn {
    initial: Vec<u32>,
    flushes: Vec<(Vec<u32>, Vec<u32>)>,
}

/// 75% of the rows live, then 10 flushes each inserting 2.5% from the rest
/// and deleting as many live rows. `drift` orders the inserts along a
/// random projection so each flush comes from a new region.
fn churn_workload(data: &Data, drift: bool) -> Churn {
    let n = data.n();
    let mut rng = DeterministicRng::new(7);
    let mut ids: Vec<u32> = (0..n as u32).collect();
    if drift {
        let dir = unit(
            (0..data.dim)
                .map(|_| rng.next_f32_range(-1.0, 1.0))
                .collect(),
        );
        ids.sort_by(|&a, &b| dot(data.row(a), &dir).total_cmp(&dot(data.row(b), &dir)));
    }
    let initial: Vec<u32> = ids[..n * 3 / 4].to_vec();
    let mut reservoir = ids[n * 3 / 4..].iter().copied();
    let per = n / 40;
    let mut live: Vec<u32> = initial.clone();
    let flushes = (0..10)
        .map(|_| {
            let ins: Vec<u32> = reservoir.by_ref().take(per).collect();
            let mut del = Vec::with_capacity(per);
            for _ in 0..per {
                let i = rng.next_usize(live.len());
                del.push(live.swap_remove(i));
            }
            live.extend(&ins);
            (ins, del)
        })
        .collect();
    Churn { initial, flushes }
}

fn churn(drift: bool) {
    let data = load();
    let name = if drift { "drift" } else { "churn" };
    println!("{} {name} {}", data.name, environment());
    let w = churn_workload(&data, drift);
    let cfg = leaf_config(data.dim);
    let mut dead = vec![true; data.n()];
    for &id in &w.initial {
        dead[id as usize] = false;
    }
    let mut extra = String::new();

    let t = Instant::now();
    let mut kosha = Segmented::build(&data, std::slice::from_ref(&w.initial), &cfg);
    // Per segment, the members of each posting: the inputs of today's compaction.
    let mut kosha_segments: Vec<Vec<Vec<u32>>> = vec![clustered(&data, &w.initial, &cfg)];
    let mut ns = namespace(&data, &w.initial, &cfg);
    writeln!(
        extra,
        "initial build x2: {:.1}s, {} leaves",
        t.elapsed().as_secs_f64(),
        ns.tree().leaf_count()
    )
    .unwrap();
    // Leaf-aligned flushes at several `min_posting`s (1: one posting per
    // leaf); the min_posting 1 layout feeds the merges below.
    let query_beam = AssignOptions {
        beam: tree_config().min_beam,
        min_posting: 1,
    };
    let mins = [1usize, 4, 16];
    let mut variants: Vec<Aligned> = mins
        .iter()
        .map(|_| aligned_from_namespace(&ns, std::slice::from_ref(&w.initial)))
        .collect();
    let mut ms: Vec<Vec<f64>> = vec![Vec::new(); 3 + mins.len()];
    let mut time = |slot: usize, f: &mut dyn FnMut()| {
        let t = Instant::now();
        f();
        ms[slot].push(t.elapsed().as_secs_f64() * 1e3);
    };
    for (ins, del) in &w.flushes {
        for &id in del {
            dead[id as usize] = true;
        }
        for &id in ins {
            dead[id as usize] = false;
        }
        let rows = data.rows(ins.iter().copied());
        let mut snap = Vec::new();
        time(0, &mut || {
            snap = ClusterIndex::build(&rows, cfg.clone()).unwrap().snapshot()
        });
        kosha_segments.push(
            snap.iter()
                .map(|p| p.entries.iter().map(|e| e.0).collect())
                .collect(),
        );
        kosha.add(snap);
        let mut delta = Default::default();
        time(1, &mut || {
            delta = ns.apply_batch(rows.clone(), del).unwrap()
        });
        time(2, &mut || {
            variants[0].tree.assign_postings(rows.clone(), query_beam);
        });
        for (i, (&min_posting, a)) in mins.iter().zip(&mut variants).enumerate() {
            let options = AssignOptions {
                min_posting,
                ..AssignOptions::default()
            };
            time(3 + i, &mut || {
                a.push_segment(a.tree.assign_postings(rows.clone(), options))
            });
        }
        writeln!(
            extra,
            "flush: lire splits={} merges={} tree_version={}",
            delta.splits,
            delta.merges,
            ns.tree().version()
        )
        .unwrap();
    }
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    write!(
        extra,
        "per flush of {}: segment build {:.0} ms, lire apply {:.0} ms, assign at the query \
         beam ({}) {:.0} ms",
        w.flushes[0].0.len(),
        mean(&ms[0]),
        mean(&ms[1]),
        query_beam.beam,
        mean(&ms[2]),
    )
    .unwrap();
    for (i, (min_posting, a)) in mins.iter().zip(&variants).enumerate() {
        let postings = a.segments[1..].iter().map(Vec::len).sum::<usize>() / w.flushes.len();
        write!(
            extra,
            ", beam {} min_posting {min_posting} {:.0} ms ({postings} postings)",
            AssignOptions::default().beam,
            mean(&ms[3 + i])
        )
        .unwrap();
    }
    writeln!(extra).unwrap();

    let live: Vec<u32> = (0..data.n() as u32)
        .filter(|&i| !dead[i as usize])
        .collect();
    let gt = exact_topk(&data, &live, None);
    let mut points = segmented_curve(&data, &gt, "kosha/1+10", &kosha, &dead);
    let lire = aligned_from_namespace(&ns, std::slice::from_ref(&live));
    points.extend(aligned_curve(&data, &gt, "lire-tree", &lire, &dead, false));
    drop((lire, ns));
    for (min_posting, a) in mins.iter().zip(&variants) {
        let label = format!("aligned/1+10-m{min_posting}");
        points.extend(aligned_curve(&data, &gt, &label, a, &dead, false));
    }
    variants.truncate(1);
    let aligned = variants.pop().unwrap();

    let deleted: HashSet<u32> = (0..data.n() as u32).filter(|&i| dead[i as usize]).collect();
    // Today's tiered merge of the ten flush segments: adopt, absorb, LIRE.
    let inputs = kosha_segments[1..]
        .iter()
        .map(|seg| compaction::Input::Postings(postings_of(&data, seg)))
        .collect();
    let t = Instant::now();
    let tail = compaction::lire_merge(inputs, &deleted, &cfg);
    let kosha_tail_ms = t.elapsed().as_secs_f64() * 1e3;
    let mut kosha_tail = Segmented::new(data.dim);
    kosha_tail.add(postings_of(&data, &kosha_segments[0]));
    kosha_tail.add(tail.snapshot());
    drop(tail);
    writeln!(
        extra,
        "kosha flush segments merged (adopt + absorb + LIRE): {kosha_tail_ms:.0} ms"
    )
    .unwrap();
    points.extend(segmented_curve(&data, &gt, "kosha/1+1", &kosha_tail, &dead));
    drop(kosha_tail);

    let groups_of = |segments: &[Vec<(Vec<u32>, Vec<u32>)>]| -> Vec<LeafGroup> {
        segments
            .iter()
            .flatten()
            .map(|(leaves, ids)| {
                let live = ids.iter().copied().filter(|&id| !dead[id as usize]);
                (leaves.clone(), data.rows(live))
            })
            .filter(|(_, m)| !m.is_empty())
            .collect()
    };

    // The ten flush segments merged by leaf, no LIRE: what a small tiered
    // compaction does to aligned segments.
    let t = Instant::now();
    let mut tail_tree = aligned.tree.clone();
    let (tail, _) = compact_aligned(
        &mut tail_tree,
        groups_of(&aligned.segments[1..]),
        cfg.clone(),
        false,
        AssignOptions::default().min_posting,
    )
    .unwrap();
    let tail_ms = t.elapsed().as_secs_f64() * 1e3;
    let mut merged_tail = Aligned {
        tree: tail_tree,
        segments: vec![aligned.segments[0].clone()],
    };
    merged_tail.push_segment(tail);
    writeln!(
        extra,
        "flush segments merged by leaf (no LIRE): {tail_ms:.0} ms, {} postings",
        merged_tail.segments[1].len()
    )
    .unwrap();
    points.extend(aligned_curve(
        &data,
        &gt,
        "aligned/1+1",
        &merged_tail,
        &dead,
        false,
    ));
    drop(merged_tail);

    // Today's full compaction of the same 11 segments: adopt the largest
    // input's postings, absorb the others, LIRE rebalance.
    let inputs = kosha_segments
        .iter()
        .map(|seg| compaction::Input::Postings(postings_of(&data, seg)))
        .collect();
    let t = Instant::now();
    let merged = compaction::lire_merge(inputs, &deleted, &cfg);
    let kosha_compact_ms = t.elapsed().as_secs_f64() * 1e3;
    let mut kosha_compacted = Segmented::new(data.dim);
    kosha_compacted.add(merged.snapshot());
    drop(merged);
    writeln!(
        extra,
        "kosha full compaction (adopt + absorb + LIRE): {kosha_compact_ms:.0} ms, {} postings",
        kosha_compacted.len()
    )
    .unwrap();
    points.extend(segmented_curve(
        &data,
        &gt,
        "kosha/compacted",
        &kosha_compacted,
        &dead,
    ));
    drop(kosha_compacted);

    // A full compaction of the aligned segments: merge by leaf, then LIRE.
    let t = Instant::now();
    let mut tree = aligned.tree.clone();
    let (out, delta) = compact_aligned(
        &mut tree,
        groups_of(&aligned.segments),
        cfg.clone(),
        true,
        1,
    )
    .unwrap();
    writeln!(
        extra,
        "aligned full compaction: {:.0} ms, splits={} merges={}, leaves {} -> {}",
        t.elapsed().as_secs_f64() * 1e3,
        delta.splits,
        delta.merges,
        aligned.tree.leaf_count(),
        tree.leaf_count()
    )
    .unwrap();
    let mut compacted = Aligned {
        tree,
        segments: Vec::new(),
    };
    compacted.push_segment(out);
    points.extend(aligned_curve(
        &data,
        &gt,
        "aligned/compacted",
        &compacted,
        &dead,
        false,
    ));

    let t = Instant::now();
    let rebuild = Segmented::build(&data, std::slice::from_ref(&live), &cfg);
    writeln!(
        extra,
        "rebuild: {:.1}s, peak_rss {:.0} MB",
        t.elapsed().as_secs_f64(),
        peak_rss_mb()
    )
    .unwrap();
    points.extend(segmented_curve(&data, &gt, "rebuild", &rebuild, &dead));
    write_points(&data, name, &points, &extra, Key::Latency);
}

#[test]
#[ignore]
fn churn_stationary() {
    churn(false);
}

#[test]
#[ignore]
fn churn_drift() {
    churn(true);
}

// ---------------------------------------------------------------- E3

/// Routing at scale: `KOSHA_BENCH_LEAVES` (default 120k, about 10M vectors
/// at 80 per leaf) base rows stand in for leaf centroids. Measures how many
/// of the exact nearest leaves the beam finds, against flat scoring and the
/// orthant directory (`namespace_centroids`).
#[test]
#[ignore]
fn routing() {
    let data = load_with(false);
    println!("{} {}", data.name, environment());
    let leaves_n = env_usize("KOSHA_BENCH_LEAVES")
        .unwrap_or(120_000)
        .min(data.n());
    let budget = env_usize("KOSHA_BENCH_ROUTE_BUDGET").unwrap_or(leaves_n * 5 / 100);
    let leaves: Vec<(u32, Vec<f32>)> = data.rows(0..leaves_n as u32);
    let nq = data.nq().min(200);
    let truth: Vec<(Vec<u32>, Vec<u32>, f64)> = (0..nq)
        .map(|q| {
            let t = Instant::now();
            let mut s: Vec<(f32, u32)> = leaves
                .iter()
                .map(|(id, c)| (-dot(data.query(q), c), *id))
                .collect();
            let ms = t.elapsed().as_secs_f64() * 1e3;
            s.sort_by(|a, b| a.0.total_cmp(&b.0));
            (
                s.iter().take(K).map(|x| x.1).collect(),
                s.iter().take(budget).map(|x| x.1).collect(),
                ms,
            )
        })
        .collect();
    let flat_ms = percentile(truth.iter().map(|t| t.2).collect(), 0.5);
    let mut csv = Csv::new(
        &data,
        "routing",
        "method,fanout,beam_factor,min_beam,leaves,budget,top10_found,budget_overlap,centroids,p50_ms,p99_ms,build_s",
    );
    csv.row(format!(
        "flat,0,0,0,{leaves_n},{budget},1.0000,1.0000,{leaves_n},{flat_ms:.3},{flat_ms:.3},0"
    ));

    // The orthant directory scores every centroid it cannot bound out.
    let mut dir = kosha_vector_spfresh::namespace_centroids::Directory::default();
    dir.insert_segment(
        "s",
        vec![kosha_vector_spfresh::namespace_centroids::Column {
            field: "v".into(),
            dim: data.dim,
            centroids: leaves
                .iter()
                .map(
                    |(_, c)| kosha_vector_spfresh::namespace_centroids::Centroid {
                        vector: c.clone(),
                        radius: 0.0,
                        unit_norm: true,
                    },
                )
                .collect(),
        }],
    );
    let (mut found, mut overlap, mut scored, mut lat) = (0.0, 0.0, 0.0, Vec::new());
    for (q, (top, within, _)) in truth.iter().enumerate() {
        let t = Instant::now();
        let (hits, n) = dir.lookup("v", data.query(q), 0.0, budget, |_| true);
        lat.push(t.elapsed().as_secs_f64() * 1e3);
        let got: HashSet<u32> = hits.iter().map(|h| h.posting).collect();
        found += recall(&got.iter().copied().collect::<Vec<_>>(), top);
        overlap += within.iter().filter(|id| got.contains(id)).count() as f64 / within.len() as f64;
        scored += n as f64;
    }
    let nqf = nq as f64;
    csv.row(format!(
        "orthant,0,0,0,{leaves_n},{budget},{:.4},{:.4},{:.0},{:.3},{:.3},0",
        found / nqf,
        overlap / nqf,
        scored / nqf,
        percentile(lat.clone(), 0.5),
        percentile(lat, 0.99)
    ));
    drop(dir);

    for fanout in [32usize, 64, 100] {
        let t = Instant::now();
        let mut tree = VectorTree::from_leaves(
            data.dim,
            TreeConfig {
                fanout,
                ..tree_config()
            },
            leaves.clone(),
            1,
        )
        .unwrap();
        let build_s = t.elapsed().as_secs_f64();
        for beam_factor in [1.0f32, 1.5, 2.0, 3.0] {
            for min_beam in [4usize, 8, 16, 32, 64] {
                tree.set_config(TreeConfig {
                    fanout,
                    beam_factor,
                    min_beam,
                });
                let (mut found, mut overlap, mut scored, mut lat) = (0.0, 0.0, 0.0, Vec::new());
                for (q, (top, within, _)) in truth.iter().enumerate() {
                    let t = Instant::now();
                    let r = tree.route(data.query(q), budget);
                    lat.push(t.elapsed().as_secs_f64() * 1e3);
                    let got: HashSet<u32> = r.leaves.iter().map(|l| l.0).collect();
                    found += top.iter().filter(|id| got.contains(id)).count() as f64 / K as f64;
                    overlap += within.iter().filter(|id| got.contains(id)).count() as f64
                        / within.len() as f64;
                    scored += r.scored as f64;
                }
                csv.row(format!(
                    "tree,{fanout},{beam_factor},{min_beam},{leaves_n},{budget},{:.4},{:.4},{:.0},{:.3},{:.3},{build_s:.1}",
                    found / nqf,
                    overlap / nqf,
                    scored / nqf,
                    percentile(lat.clone(), 0.5),
                    percentile(lat, 0.99)
                ));
            }
        }
    }
}

// ---------------------------------------------------------------- E4

/// Leaf scans with RaBitQ 1-bit codes and error-bound rescoring against
/// exact f32 scans, on one namespace tree over every row.
#[test]
#[ignore]
fn rabitq() {
    let data = load();
    println!("{} {}", data.name, environment());
    let all: Vec<u32> = (0..data.n() as u32).collect();
    let ns = namespace(&data, &all, &leaf_config(data.dim));
    let tree = ns.tree();
    let rotation = RaBitQRotation::new(data.dim);
    let t = Instant::now();
    let mut codes: HashMap<u32, Vec<(u32, RaBitQCode, Vec<u8>)>> = HashMap::new();
    for (leaf, ids) in ns.leaf_members() {
        let c = tree.leaf_centroid(leaf).unwrap();
        let mut list = Vec::with_capacity(ids.len());
        for id in ids {
            let mut bits = Vec::new();
            let code = encode_rabitq(&rotation, data.row(id), c, &mut bits);
            list.push((id, code, bits));
        }
        codes.insert(leaf, list);
    }
    let encode_s = t.elapsed().as_secs_f64();
    let members = ns.leaf_members();
    let entry_f32 = data.dim * 4 + 4;
    let entry_code = rotation.code_bytes() + 12;
    let mut points = Vec::new();
    for b in budgets(tree.leaf_count()) {
        points.push(measure(&data, &data.gt, "f32", b, |q| {
            let r = tree.route(q, b);
            let mut top = TopK::new(K);
            let mut n = 0;
            for &(leaf, _) in &r.leaves {
                for &id in &members[&leaf] {
                    n += 1;
                    top.push(id, dot(q, data.row(id)));
                }
            }
            cost(top.ids(), b, b, n, r.scored, n * entry_f32)
        }));
        points.push(measure(&data, &data.gt, "rabitq", b, |q| {
            let r = tree.route(q, b);
            let rq = RaBitQQuery::new(&rotation, q);
            let mut cands: Vec<(f32, f32, u32)> = Vec::new();
            for &(leaf, dist) in &r.leaves {
                let cdot = 1.0 - dist;
                for (id, code, bits) in &codes[&leaf] {
                    let (est, err) = rq.estimate(code, bits, cdot);
                    cands.push((est, err, *id));
                }
            }
            // Rescore every candidate whose upper bound reaches the k-th
            // best lower bound: the bound-safe shortlist.
            let mut lows: Vec<f32> = cands.iter().map(|c| c.0 - c.1).collect();
            let kth = if lows.len() >= K {
                let i = lows.len() - K;
                *lows.select_nth_unstable_by(i, f32::total_cmp).1
            } else {
                f32::NEG_INFINITY
            };
            let mut top = TopK::new(K);
            let mut rescored = 0;
            for &(est, err, id) in &cands {
                if est + err >= kth {
                    rescored += 1;
                    top.push(id, dot(q, data.row(id)));
                }
            }
            cost(
                top.ids(),
                b,
                b,
                cands.len(),
                r.scored,
                cands.len() * entry_code + rescored * data.dim * 4,
            )
        }));
    }
    write_points(
        &data,
        "rabitq",
        &points,
        &format!("rabitq encode {encode_s:.1}s, code bytes/vector {entry_code}"),
        Key::Latency,
    );
}

// ---------------------------------------------------------------- E5

/// Filtered kNN at 1%, 10%, 50% selectivity, attributes either random or
/// correlated with the embedding. `widen` is #252 (budget / selectivity,
/// rows filtered while scanning); `cluster` plans over a
/// `(value, leaf) -> rows` index: the nearest leaves with at least one
/// match, scanning only matching rows.
#[test]
#[ignore]
fn filtering() {
    let data = load();
    println!("{} {}", data.name, environment());
    let all: Vec<u32> = (0..data.n() as u32).collect();
    let ns = namespace(&data, &all, &leaf_config(data.dim));
    let tree = ns.tree();
    let members = ns.leaf_members();
    let mut rng = DeterministicRng::new(11);
    let dir = unit(
        (0..data.dim)
            .map(|_| rng.next_f32_range(-1.0, 1.0))
            .collect(),
    );
    let mut proj: Vec<(f32, u32)> = all
        .iter()
        .map(|&id| (dot(data.row(id), &dir), id))
        .collect();
    proj.sort_by(|a, b| a.0.total_cmp(&b.0));
    let entry = data.dim * 4 + 4;
    let mut points = Vec::new();
    let mut extra = String::new();
    let leaves = tree.leaf_count();
    for (mode, sel) in [
        ("random", 0.01),
        ("random", 0.10),
        ("random", 0.50),
        ("correlated", 0.01),
        ("correlated", 0.10),
        ("correlated", 0.50),
    ] {
        let mut pass = vec![false; data.n()];
        let want = (data.n() as f64 * sel) as usize;
        if mode == "random" {
            for &id in &all {
                pass[id as usize] = rng.next_f64() < sel;
            }
        } else {
            for &(_, id) in proj.iter().rev().take(want) {
                pass[id as usize] = true;
            }
        }
        let gt = exact_topk(&data, &all, Some(&pass));
        // (value, leaf) -> matching rows: the cluster-level attribute index.
        let index: HashMap<u32, Vec<u32>> = members
            .iter()
            .map(|(leaf, ids)| {
                (
                    *leaf,
                    ids.iter()
                        .copied()
                        .filter(|&id| pass[id as usize])
                        .collect::<Vec<_>>(),
                )
            })
            .filter(|(_, v)| !v.is_empty())
            .collect();
        let mut sweep = budgets(leaves);
        sweep.extend([leaves / 4, leaves / 2, leaves]);
        sweep.sort_unstable();
        sweep.dedup();
        // Postings are read whole: bytes count every member of every
        // posting fetched; vectors count the rows that pass and are scored.
        let posting_bytes = |leaf: &u32| members[leaf].len() * entry;
        for take in sweep {
            points.push(measure(
                &data,
                &gt,
                &format!("widen/{mode}/{sel}"),
                take,
                |q| {
                    let r = tree.route(q, take);
                    let mut top = TopK::new(K);
                    let (mut n, mut bytes) = (0, 0);
                    for (leaf, _) in &r.leaves {
                        bytes += posting_bytes(leaf);
                        for &id in &members[leaf] {
                            if pass[id as usize] {
                                n += 1;
                                top.push(id, dot(q, data.row(id)));
                            }
                        }
                    }
                    cost(top.ids(), take, take, n, r.scored, bytes)
                },
            ));
            points.push(measure(
                &data,
                &gt,
                &format!("cluster/{mode}/{sel}"),
                take,
                |q| {
                    // The nearest `take` leaves with a match: route wider until
                    // that many are found.
                    let want = take.min(index.len());
                    let mut wanted = take;
                    loop {
                        let r = tree.route(q, wanted);
                        let hits: Vec<u32> = r
                            .leaves
                            .iter()
                            .map(|l| l.0)
                            .filter(|l| index.contains_key(l))
                            .take(want)
                            .collect();
                        if hits.len() >= want || wanted >= leaves {
                            let mut top = TopK::new(K);
                            let (mut n, mut bytes) = (0, 0);
                            for leaf in &hits {
                                bytes += posting_bytes(leaf);
                                for &id in &index[leaf] {
                                    n += 1;
                                    top.push(id, dot(q, data.row(id)));
                                }
                            }
                            return cost(top.ids(), hits.len(), hits.len(), n, r.scored, bytes);
                        }
                        wanted = (wanted * 2).min(leaves);
                    }
                },
            ));
        }
        let policy = ((leaves as f64 * 0.05 / sel).ceil() as usize).min(leaves);
        let p = measure(&data, &gt, "policy", policy, |q| {
            let r = tree.route(q, policy);
            let mut top = TopK::new(K);
            for (leaf, _) in &r.leaves {
                for &id in &members[leaf] {
                    if pass[id as usize] {
                        top.push(id, dot(q, data.row(id)));
                    }
                }
            }
            cost(top.ids(), 0, 0, 0, 0, 0)
        });
        writeln!(extra, "{mode}/{sel}: #252 policy (5% / selectivity = {policy} leaves) recall {:.4}; leaves with a match {}/{leaves}", p.recall, index.len()).unwrap();
    }
    write_points(&data, "filtering", &points, &extra, Key::Bytes);
}

// ---------------------------------------------------------------- E7

/// Cold-query round trips implied by the tree shape: each upper level the
/// query node does not hold is one dependent read; the chosen postings of
/// every segment then go out as one batch of ranged reads.
#[test]
#[ignore]
fn cold_path_model() {
    let data = load_with(false);
    let all: Vec<u32> = (0..data.n() as u32).collect();
    let ns = namespace(&data, &all, &leaf_config(data.dim));
    let tree = ns.tree();
    let parts = tree.parts();
    let mut csv = Csv::new(&data, "cold_path", "level,nodes,bytes_f32");
    for (l, level) in parts.levels.iter().enumerate().rev() {
        csv.row(format!(
            "upper{l},{},{}",
            level.children.len(),
            level.centroids.len() * 4
        ));
    }
    csv.row(format!(
        "leaves,{},{}",
        tree.leaf_count(),
        parts.leaf_centroids.len() * 4
    ));
    let budget = tree.leaf_count() * 5 / 100;
    let mut nodes_touched = vec![HashSet::new(); parts.levels.len()];
    for q in 0..data.nq().min(200) {
        let r = tree.route(data.query(q), budget);
        let mut frontier: HashSet<u32> = r.leaves.iter().map(|l| l.0).collect();
        for (l, touched) in nodes_touched.iter_mut().enumerate() {
            let level = &parts.levels[l];
            let up: HashSet<u32> = (0..level.children.len() as u32)
                .filter(|&n| {
                    level.children[n as usize]
                        .iter()
                        .any(|c| frontier.contains(c))
                })
                .collect();
            touched.extend(up.iter().copied());
            frontier = up;
        }
    }
    for (l, touched) in nodes_touched.iter().enumerate() {
        csv.row(format!("touched_upper{l}_over_200q,{},", touched.len()));
    }
    println!(
        "cold kNN round trips: {} upper level(s) + leaf centroids + 1 batched posting read = {}",
        parts.levels.len(),
        parts.levels.len() + 2
    );
}

// ---------------------------------------------------------------- flush assignment

/// Leaf assignment beam: the tree of the 150k churn build, the first
/// flush's 5k inserts, each assigned with a beam of 1..32 upper nodes per
/// level against the exact nearest leaf.
#[test]
#[ignore]
fn assign_beam() {
    let data = load();
    println!("{} {}", data.name, environment());
    let w = churn_workload(&data, false);
    let ns = namespace(&data, &w.initial, &leaf_config(data.dim));
    let tree = ns.tree();
    let rows = data.rows(w.flushes[0].0.iter().copied());
    let t = Instant::now();
    let exact: Vec<Option<u32>> = rows
        .iter()
        .map(|(_, v)| {
            tree.route_flat(&unit(v.clone()), 1)
                .leaves
                .first()
                .map(|l| l.0)
        })
        .collect();
    let flat_ms = t.elapsed().as_secs_f64() * 1e3;
    let mut csv = Csv::new(&data, "assign_beam", "beam,ms_per_5k,exact_share,leaves");
    csv.row(format!("flat,{flat_ms:.1},1.0000,{}", tree.leaf_count()));
    for beam in [1usize, 2, 4, 8, 16, 32] {
        let t = Instant::now();
        let got: Vec<Option<u32>> = rows
            .iter()
            .map(|(_, v)| tree.assign_with(v, beam))
            .collect();
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let hits = got.iter().zip(&exact).filter(|(a, b)| a == b).count();
        csv.row(format!(
            "{beam},{ms:.1},{:.4},{}",
            hits as f64 / rows.len() as f64,
            tree.leaf_count()
        ));
    }
}
