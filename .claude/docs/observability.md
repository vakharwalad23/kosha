# Observability: what the tree path logs and how to debug it

Local doc. Everything below is emitted only when the new flags are on; with them off every
existing line is byte-identical.

## `search timing:` fields (kosha-server, one line per search)

Appended after the existing fields only when the kNN was planned through the tree
(`kosha-server/src/main.rs`, next to `segments_pruned_by_range`):

| field | meaning | from |
|---|---|---|
| `knn_tree_version` | tree version the plan routed through | `SearchPhaseStats::knn_tree_version` |
| `knn_tree_leaves` | leaves chosen (the budget in leaves: max(num_candidates, 5% of leaves)) | `knn_tree_leaves` |
| `knn_tree_fragments` | postings those leaves map to over all probed segments, i.e. (segment, leaf) pairs read | `knn_tree_fragments` |

Existing fields to read with them:

- `knn_centroids`: on the tree path, the centroids the beam scored (upper nodes + candidate
  leaves), not every segment's centroids. This is the number that should drop.
- `knn_plan_exact_centroids`: same value on the tree path (all scored exactly).
- `knn_postings`: postings actually scanned; equals `knn_tree_fragments` unless a segment
  refilled past its ranking (restricted probes) or bound-stop skipped some.
- `knn_segments`: segments that probed at least one posting.
- `knn_read_ms` / `knn_decode_ms` / `knn_dot_ms`: unchanged meaning; fragments are small, so
  read time per posting matters more than before.

If `knn_tree_version` is missing while `KOSHA_KNN_TREE_ROUTING=1`, the query fell back to the
default planner: a probed segment is unaligned (no `tree_version` in its footer), its leaves
sidecar is missing/corrupt, the tree cannot resolve one of its leaves, the query is filtered,
quantized (RaBitQ codes-scan depth), has non-finite values, or there is no tree yet.

## Writer log lines

- `INFO: vector tree: ns=<ns> segment=<id> field=<f> version=<v> leaves=<n> levels=<l>
  splits=<s> merges=<m>`: one per tree-aligned column of a compaction output (also on the
  bootstrap, version 1).
- `WARN: vector tree: ns=<ns> compaction output <id> dropped: the namespace tree changed
  while it was written`: publish guard fired; the compaction is retried by the scheduler.
- `WARN: vector tree: <dir> vector.leaves is for tree version <a>, footer says <b>; searching
  the column unaligned` / `... unreadable (<err>) ...`: sidecar problem, column read as an
  ordinary clustered index.
- `WARN: vector tree: ns=<ns> field=<f> version=<v> unreadable in <dir> (<err>)`: the
  current tree object could not be decoded; flushes write unaligned segments and queries use
  the default planner until the next compaction writes a new tree.
- Existing `INFO: compaction <ns>/<seg> vector field '<f>': ...` lines carry
  `postings_split` / `postings_merged` for aligned compactions too (`lire=true`).

## Metrics

No new Prometheus series yet. The counters worth adding if the path is kept (same style as
`docs/metrics.md`):

- `kosha_knn_tree_routed_total` / `kosha_knn_tree_fallback_total{reason}`: routed vs fallback
  queries, reason in {unaligned, unresolved, filtered, quantized, no_tree}.
- `kosha_knn_tree_fragments` histogram: fragments per routed query.
- `kosha_vector_tree_version{namespace,field}` gauge, `kosha_vector_tree_leaves` gauge,
  `kosha_vector_tree_splits_total`, `kosha_vector_tree_merges_total`.

## Debugging a recall regression

1. Same query with `KOSHA_KNN_TREE_ROUTING=0` (or `Searcher::with_knn_tree_routing(false)`):
   if recall recovers, the tree route is at fault; if not, look at the segments.
2. Compare `knn_tree_leaves` with the old `knn_postings`: the leaf budget is 5% of tree leaves,
   which is not the same posting count as 5% of all segments' centroids.
3. Beam too narrow: raise `min_beam` / `beam_factor` (stored in the tree; `set_config` in
   tests). The routing bench (`hierarchy_bench routing`) shows top-10-leaf coverage vs beam.
4. Drift: after many flushes without a major compaction, flush vectors sit in stale leaves.
   Check the version gap between the tree and the oldest aligned segment's `tree_version`;
   a full compaction re-keys everything.
5. Reassign drift (see connections.md rule 7): compare against a full compaction of the same
   data; the churn bench reports both.

## Debugging a latency regression

- `knn_tree_fragments` high with small `knn_postings` per segment: many tiny postings across
  many flush segments. Fragment count grows with segments x leaves; the fix is compaction, or
  exhaustively scanning small flush segments instead of routing them (not implemented).
- `knn_read_ms` high: fragment reads are not coalesced; postings of adjacent leaves are not
  adjacent on disk.
- Tree decode on first use per version: the first query after a compaction pays the decode
  of `vector.tree` (~19 MB at 200k x 1536-d). Shows up as one slow `knn_plan_ms`.

## Bench outputs

`tests/hierarchy_bench.rs` writes `<dataset>-<experiment>.csv` and `.summary.txt` (container
cpuset, memory limit, arch, build times, cheapest config per recall target) under
`KOSHA_BENCH_OUT` (`~/kosha-bench/results/<size>/` on the host).
