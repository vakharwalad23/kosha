# turbopuffer vs kosha: vector architecture, gap analysis, target design, experiment log

Local research doc. Sources: turbopuffer docs (architecture, concepts, performance,
sharding, limits, guarantees, tradeoffs, query, vector, pinning, warm-cache, recall),
tpuf blog (ann-v3, native-filtering, RIP vector database, fast search on object
storage, continuous recall, distributed queue, FTS v2 posts, CMU seminar transcript),
terencezl ANN v3 case study, and the SPFresh, SPANN, RaBitQ, Extended RaBitQ papers.
All fetched 2026-12-05. Raw notes: `.claude/research/sources.md`;
the facts that matter are copied below. No URL had moved; tpuf docs
were read via `https://turbopuffer.com/docs-md/<page>.md`, blog posts as HTML (their
`.md` forms 404). The terencezl URL redirects to the same path with a trailing `/`.

Code pointers are `path:line` at commit a4ddac80 (main) unless noted.

## 1. The two architectures in one paragraph each

**turbopuffer.** Writes are group-committed (<= 1 WAL entry/s/namespace) to a WAL on
object storage and acked after the commit. An async indexer (separate, autoscaled
nodes; jobs through a single-file queue on object storage) folds the WAL into one
SPFresh index per namespace (or per shard, hash(id) % n, max 256 shards). The index
is a hierarchical centroid tree (~100 vectors per leaf cluster, ~100-way branching;
3 quantized centroid levels + 1 data level at 100B scale) maintained in place by
SPFresh split/merge/reassign; no periodic rebuild. Every level is RaBitQ 1-bit; upper
levels stay in DRAM/L3, quantized leaves in DRAM, full vectors (f32 or f16 as written)
on NVMe for error-bound rerank of <1% of candidates via scatter-gather. Queries search
the index plus the unindexed WAL tail exhaustively (strong mode: freshness check is a
conditional GET on the manifest, ~8-18 ms; eventual mode caps the tail at 128 MiB).
Cold query: 3-4 object-storage round trips (metadata; filter index + centroid index +
WAL tail; clusters). Filters: documents are addressed `{cluster_id}:{local_id}`;
attribute index is an LSM keyed `(value, cluster_id) -> bitmap(local_id)` plus a
cluster-level downsample `value -> {cluster_id}`; plan = rank centroids, keep clusters
with >= 1 match, score only matching rows. tpuf itself calls the cluster-address
coupling a write-amplification problem (rebalancing moves documents and re-indexes
their attributes/FTS) and is moving to ANN-as-secondary-index (storage v3, not in
production as of 2026-10).

**kosha.** S3 is the source of truth, local NVMe a cache, nodes disposable. Writes go
to a WAL (local or S3, `DESIGN.md` section 7) and an in-memory buffer that strong
searches already read; a flush (512 MB / 60 s) writes an immutable segment and
publishes a manifest by CAS (`crates/kosha-core/src/lib.rs:4542`). Every segment's
vector column is its own flat SPANN/SPFresh index (`vector.idx` + `vector.offsets`,
format versions 1-8 at `crates/kosha-segment/src/lib.rs:2620-2690`), built at flush by
balanced bisection + refinement and rebuilt at compaction by LIRE adopt/absorb/
rebalance (`crates/kosha-segment/src/lib.rs:2345`, `seed_cluster_index`). A kNN ranks
the centroids of every segment together under one global budget (floor
`KOSHA_KNN_BUDGET_FRACTION` = 5% of all centroids, `effective_knn_budget`,
`crates/kosha-query/src/lib.rs:3287`) and hands each segment its share
(`KnnSegmentRanking`, `crates/kosha-segment/src/lib.rs:9488`).

## 2. Gap table: every tpuf mechanism mapped to kosha

| # | turbopuffer mechanism | kosha equivalent | file:line | gap |
|---|---|---|---|---|
| 1 | WAL on object storage, group commit 1/s/ns, ack after commit | `KOSHA_WAL_MODE=s3`: one object per group commit with `If-None-Match: *` | `DESIGN.md` 7 (step 2), `crates/kosha-write/src/object_wal.rs` | none in mechanism |
| 2 | Async indexer on separate nodes, job queue in one object | flush on the ingest node (512 MB/60 s); compaction worker; standalone/indexer roles (#254) | `DESIGN.md` 7, `crates/kosha-write/src/compaction.rs:189` | equivalent split; tpuf indexes by "WAL far enough ahead", kosha by buffer size/time |
| 3 | Unindexed WAL tail searched exhaustively (strong), <= 128 MiB (eventual), 429 above 2 GB backlog | strong search reads the unflushed buffer | `crates/kosha-server/src/opensearch_docs.rs:111` | equivalent; kosha flush segments are small and indexed (each its own cluster index), tpuf keeps tail flat |
| 4 | **One SPFresh index per namespace/shard, updated in place** | **one flat index per immutable segment**; global budget over all segments' centroids | `crates/kosha-query/src/lib.rs:3287`, `:5829` (`knn_plan`) | **core gap**: neighbours spread over overlapping postings of many segments (measured below) |
| 5 | Hierarchical centroid tree, ~100 branching, beam routing, upper levels DRAM/L3 | flat scoring of every centroid of every unpruned segment; optional i8 two-stage plan; spherical-cap segment pruning; orthant directory (`KOSHA_KNN_NAMESPACE_CENTROIDS`, off) | `crates/kosha-query/src/lib.rs:4024` (`knn_rank_postings_with`), `crates/kosha-segment/src/lib.rs:9025` (`CentroidCap`), `crates/kosha-vector-spfresh/src/namespace_centroids.rs:257` | missing: no tree; orthant bound is weak at 1536-d (scores nearly all, measured E3) |
| 6 | Leaf clusters ~100 vectors | postings 16..128 (target 64) | `crates/kosha-vector-spfresh/src/lib.rs:117` | equivalent size |
| 7 | SPFresh split/merge/reassign in place | LIRE only inside compaction (adopt largest input, absorb others, rebalance) | `crates/kosha-segment/src/lib.rs:2345`, `crates/kosha-vector-spfresh/src/ops/` | equivalent ops, different scope (per output segment, not namespace) |
| 8 | No periodic rebuild | flush clusters from scratch; compaction falls back to rebuild when no input qualifies | `crates/kosha-segment/src/lib.rs:1732`, `:2298` | flush re-clusters every time |
| 9 | RaBitQ 1-bit on every level | RaBitQ 1-bit posting codes (format v5/v8), off by default (`KOSHA_VECTOR_QUANTIZATION=f32`); centroids f32 (optional i8 plan) | `crates/kosha-vector-spfresh/src/rabitq.rs`, `crates/kosha-segment/src/lib.rs:2674` | codes exist but default off; centroids not quantized |
| 10 | Error-bound rerank from full vectors on NVMe (<1% reranked) | error-bound rescore from `doc_vectors.bin` (`knn_global_rescore`, bound-stop) | `crates/kosha-query/src/lib.rs:5630`, `crates/kosha-segment/src/lib.rs:4419` | equivalent mechanism |
| 11 | f16 full vectors | f32 or i8 (`VectorStoreMode`) | `crates/kosha-segment/src/lib.rs:5364` | no f16 store |
| 12 | Cold query 3-4 round trips (metadata; centroids + filters + WAL; clusters) | manifest -> per-segment footer/offsets -> posting ranges; one segment open per searched segment | `DESIGN.md` 8, 9 | round trips grow with segment count unless offsets are cached; no namespace-level centroid object |
| 13 | Scatter-gather over NVMe for rerank | parallel posting reads, prefetch chunks (`VECTOR_PREFETCH_CHUNK`) | `crates/kosha-segment/src/lib.rs:2547` | equivalent |
| 14 | Sharding up to 256, hash(id), one index per shard, broadcast + merge | fixed shard count at create (#207), shard namespaces | `crates/kosha-core/src/lib.rs` (`Manifest::shards`), `crates/kosha-core/src/sharding.rs` | equivalent |
| 15 | `{cluster_id}:{local_id}` addresses | `doc_seq` per segment | `crates/kosha-segment/src/lib.rs` (`VectorPostingMembers`) | different by design; kosha does not move docs on rebalance (no address write amplification) |
| 16 | `(value, cluster_id) -> bitmap` + cluster-level downsample | per-segment filter columns + bitmaps (#244); filtered kNN widens budget by 1/selectivity or scores passing docs exactly when few pass (#252) | `crates/kosha-query/src/lib.rs:3686` (`filtered_knn_budget`), `crates/kosha-segment/src/filter_columns.rs` | missing cluster-level filter index |
| 17 | Recall-aware filter planner using match statistics | selectivity estimate from per-segment passing counts | `crates/kosha-query/src/lib.rs:3700` (`knn_passing_count`) | partial |
| 18 | Continuous recall measurement (sampled exact queries) | recall sampling spreads over every segment (#805) | git `07d2b4e4` | equivalent |
| 19 | Consistency: strong (conditional GET on manifest) / eventual (<= 60 s view) | manifest cache with TTL + push invalidation; strong reads buffer | `DESIGN.md` 8 step 2, 11 | equivalent |
| 20 | FTS postings in ~256-doc blocks independent of clusters | block-max WAND blocks (`SCORING_BLOCK_LEN` 128) | `crates/kosha-segment/src/lib.rs:7507` | equivalent; not touched here |
| 21 | Multi-bit (Extended) RaBitQ | none | - | not used by tpuf either (no source mentions it) |

## 3. The core gap, measured

See the experiment log (section 7, E1). Each segment partitions the same space on its
own, so with S segments a query's true neighbours sit in S overlapping postings and
the 5% budget is spread over S times as many centroids, each a worse fit.

## 4. Target design: leaf-aligned segments over one namespace vector tree

Keep immutable segments, S3 as truth and manifest CAS. Change only what a segment's
vector postings are keyed by.

1. **Namespace vector tree object** (`kosha-vector-spfresh/src/hierarchy.rs`,
   `VectorTree`): leaf centroids with stable monotonic `u32` leaf ids, balanced-
   clustered upper levels (fanout F), beam routing, and a forward table
   `retired leaf -> successors` with the version that retired it. Persisted as one
   versioned object per vector field (`kosha-segment` codec, magic `KVT1`), referenced
   from the manifest (`vector_trees: field -> {key, version}`) and swapped by manifest
   CAS together with the segments that need it.
2. **Flush assigns, never clusters**: each new vector goes to the leaf the tree routes
   it to (`VectorTree::assign_postings`); postings keyed by leaf id, centred on the
   leaf centroid. The segment records its tree version and a per-posting leaf id
   (`vector.leaves` sidecar). The postings are still a valid ordinary
   `vector.idx`/`vector.offsets` pair, so any reader that ignores the sidecar reads the
   segment exactly as today.
3. **Query routes once**: route the tree to the T best leaves (T = 5% of tree leaves or
   `num_candidates`), then for each segment map those leaf ids to its postings through
   `VectorTree::remap` (follows the forward table for older segments) and hand them to
   the existing `KnnProbeBudget::Planned` scan. No per-segment centroid ranking.
4. **Compaction merges by leaf**: postings of all inputs are regrouped under current
   leaves (`compact_aligned`); an older leaf's members go to the nearest of its
   successors. A compaction holding most of the namespace runs LIRE (Split oversized,
   Merge undersized, Reassign) on the merged leaves; each Split/Merge retires leaf ids,
   adds forward entries, bumps the tree version, and only the upper nodes above changed
   leaves are recomputed (a node splits past 2F children; a level is added when the
   top passes 2F).
5. **Bootstrap**: no tree -> today's path. The first compaction (or an admin step)
   builds the tree from its output's leaf postings.

Why not tpuf's design wholesale: tpuf moves documents when clusters split and is
moving away from it; leaf-aligned immutable segments keep `doc_seq` addressing and
never rewrite a segment on rebalance (old segments are read through the forward
table until compaction rewrites them).

## 5. Flows

Write: WAL -> buffer -> flush: `tree = load(manifest.vector_trees[field])`;
`postings = tree.assign_postings(vectors)`; write segment with `vector.leaves`
(tree_version, leaf id per posting); CAS manifest adding the segment (tree ref
unchanged).

Compaction: inputs -> `groups = (leaf, members)` from each input's sidecar ->
`compact_aligned(tree, groups, rebalance = output_share >= 0.5)` -> write output
segment with sidecar at the new version -> write new tree object -> CAS manifest
{segments - inputs + output, vector_trees[field] = new}; on CAS failure retry from
the new manifest.

Read: manifest -> tree (cached by key/version) -> `route(q, T)` -> per segment
`remap(sidecar.leaves).postings_for(routed)` -> `Planned` scan -> merge top-k ->
rescore (RaBitQ) -> results. Segment without sidecar, or whose leaves the tree cannot
resolve -> legacy per-segment ranking for that segment only.

## 6. Constraints honoured

- `kosha-vector-spfresh` stays I/O-free with no workspace deps; codecs live in
  `kosha-segment`.
- All on-disk changes are additive files with their own magic + version; old readers
  ignore them; flags default off.

## 7. Experiment log

(filled in as runs complete; environment recorded per run)

### Environment for every run below

OrbStack VM on Apple Silicon (arm64, NEON), Docker 29.8.2: 11 vCPU, 8.79 GiB RAM, 9 GiB swap.
Benches in `bench2` (cpuset 7-10 = 4 vCPU, memory.max 6 GiB), single-threaded per query
unless stated, in memory, no I/O. Data: `KShivendu/dbpedia-entities-openai-1M`
(ada-002, 1536-d, unit-normalized), 200k base + 1k held-out queries (first 6 shards), exact
inner-product ground truth. Default leaf/posting config (`ClusterIndexConfig::new`: target
64, max 128, min 16), tree fanout 64, beam_factor 2, min_beam 32. While these ran, a criterion
bench occupied cpuset 0-3 (shared memory bandwidth, not cores). Results that use
`popcount`/LUT kernels are NEON numbers and will not carry over to x86 AVX-512
(`VPOPCNTDQ`), which tpuf uses.

Lesson: two 200k runs at once, or a 200k run next to the 1M prep, swap-thrash and get
OOM-killed on this VM; runs were serialized afterwards.

### E1. Fragmentation (200k, `hierarchy_bench fragmentation`)

Same 200k vectors split into S segments by row order, each clustered on its own
(kosha today: raw-centroid global budget, #458) vs one namespace tree whose leaves every
segment shares (leaf-aligned; the leaf set is the 1-index build, so recall equals 1 index).

Recall@10 at the 5% budget (~125 postings / leaves):

| shape | recall | vectors scanned | fragments read | centroids scored | p50 ms | p99 ms |
|---|---:|---:|---:|---:|---:|---:|
| 1 index | 0.9737 | 10,098 | 125 | 2,491 | 6.52 | 10.66 |
| 4 segments | 0.9656 | 10,213 | 124 | 2,468 | 7.89 | 14.13 |
| 16 segments | 0.9467 | 10,427 | 122 | 2,426 | 8.11 | 15.44 |
| 64 segments | 0.8950 | 10,531 | 121 | 2,418 | 7.49 | 13.41 |
| aligned, 1 segment | 0.9738 | 10,103 | 125 | 1,329 | 6.15 | 8.13 |
| aligned, 16 segments | 0.9738 | 10,103 | 1,660 | 1,329 | 7.09 | 8.33 |
| aligned, 64 segments | 0.9738 | 10,103 | 4,462 | 1,329 | 7.61 | 8.51 |

Cheapest point per recall target (by p50):

| shape | @0.90 postings / p50 | @0.95 postings / vectors / p50 | @0.98 postings / p50 |
|---|---|---|---|
| 1 index | 25 / 1.73 ms | 75 / 6,064 / 4.25 ms | 175 / 11.78 ms |
| 4 segments | 38 / 2.80 ms | 99 / 8,150 / 6.36 ms | 247 / 15.14 ms |
| 16 segments | 73 / 4.91 ms | 170 / 14,494 / 10.27 ms | 364 / 20.81 ms |
| 64 segments | 170 / 10.06 ms | 242 / 20,989 / 14.79 ms | not reached (<= 15%) |
| aligned/16 | 25 (321 fragments) / 1.67 ms | 75 (986) / 6,066 / 4.37 ms | 175 (2,336) / 9.36 ms |
| aligned/64 | 25 (849) / 1.90 ms | 75 (2,634) / 6,066 / 4.65 ms | 175 (6,285) / 10.03 ms |

Reading: fragmentation costs 2.3 points at 16 segments and 7.9 at 64 at the default
budget, and 3.5x the vectors to reach 0.95 at 64 segments. Leaf alignment removes it entirely
(recall and vectors independent of S) and scores half the centroids (beam), at the price of
S-times more, smaller postings to fetch (average 2.3 vectors per fragment at 64 segments).
In memory that costs ~0.5 ms; on NVMe/S3 it is the number to watch (E5/cold path).
Verdict: **keep** the leaf-aligned layout (recall gate met at lower cost); fragment count is
the open cost.

### E3. Routing at ~120k leaves (`hierarchy_bench routing`)

120,000 base rows stand in for leaf centroids (about 10M vectors at ~80 per leaf); 200
queries; budget 6,000 leaves (5%). `top10_found` = share of the exact 10 nearest leaves inside
the routed set; `overlap` = share of the exact top-6,000 inside it. Tree build (upper levels
by balanced clustering of the leaf centroids) 41-51 s single-threaded.

| method | fanout | beam_factor | min_beam | top10 found | overlap | centroids scored | p50 ms | p99 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| flat scan | - | - | - | 1.0000 | 1.0000 | 120,000 | 20.69 | 20.69 |
| orthant directory (`namespace_centroids`) | - | - | - | 1.0000 | 1.0000 | 120,000 | 82.72 | 116.83 |
| tree | 32 | 2 | 32 | 0.9535 | 0.5871 | 12,808 | 11.61 | 23.46 |
| tree | 64 | 1 | 16 | 0.9610 | 0.4412 | 6,634 | 6.54 | 10.45 |
| tree | 64 | 1.5 | 32 | 0.9805 | 0.5445 | 10,220 | 9.67 | 13.99 |
| tree | 64 | 2 | 32 | 0.9845 | 0.6193 | 13,141 | 11.80 | 18.51 |
| tree | 64 | 3 | 32 | 0.9925 | 0.7246 | 18,996 | 19.07 | 28.41 |
| tree | 100 | 1 | 8 | 0.9475 | 0.4353 | 6,601 | 6.04 | 8.26 |
| tree | 100 | 2 | 16 | 0.9795 | 0.6141 | 13,073 | 10.12 | 13.16 |
| tree | 100 | 3 | 16 | 0.9890 | 0.7209 | 18,984 | 13.60 | 27.29 |
| tree, min_beam 4 | 32 / 64 / 100 | 1 | 4 | 0.866 / 0.852 / 0.915 | ~0.4 | ~6.0-6.3k | 6.5-7.5 | 30-64 |

Full grid (3 fanouts x 4 beam factors x 5 min_beams): `dbpedia-200000-routing.csv`.

Reading: the orthant bound is useless at 1536-d (its 8 sign axes carry ~0.5% of the norm),
so it scores everything and is 4x slower than a flat scan. The tree finds 98% of the
top-10 leaves while scoring 9-11% of the centroids, 1.8-2.1x faster than the flat scan here
(the flat scan of 737 MB of f32 centroids is memory-bound; on a 2-vCPU box it was ~170 ms).
min_beam 4 is too narrow, 16-32 is enough; fanout 64 vs 100 is a wash, 32 is worse (more
levels, more beam loss). Default kept: fanout 64, beam_factor 2, min_beam 32
(beam_factor 1.5 is the cheaper choice at -0.4 pt top-10 coverage).
Verdict: **keep** tree routing; drop the orthant directory as a routing option for
high-dimensional embeddings.

### E0. Baseline of the existing benches (unchanged code, `bench` cpuset 0-3, 7 GiB)

- `compaction_merge compaction_cost_report` (synthetic 128-d, 200-centre mixture): build 200k
  3.56 s refine on (p90 radius 0.195, recall@10@5% 1.000); LIRE vs rebuild at 200k:
  1% changed 50 ms vs 3,458 ms (69.7x), 5% changed 160 ms vs 3,625 ms (22.6x); four equal
  inputs 936 ms vs 3,630 ms. Same shape as the README table (8-vCPU x86).
- `churn_stability churn_cycle_recall_stability` (8k synthetic, 50 cycles): **fails on
  unmodified main**: 245/300 cycles outside its 0.5 pt / 10% bar; worst drifting-50% cycle
  LIRE 0.903 vs rebuild 0.870 (this gate is a research gate; failures pre-date this work).
- `benches/build_query_cost` (criterion, HNSW points excluded; the 50k x 1536 query group
  hangs in HNSW setup code even when filtered, so it was stopped after 30 points):
  spfresh build 10k x 1536 430 ms, 50k x 1536 4.0-4.6 s; 1% insert into 50k x 1536 121 ms;
  search k=10 10k x 1536 540 us vs flat 31.7 ms; refine overhead 100k x 128 +7%.
- Full `hierarchy_bench` on 200k dbpedia gives the real-data baseline (rows `segmented/*`,
  `kosha/1+10`, `rebuild` below).

### E2. Churn, stationary (200k: 150k live, 10 flushes of 5k inserts + 5k deletes)

Shapes after the 10 flushes: `kosha/1+10` = 1 big segment + 10 flush segments, each clustered
on its own (global budget); `lire-tree` = one in-memory namespace index maintained by LIRE
per flush (the in-place tpuf model); `aligned/1+10` = leaf-aligned segments: the tree from the
150k build, each flush assigned to existing leaves, no compaction; `aligned/compacted` =
those 11 segments after one full `compact_aligned` (merge by leaf + LIRE); `rebuild` = from
scratch over the live set.

| shape | recall @5% | postings | fragments | vectors | p50 ms |
|---|---:|---:|---:|---:|---:|
| kosha/1+10 | 0.9584 | 123 | 123 | 8,098 | 4.46 |
| lire-tree | 0.9718 | 102 | 102 | 7,497 | 5.10 |
| aligned/1+10 | 0.9710 | 93 | 806 | 7,455 | 5.03 |
| aligned/compacted | 0.9724 | 102 | 102 | 7,570 | 4.93 |
| rebuild | 0.9710 | 93 | 93 | 7,525 | 4.30 |

| shape | @0.90 vectors / p50 | @0.95 postings / vectors / p50 | @0.98 vectors / p50 |
|---|---|---|---|
| kosha/1+10 | 3,274 / 2.01 ms | 123 / 8,098 / 4.46 ms | 16,098 / 9.34 ms |
| lire-tree | 1,552 / 1.32 ms | 62 / 4,547 / 3.21 ms | 15,153 / 9.27 ms |
| aligned/1+10 | 1,528 / 1.38 ms | 56 (479 frag) / 4,473 / 3.38 ms | 15,133 / 9.60 ms |
| aligned/compacted | 1,571 / 1.25 ms | 61 / 4,520 / 2.98 ms | 15,210 / 8.74 ms |
| rebuild | 2,270 / 1.43 ms | 56 / 4,539 / 2.61 ms | 15,020 / 8.10 ms |

Costs per flush of 5k: segment build 531 ms; LIRE apply into the namespace index 6,444 ms
(linear centroid probe per insert over ~1.9k leaves at 1536-d); aligned assign 1,532 ms (the
beam at min_beam 32 expands ~all leaves at this size). Full aligned compaction of 150k live
vectors: 1.6 s, 185 splits / 12 merges, 1,852 -> 2,025 leaves. Rebuild: 37.5 s.
LIRE apply bumped the tree version every flush (13-27 splits, 0-4 merges per flush).

Reading: kosha's shape needs 1.8x the vectors for 0.95 (8,098 vs 4,473) and loses 1.3 pt at
the default budget; leaf alignment without any compaction matches a rebuild (0.9710 vs
0.9710). Matches the earlier in-memory experiment (197 vs 96 postings).
Verdict: **keep** aligned flushes; the namespace-wide in-place LIRE index is not needed for
recall (aligned + compaction matches it) and its per-flush apply is 12x a flush build.

### E6. Churn with drift (same, inserts ordered along a random projection)

| shape | recall @5% | gap vs rebuild | vectors @0.95 | vectors @0.98 |
|---|---:|---:|---:|---:|
| kosha/1+10 | 0.9631 | -1.24 | 6,336 | 15,661 |
| lire-tree | 0.9709 | -0.46 | 4,289 | 14,189 |
| aligned/1+10 | 0.9687 | -0.68 | 4,182 | 13,607 |
| aligned/compacted | 0.9713 | -0.42 | 4,336 | 14,190 |
| rebuild | 0.9755 | 0 | 4,611 | 10,580 |

Full compaction under drift: 213 splits / 13 merges, 1,836 -> 2,036 leaves, 1.6 s.
Reading: LIRE stays within 0.5 pt of a rebuild at the default budget (gate: 1 pt), so no
background rebuild is needed for this drift. At 0.98, though, LIRE-maintained leaves need
34% more vectors than a rebuild (14.2k vs 10.6k): drifted regions end up in leaves whose
centroids moved but whose neighbours were not reassigned beyond `reassign_radius` (8).
Design for a local rebuild trigger (not implemented, the gate did not require it): per
compaction, track per-level-0-node p90 radius against the node's radius at its last rebuild
(the #464 `radius_reference` idea, per node instead of per column); when it inflates past
1.5x, re-cluster just that node's leaves from their members in the compaction output
(bounded: <= 2F leaves, ~100 vectors each), retiring the old leaf ids through the forward
table like a split.

### E4. RaBitQ on tree leaves (200k)

1-bit codes against the leaf centroid (`encode_rabitq`, LUT estimator), shortlist = every
candidate whose upper bound reaches the k-th best lower bound (eps0 = 1.9), exact rescore
from f32. Bytes = codes (dim/8 + 12 B) + rescored f32 vectors.

| budget (leaves) | recall f32 = rabitq | f32 p50 ms | rabitq p50 ms | speedup | f32 KB | rabitq KB |
|---:|---:|---:|---:|---:|---:|---:|
| 25 | 0.9048 | 1.57 | 0.72 | 2.2x | 12,183 | 975 |
| 75 | 0.9591 | 3.82 | 1.37 | 2.8x | 36,422 | 2,061 |
| 175 | 0.9807 | 8.31 | 2.67 | 3.1x | 84,715 | 4,178 |
| 374 | 0.9926 | 17.14 | 5.17 | 3.3x | 179,926 | 8,334 |

Recall is identical at every budget (the bound never dropped a true neighbour here).
NEON LUT kernel; x86 with AVX-512 VPOPCNTDQ (tpuf's kernel) should widen the gap.

Proposal: flip `KOSHA_VECTOR_QUANTIZATION` default to `rabitq` once all of these hold:
1. every query pod runs a release that reads vector index header versions 5 and 8 (RaBitQ
   since #372; 8 = RaBitQ with quantile radii) - same rollout rule as any format bump, and
   the rollback note in `docs/configuration.md` (turn off and compact before downgrading);
2. `KOSHA_VECTOR_STORE=sidecar` (the default) everywhere: a quantized column must rescore
   from `doc_vectors.bin`, the server refuses `inline` + `rabitq`;
3. `KOSHA_VECTOR_RESCORE_FACTOR` stays at 4 (rescores up to 8 x k x 4 bound-admitted
   candidates); the error-bound shortlist made recall identical here;
4. `KOSHA_VECTOR_WRITE_VERSION` >= 4 on writers (default 4);
5. the 10M MS MARCO sweep (`knn_sweep`) confirms recall@10 within 0.5 pt at the same budget
   and the cold-path cost of ranged `doc_vectors.bin` reads for rescoring (not measured here).

### E5. Cluster-aware filtering (200k, 300 queries, `hierarchy_bench filtering`)

Attribute selectivity 1/10/50%, random or correlated with the embedding (top-s share along a
random projection). `widen` = #252 shape: probe the nearest L leaves, score passing rows;
`cluster` = a `(value, leaf) -> rows` index: the nearest L leaves that have a match, scoring
only matching rows. Postings are fetched whole in both (bytes = full leaves read). Cheapest
leaf count reaching the target:

| filter | widen @0.95 | cluster @0.95 | widen @0.98 | cluster @0.98 | leaves with a match |
|---|---:|---:|---:|---:|---:|
| random 1% | 622 (0.961) | 374 (0.970) | 1,245 (0.996) | 622 (0.994) | 1,404 / 2,491 |
| random 10% | 175 | 175 | 622 (0.988) | 374 (0.980) | 2,483 |
| random 50% | 100 | 100 | 250 | 250 | 2,491 |
| correlated 1% | 2,491 (all) | 250 (0.964) | 2,491 | 374 (0.994) | 520 |
| correlated 10% | 622 (0.950) | 622 (0.974) | 1,245 (0.984) | 1,245 (0.995) | 1,781 |
| correlated 50% | 125 | 125 | 374 | 374 | 2,431 |

The #252 default (5% / selectivity, capped at all leaves) reads every leaf at 1%, half at 10%
and 10% of them at 50% (recall 0.975-0.98 at 50%).
Reading: the cluster-level downsample wins where matches are sparse per leaf: 10x fewer
postings for a correlated 1% filter, 1.7x for random 1%, ~1.7x at 0.98 for 10%; nothing at
50%. kosha's exact path (#252) still beats both when few documents pass in total.
Verdict: **promising, not implemented** in kosha (bench only). Needs a per-segment
`(value, leaf)` downsample written next to `vector.leaves`; tpuf's own notes say the
cluster-address coupling costs write amplification, which leaf-aligned immutable segments
avoid (doc_seq addressing stays).

### E7. Cold path against MinIO (RustFS 1.0.7 `minio` service, real server)

`kosha-server --features migrate` built from the branch, run in the dev image
(`.claude/docker/compose.dev.yml` `server`, cpuset 0-3, 3 GiB) against the repo stack's
`minio` + `postgres`; scheduler and usage warm-up off; 20k dbpedia vectors per namespace:
14k flushed in ~1k batches, full compaction (bootstraps the tree: 165 leaves, 1 upper level),
then 6k in 8 more flushes. Server recreated (empty cache) before every query; 5 queries x
cold + warm. `scripts/bench/tree_cold_path.py`.

| namespace / planner | s3_rounds | files | MB | vector GETs | centroids | postings | cold total ms | warm ms | recall (5 q) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| plain (unaligned), default | 3 | 36 | 2.0 | 9-13 | 243 | 13 | 15-23 | 1.7-3.2 | 0.68 |
| aligned, default planner | 3 | 36 | 6.7 | 36-52 | 1,040 | 52-57 | 25-28 | 2.3-3.1 | 0.88 |
| aligned, tree routed | 3 | 46 | 7.7 | 35-68 | 169 | 65-74 (10 leaves) | 23-36 | 2.1-3.3 | 0.88 |

Reading: a cold routed kNN is 3 object-store round trips (manifest/footers; offsets +
leaves + tree in one batch; ranged posting reads), the same as today and within tpuf's 3-4.
The tree adds one object (1 MB here) and the leaves sidecars to the middle batch. Two costs
showed up: aligned flush segments carry one tiny posting per leaf they touch (1,040 centroids
vs 243 for the same data unaligned), which the default planner pays in centroids and
postings; routing fixes the centroid side but still reads ~7 fragments per leaf across 9
segments (more vector GETs). Bug found and fixed in the run: cold nodes did not hydrate
`vector.leaves`/`vector.tree` (server-side file list), so routing silently fell back.
At 10M (~156k leaves) the f32 tree is ~0.96 GB: a cold node must not fetch it whole. Next
step: split the object into an upper-levels blob plus per-level-0-node leaf-centroid blocks
read by range (round trips: footers+upper levels, chosen leaf blocks, postings = 3-4).

### 1M runs: memory-limited

`/data/dbpedia-1m` is prepared (990k base, 10k queries, exact top-100 ground truth computed
with OpenBLAS in the prep container). The in-memory benches hold the f32 base (6.08 GB at
1M) plus at least one index copy, which does not fit the 6 GiB container on this 8.79 GiB
VM, so no 1M row is reported. The routing experiment (E3) already runs at the leaf count of
a ~10M-vector namespace; fragmentation/churn at 1M need either a larger VM (OrbStack memory)
or an mmap'd base, which needs `unsafe` (forbidden).

### Hierarchical routing, item 4 status

Implemented: beam routing replaces flat ranking when `KOSHA_KNN_TREE_ROUTING` is on;
splits propagate upward incrementally (`VectorTree::refresh`: only nodes above changed
leaves are recomputed, a node splits past 2F children, a level is added past 2F at the top).
Tested structurally after LIRE batches (`tests/hierarchy.rs`) and used by every churn row
above (the `lire-tree` tree went through 10 versions and ~200 splits). Not measured: routing
quality of the incrementally maintained upper levels against upper levels rebuilt from the
same leaves (next experiment; cheap with `VectorTree::from_leaves`).

## 8. Verdicts

| item | flag | verdict | evidence |
|---|---|---|---|
| 1. gap analysis | - | done | section 2 |
| 2. baseline + RaBitQ default | - | propose flipping to `rabitq` after the 10M sweep; list of preconditions in E4 | E0, E4 |
| 3. leaf-aligned segments (tree object, flush assign, leaf-keyed postings, merge by leaf, forward remap) | `KOSHA_VECTOR_TREE` | **keep** (experimental) | E1: recall independent of segment count; E2: aligned 1+10 = rebuild, 1.8x fewer vectors than today |
| 4. hierarchical routing | `KOSHA_KNN_TREE_ROUTING` | **keep**; orthant directory **drop** for high-d | E3: 98.5% top-10 leaves at 11% of centroids, 1.8x faster than flat; orthant 4x slower than flat |
| 5. cold path | (same) | 3 round trips, as today; **open**: tree object must be split for large namespaces | E7 |
| 6. cluster-aware filtering | - | **promising, not implemented** | E5: 10x fewer postings for correlated 1%, 1.7x random 1%, none at 50% |
| 7. drift | - | within gate (0.46 pt), no trigger implemented; trigger designed | E6 |
| in-place namespace LIRE index (`NamespaceIndex` per flush) | - | **drop** as a write path (12x a flush build, no recall gain over aligned + compaction) | E2 |

Acceptance gates: recall@10 within 0.5 pt of baseline at the same or lower cost - met for
items 3/4 (higher recall at lower cost); no BM25 regression - no BM25 code path changed (the
query change is one flag-gated branch in `knn_plan`; server change is kNN hydration + a log
suffix), BM25 tests in kosha-query/kosha-segment pass; on-disk changes versioned with old
readers unaffected - new files with their own magic/version, optional footer fields.

## 9. Next experiments

1. Split `vector.tree` into an upper-levels blob + per-level-0-node leaf-centroid blocks
   (ranged reads; quantize leaf centroids with RaBitQ like tpuf), measure cold bytes at
   100k+ leaves.
2. Coalesce fragments: order postings in `vector.idx` by tree order (level-0 node, then
   leaf) so one ranged read covers the neighbouring leaves a beam picks.
3. Small flush segments: scan exhaustively instead of routing (tpuf's unindexed WAL tail),
   threshold by bytes; removes the segments x leaves fragment growth.
4. Partial routing: route aligned segments through the tree, rank unaligned ones by their
   own centroids under the tree's cutoff, instead of all-or-nothing.
5. `(value, leaf)` downsample next to `vector.leaves` for filtered kNN (E5).
6. Incremental vs rebuilt upper levels after long churn (item 4 gap above).
7. Hydrate the holder's `vector.tree` on the write path for cold writers; prune the
   forward table once no live segment predates an entry.
8. 10M MS MARCO `knn_sweep=tree` on a snapshot built with `KOSHA_VECTOR_TREE=1`
   (docs/benchmarks.md has the steps).
9. RaBitQ default flip after the 10M sweep confirms recall and cold rescore cost.

PR: https://github.com/vakharwalad23/kosha/pull/1 (feat/tpuf-vector-architecture -> dev).

### E2b. Today's compaction on the churn data (rerun, `kosha/compacted`)

Rerun of E2/E6 with the existing compaction model (`tests/common/compaction.rs::lire_merge`:
adopt largest input, absorb the rest, rebalance) over the same 11 segments.

| | stationary | drifting |
|---|---:|---:|
| today's full compaction | 2,404 ms, 2,106 postings | 2,667 ms, 2,117 postings |
| aligned full compaction | 1,274 ms | 1,450 ms |
| recall @5%: today compacted / aligned compacted | 0.9705 / 0.9724 | 0.9687 / 0.9713 |
| vectors for 0.95: today compacted / aligned compacted | 4,959 / 4,520 | 4,725 / 4,336 |

Correction to E2's reading: after a full compaction today's layout is within 0.2-0.3 points
of the aligned one (1.1x more vectors), so the query win is between compactions and grows
with segment count. Flush/assign times in this rerun: 453 / 1,173 ms (stationary), 403 /
1,186 ms (drift); latencies differ up to ~15% from the first run, vectors and recall are
identical. The PR description has the full old-vs-new tables.

### E8. Fixing the three regressions (assignment beam, small postings, cold path)

Commits 7f69ba51 (beam + shared postings + tree order, `vector.leaves` v2), c8895a74
(`vector.tree` v2 without duplicate leaf centroids), 730c4271 (driver merge phase).

- Assignment beam sweep (1,852 leaves, 5k vectors, best of 3): beam 1 68 ms / 66.8% exact,
  2 103 / 85.0%, 4 172 / 95.9%, 8 555 / 98.9%, 16 625 / 99.9%, 32 1,303 / 100%, flat 1,242.
  `ASSIGN_BEAM` = 4. In churn: flush assign 186 ms vs 445 ms clustering vs 1,154 ms beam 32;
  recall unchanged (0.9714 vs 0.9710 @5%).
- Shared postings (`MIN_SHARED_POSTING` = 4): postings per 5k flush 1,128 -> 570 (m16: 161);
  recall-0.95 cost 4,498 -> 5,249 vectors, 228 -> 204 reads (m16: 8,299 / 149).
- Flush-segment merge by leaf (no LIRE): 57 / 67 ms vs today's 2,971 / 3,201 ms (stationary /
  drift); merged layouts query at parity (4,796 vs 4,626 vectors, 66 vs 50 reads at 0.95).
- Reads now counted with kosha's 64 KiB coalescing gap (`doc_spans`); tree-ordered postings:
  aligned/64 fragmentation 2,634 postings -> 945 reads.
- Cold MinIO, clean run (cold-path-7): unmerged old 21.2 ms / 2.0 MB / 11.6 GETs vs new
  29.1 / 4.3 / 44.2; merged old 13.1 / 1.9 / 10.2 vs new 12.3 / 2.0 / 9.4. Recall over 200
  queries on merged: 0.9240 vs 0.9215. Server full compaction 9 -> 1: 2.05 s vs 1.75 s.
- Gotchas hit: background scheduler re-merged segments during query runs (set
  `KOSHA_COMPACTION_INTERVAL_MS=0`); usage warm-up prefetched "cold" segments (set
  `KOSHA_WARMUP_USAGE=off`); a full merge with `KOSHA_VECTOR_TREE=1` bootstraps a tree in the
  "old" namespace (merge it with the flag off); 5-query recall is noise, use 200.
- Remaining gap: unmerged flush segments (offsets carry a full centroid per posting; more
  postings per query). Next: policy to merge aligned flush segments eagerly; an offsets format
  that omits centroids of one-leaf postings (they equal tree leaves).
