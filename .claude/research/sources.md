# Reference notes: turbopuffer vector architecture + SPANN / SPFresh / RaBitQ

Purpose: source material for a gap analysis between turbopuffer (tpuf) and kosha.
Date fetched for every source below: 2026-12-05.

Method: pages fetched with curl. tpuf docs fetched as markdown via
https://turbopuffer.com/docs-md/<page>.md (worked for every doc page tried).
tpuf blog posts are HTML only (every .md form of a blog URL returned 404), so
they were fetched as HTML and converted to text locally (macOS textutil).
arXiv papers: abstract page + full PDF (converted with pdftotext); for SPANN the
arXiv HTML version was also used to confirm the epsilon values.

Legend used below:
- STATED   = written in the source.
- DERIVED  = my arithmetic or inference from stated numbers (marked as such).
- NOT STATED = searched for, not found in any source read.
- Quotes are short and verbatim; everything else is paraphrase.

--------------------------------------------------------------------------------
## 0. Source status table
--------------------------------------------------------------------------------

| # | Requested URL | Final URL actually read | Status |
|---|---|---|---|
| 1 | https://turbopuffer.com/docs/architecture | https://turbopuffer.com/docs-md/architecture.md | READ |
| 2 | https://turbopuffer.com/docs/concepts | https://turbopuffer.com/docs-md/concepts.md | READ |
| 3 | https://turbopuffer.com/blog/ann-v3 | same (HTML) | READ |
| 4 | https://turbopuffer.com/blog/native-filtering | same (HTML) | READ |
| 5 | https://turbopuffer.com/docs/performance | https://turbopuffer.com/docs-md/performance.md | READ |
| 6 | https://turbopuffer.com/blog | same (HTML) + https://turbopuffer.com/blog/rss.xml | READ (index; see section 7) |
| 7 | https://terencezl.github.io/blog/2026/02/03/case-study-turbopuffer-ann-v3 | redirected to same URL with trailing "/" | READ (text only; embedded images not readable) |
| 8 | https://arxiv.org/abs/2410.14452 | abs + https://arxiv.org/pdf/2410.14452 (v1) | READ |
| 9 | https://arxiv.org/abs/2111.08566 | abs + https://arxiv.org/pdf/2111.08566 (v1) + https://arxiv.org/html/2111.08566 | READ |
| 10 | https://arxiv.org/abs/2405.12497 | abs + https://arxiv.org/pdf/2405.12497 (v1) | READ (main body + param studies; long appendix proofs not read) |
| 11 | https://arxiv.org/abs/2409.09913 | abs + https://arxiv.org/pdf/2409.09913 (v1) | READ (main body; appendix proofs not read) |

No requested link 404'd or moved (only the terencezl trailing-slash redirect).
Extra tpuf docs read because they hold sharding / consistency / limit facts:
- https://turbopuffer.com/docs-md/sharding.md
- https://turbopuffer.com/docs-md/limits.md
- https://turbopuffer.com/docs-md/guarantees.md
- https://turbopuffer.com/docs-md/tradeoffs.md
- https://turbopuffer.com/docs-md/query.md (consistency param, perf fields only)
- https://turbopuffer.com/docs-md/vector.md (top of page only)
- https://turbopuffer.com/docs-md/pinning.md (top half)
- https://turbopuffer.com/docs-md/warm-cache.md
- https://turbopuffer.com/docs-md/recall.md (top half)
- https://turbopuffer.com/llms.txt (doc index)

Paper identities (from arXiv abs pages):
- 2410.14452 = "SPFresh: Incremental In-Place Update for Billion-Scale Vector
  Search", Xu et al., SOSP '23 (arXiv v1 18 Oct 2024). DOI 10.1145/3600006.3613166
  (the same DOI the tpuf architecture page links).
- 2111.08566 = "SPANN: Highly-efficient Billion-scale Approximate Nearest
  Neighbor Search", Chen et al., NeurIPS 2021 (v1 5 Nov 2021).
- 2405.12497 = "RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical
  Error Bound for Approximate Nearest Neighbor Search", Gao and Long, SIGMOD 2024
  (v1 21 May 2024).
- 2409.09913 = "Practical and Asymptotically Optimal Quantization of
  High-Dimensional Vectors in Euclidean Space for Approximate Nearest Neighbor
  Search" (Extended RaBitQ), Gao, Gou, Xu, Yang, Long, Wong (v1 16 Sep 2024,
  "Preprint").

--------------------------------------------------------------------------------
## 1. tpuf docs: Architecture (docs-md/architecture.md)
--------------------------------------------------------------------------------

Hardware napkin numbers printed at top of page (STATED):
- Bandwidth: DRAM 300GB/s, NVMe 10GB/s, S3 <5GB/s.
- Latency: DRAM ~100ns, NVMe 100us, S3 ~100ms.
- Cost: DRAM $2/GB-mo, SSD $0.08/GB-mo, S3 $0.02/GB-mo.
- S3 GET latency p50 63ms, p99 78ms, p999 118ms.
- S3 PUT latency p50 100ms, p99 195ms, p999 274ms.

Query routing and cache:
- API -> cluster of Rust binaries reading the DB on object storage.
- After first query, namespace documents cached on NVMe SSD. Subsequent queries
  routed to the same query node for cache locality, but any query node can serve
  any namespace.
- First (cold) query reads object storage directly: "p50=874ms for 1M
  documents"; cached queries "p50=14ms for 1M documents". (NOTE: the
  performance page attributes the same 874ms / 14ms to 10M docs; see
  section 15 discrepancies.)
- Pre-flight "warm cache" hint exists (/docs/warm-cache).
- Multi-tenant: each ./tpuf binary serves many tenants; single-tenant clusters
  and BYOC on request.

Write path / WAL (STATED):
- Each namespace has its own prefix on object storage.
- "Every write adds a new file to the WAL directory inside the namespace's
  prefix." A successful write return = durably on object storage.
- Throughput ~10,000+ vectors/sec; write latency p50=165ms for 500kB.
- "Each namespace can currently write 1 WAL entry per second. Concurrent writes
  to the same namespace are batched into the same entry. If a new batch is
  started within one second of the previous one, it will take up to 1 second to
  commit."
- Diagram: UPSERT/PATCH/DELETE -> mem buffer -> "group commit (<= 1/s)" ->
  WAL at `s3://tpuf/{namespace_id}/wal`, files shown as 01.bin, 02.bin, ...
  Diagram markers: "index cursor" (everything before it is indexed+committed),
  "CAS commit point" (committed but unindexed between cursor and commit point),
  next file "written, not committed". Caption "~10ms for consistent read".
- After commit, data is "asynchronously indexed". "Any data that has not yet
  been indexed is still available to search ... with a slower exhaustive search
  of recent data in the log."
- Sharding: a namespace that would exceed a single index is partitioned across
  multiple internal indexes "that share the same WAL", fan-out and merge.

Consistency (STATED): strong by default (a subsequent query sees the write).
Eventual consistency optional for lower warm latency; "staleness of up to about
one hour can be observed in the worst case."

Indexes (STATED):
- ANN index and BM25 inverted index both "optimized for object storage to
  provide good cold latency (~500ms on 1M documents)". Exact indexes for
  metadata filtering.
- Diagram: region contains multiple `./tpuf indexer` and `./tpuf query` nodes
  (query nodes each have Memory Cache + NVMe Cache). Object storage holds an
  "Indexing Queue" and `/{org_id}/{namespace}` with `/wal` and `/index`.
- "Vector indexes are based on SPFresh ... centroid-based ... It has a fast
  index for locating the nearest centroids". Centroid index "minimizes
  roundtrips and write-amplification, compared to graph-based indexes like HNSW
  or DiskANN".
- Cold query: "the centroid index is downloaded from object storage. Once the
  closest centroids are located, we simply fetch each cluster's offset in one,
  massive roundtrip to object storage."
- Object layout diagram for `/{org_id}/{namespace}/index`: `centroids.bin`,
  "Namespace Config", `clusters-1.bin`, `clusters-2.bin` (each clusters file
  holds several clusters). This is explicitly a simplified picture: "In reality,
  there are more roundtrips required for turbopuffer to support consistent
  writes and work on large indexes."
- "each roundtrip to object storage takes ~100ms. The 3-4 required roundtrips
  for a cold query often take as little as ~400ms."
- Warm: "p50=14" (ms); the remaining warm cost is "The roundtrip to object
  storage for consistency, which we can relax on request for eventually
  consistent sub 10ms queries."

Cold-query round-trip diagram (STATED):
- Roundtrip 1: "Metadata" ("Metadata is downloaded for the turbopuffer storage
  engine. The storage engine is optimized for minimizing roundtrips.")
- Roundtrip 2: "Filter index", "Centroid index", "Unindexed WAL" fetched in the
  same round trip ("starts navigating the first level of the indexes. In many
  cases, only one additional roundtrip is required. But the query planner makes
  decisions ... tradeoffs between additional roundtrips and fetching more data
  in an existing roundtrip.")
- Roundtrip 3: "Clusters".

--------------------------------------------------------------------------------
## 2. tpuf docs: Concepts (docs-md/concepts.md)
--------------------------------------------------------------------------------

- ANN: SPFresh; ">90-95% recall@10 even in large namespaces".
- Attribute index: inverted indexes for filterable attributes; "aware of the
  primary vector index and understand the clustering hierarchy, allowing them to
  work together for high-recall filtered vector searches."
- Branch: instant copy-on-write clone of a namespace.
- Cache hierarchy: object storage (source of truth) -> NVMe SSD (recently
  queried namespaces) -> memory (frequently accessed). "small, ranged reads
  directly from object storage for fast cold queries without needing to load
  entire namespaces."
- Compute-storage separation: all durable state on object storage; compute
  stateless; any node serves any namespace.
- Filtering: equality, comparison, nested AND/OR, glob, regex; filterable
  attributes indexed in inverted indexes.
- FTS/BM25: per-attribute BM25 index; hybrid via client-side fusion /
  multi-query.
- Group commit: while a write is in flight, new writes buffer in memory; flushed
  together when it completes; decouples throughput from ~200ms object-store
  write latency. Used for the WAL and for the internal indexing job queue.
- Indexing: "asynchronously indexed by separate indexing nodes"
  (compute-compute separation). "Unindexed data is still searched exhaustively
  for strongly consistent queries." Progress visible as `unindexed_bytes` and
  `unindexed_rows` in metadata endpoint. Attributes indexed by default;
  `filterable: false` to opt out.
- LSM tree: "built natively on object storage. When a write is committed to the
  WAL, it triggers an asynchronous indexing job that builds the index on the LSM
  tree." Any indexing node can run compaction. "Compaction runs periodically to
  merge sorted runs ... ensuring deleted data is eventually removed." Target:
  "sub-second cold query latency".
- Multi-tenancy: unlimited namespaces; each namespace has its own vector index,
  FTS index, attribute index.
- Namespace: own prefix; "Smaller namespaces generally provide better query
  performance."
- Primary key: u64, 128-bit UUID, or string up to 64 bytes.
- Query/indexing nodes: query nodes handle reads AND writes; indexing nodes
  maintain indexes asynchronously, "writing to object storage new index states
  that query nodes discover." Both auto-scale.
- Read consistency: strong = sees all data written before the query started,
  "~10ms latency floor due to object storage checks for the latest writes."
  Eventual: "searches up to 128 MiB of unindexed data and allows data to be up
  to about one hour stale in the worst case. Over 99.8% of queries return
  consistent data even with eventual consistency."
- Recall: measured on 1% of live traffic; aims for 90-95% recall@10 for all
  queries incl. filtered.
- Regex/glob: trigram index narrows candidates, then exhaustive evaluation.
- SPFresh: "incrementally updates clusters as vectors change ... avoids
  expensive full index rebuilds".
- WAL: writes batched "for up to a second"; concurrent writes combined into one
  WAL entry; durable file in WAL dir on success.
- Sharding: shared WAL, docs assigned to shards by hash of id, fan-out + merge.

--------------------------------------------------------------------------------
## 3. tpuf docs: Performance (docs-md/performance.md)
--------------------------------------------------------------------------------

Published numbers (STATED):
- Upsert (512kb docs; time to durable ack; immediately visible to consistent
  reads): p50=165ms, p90=248ms, p99=850ms.
- Vector query (768 dims, f16, 10M docs, ~15GB, strongly consistent):
  - warm: p50=14ms, p90=17ms, p99=27ms
  - cold: p50=874ms, p90=1214ms, p99=1686ms
- Full-text search (BM25, 1M docs, ~300MB, strongly consistent):
  - warm: p50=13ms, p90=18ms, p99=29ms
  - cold: p50=316ms, p90=381ms, p99=559ms
- No recall number on this page (recall target is on concepts/limits: 90-95%
  recall@10, limits table "90-100%").

Guidance (STATED): split 100M namespace into 10x10M if natural grouping exists;
u64/UUID ids (UUID native 16B vs 36B string; u64 8B); inverted index for
filterable attributes; `filterable: false` = better indexing perf + 50% discount;
small namespaces; shard namespaces near single-index size limit; prewarm; smaller
vectors (512 vs 1536 dims; f16 faster than f32; i8 faster still; int8 output of
QAT models matches f32); branching for copies; batch writes (max 512MB per
request, batch discounts up to 50%); concurrent writers; limit
include_attributes; eventual consistency for throughput; pin high-QPS
namespaces; patches read ALL attributes of patched docs (keep >10KB attributes
in a separate namespace); keep first-stage ranking simple (100-1,000 hits then
rerank); anchored glob/regex patterns; separate ANN and BM25 namespaces if
combined indexing is slow ("temporary workaround").

--------------------------------------------------------------------------------
## 4. tpuf docs: sharding, limits, guarantees, tradeoffs, query, pinning
--------------------------------------------------------------------------------

Sharding (docs-md/sharding.md, STATED):
- Shard if namespace would exceed single-index size limit or size bottlenecks
  indexing. Rule of thumb: one shard per TB.
- Default: a namespace is backed by a single index.
- Assignment: `hash(id) % num_shards`; "Each shard is its own index, but all
  shards share the same write-ahead log and namespace metadata."
- Writes commit once to the shared log; each shard indexes only its docs.
  Queries scatter to every shard and merge.
- Strong-consistency queries: each shard reads the same snapshot. Eventual:
  each shard may serve a different snapshot based on its local indexing
  progress.
- Limits: max 1TB per shard; 500M docs per shard (soft); max 256 shards per
  namespace (8 by default, contact to go higher); effective max 256TB.
- No in-place resharding (copy_from_namespace to a new namespace); branching not
  supported on sharded namespaces; no custom routing.
- "every query waits on every shard, so a slow shard sets the tail latency".
- Pinning composes: each shard pinned individually; replicas per shard
  (8 shards x 2 replicas = 16 query nodes).

Limits table (docs-md/limits.md, STATED, selected):
- Max docs per namespace: 128B @ 256TB (seen: 100B @ 200TB).
- Max shards per namespace 256; max docs per shard 500M @ 1TB.
- Max namespaces: unlimited (seen 250M+).
- Max dense dims 10,752. Max vector columns per namespace 8.
- Max inactive time in cache: "hours" (current avg cache SSD expiry).
- Write throughput: global unlimited (seen 10M+ writes/s @ 32GB/s); per
  namespace 10k writes/s @ 32 MB/s.
- Max upsert request 512 MB. Max ingested, unindexed data: 2 GB (then upserts
  get HTTP 429 until backlog drops; unindexed docs visible in
  `.performance.exhaustive_search_count`).
- Max queries per namespace 5k+ QPS; max concurrent queries per unpinned
  namespace 16 (17th waits up to 800ms then 429; aggregates cost 4 slots, exact
  kNN 2 slots).
- Vector search recall@10: 90-100%. Footnote: "currently the configuration is
  hardcoded for this recall".
- Max limit.total 10k; max doc 64 MiB; max filterable value 4 KiB.
- patch_by_filter max 50k rows; delete_by_filter max 5M rows.

Guarantees (docs-md/guarantees.md, STATED):
- Durable writes: committed to object storage on successful return.
- Consistent reads by default; "staleness of about 100ms can be observed during
  (rare) scaling/failover operations, and staleness of up to about one hour can
  be observed after significant writes. Specifically, once a namespace has more
  than 128MiB of outstanding writes, further writes are not visible until they
  are indexed and loaded into cache." Small namespaces: tens of seconds; large:
  tens of minutes. (This text is attached to eventual consistency in query.md.)
- Atomic conditional writes; atomic batches (all writes in an upsert applied
  simultaneously).
- Sharded namespaces: writes commit once to shared WAL, apply to all shards
  all-or-nothing.
- "Object storage is the only stateful dependency ... All concurrency control
  is delegated to object storage."
- Compute-compute separation: query nodes handle queries + writes to object
  storage + write-through cache; expensive computation on indexing nodes.
- ACID: A, C, D. Conditional writes behave as Serializable; patch_by_filter /
  delete_by_filter behave as Read Committed (two-phase: evaluate filter on
  snapshot, then atomically re-evaluate on matched ids).
- CAP: prefers consistency over availability when object storage is
  unreachable; can be relaxed via query config.

Tradeoffs (docs-md/tradeoffs.md, STATED):
- Writes "take up to 200ms to commit"; thousands of writes/s per namespace.
- Consistent reads ~10ms floor = object storage `GET IF-NOT-MATCH` latency.
  S3 metadata p50=10ms p90=17ms; GCS metadata p50=12-18ms p90=15-25ms.
- P999 may be 100s of ms due to cold queries.

Query consistency param (docs-md/query.md, STATED):
- Default `{"level": "strong"}`: "Searches all unindexed writes and updates the
  cache."
- `{"level": "eventual"}`: "Searches at most 128MiB of unindexed writes." Reuses
  the node's cached view of the namespace for up to 60 seconds, refreshed in
  background; first query after >60s idle waits one object storage round trip.
  `max_staleness_seconds` up to 3600.
- Response perf fields: `cache_hit_ratio`, `cache_temperature`
  (hot/warm/cold), `server_total_ms`, `query_execution_ms`,
  `exhaustive_search_count` (unindexed docs processed), `approx_namespace_size`.
- Filters + vector: "the query planner will automatically combine the attribute
  index and the approximate nearest neighbor index for best performance and
  recall."

Vector guide (docs-md/vector.md): "Vectors are incrementally indexed in an
SPFresh vector index ... Writes appear in search results immediately."
"automatically tuned for 90-100% recall".

Pinning (docs-md/pinning.md, STATED):
- Headline "100B Vector Search": p50 46ms, p90 61ms, p99 185ms.
- Reserves compute + NVMe cache for one namespace; billed GB-hours; break-even
  ~10 QPS; evaluate when >16 GB and >10 QPS; pinning takes <30 min.

Warm cache (docs-md/warm-cache.md): `GET /v1/namespaces/:ns/hint_cache_warm`;
hint latency p50=1ms; free if already warm/warming else billed as a 0-row query.

Recall endpoint (docs-md/recall.md): `POST /v1/namespaces/:ns/_debug/recall`
picks `num` (default 25) random previously-inserted vectors, runs ANN and
exhaustive search, reports overlap.

--------------------------------------------------------------------------------
## 5. tpuf blog: ANN v3 (https://turbopuffer.com/blog/ann-v3)
--------------------------------------------------------------------------------

Title: "ANN v3: 200ms p99 query latency over 100 billion vectors". Author Nathan
VanBenschoten (Chief Architect). RSS date 2026-01-21; page says "Updated: May
05, 2026".

Workload (STATED): 100B vectors x 1024 dims x 2 bytes (f16) = 200TiB; target
>1k QPS, <=200ms per query.

Framing: vector search distance kernel ~ dot product = low arithmetic intensity
-> bandwidth-bound. Four bandwidth boundaries: object storage <-> NVMe; NVMe <->
DRAM; DRAM <-> L3/L2/L1; caches <-> registers. Memory-hierarchy figure:
registers <1KB >10TB/s; L1-L3 KB-MB 1-10s TB/s; DRAM GB-TB 100-500GB/s; NVMe
(direct I/O cache) 1-10s TB, 1-30GB/s; object storage PB-EB 1-10GB/s.

Hierarchical clustering (STATED):
- "Vector indexes in turbopuffer are based on SPFresh ... We extended the SPTAG
  graph-based index described in the original SPFresh paper, nesting clusters
  hierarchically in a multi-dimensional tree structure."
- "While hierarchical clustering is not new to v3" - it predates v3.
- Cold: instead of sequential graph round trips, "the hierarchy bounds the
  number of round-trips to object storage to the height of the SPFresh tree."
- At 100B scale: "we size deployments to store the entire tree on SSD" (object
  storage bandwidth too low).
- Spatial locality: vectors close in space stored contiguously -> little read
  amplification even with 4KiB min disk read.
- Temporal locality: upper levels accessed frequently -> stay in DRAM.
- "We use a 100x branching factor between levels of our tree ... Each node in
  the tree has approximately 100 children". Matches DRAM:SSD size ratio
  (10x-50x): if all data vectors fit on SSD, all centroid vectors fit in DRAM.
- Probe budget: "we needed to search about 500 data vector clusters (each 100
  vectors large) on each machine to achieve our recall target."
  500 x 100 x 1024 x 2B = 100MB per tree level.
- Unquantized throughput table: centroid levels = 3 levels in DRAM at 300GB/s ->
  1,000 QPS (300GB / (3 x 100MB)); data level = 1 level on NVMe at 10GB/s ->
  100 QPS. => disk-bound at ~100 QPS. (So the example tree has 3 centroid
  levels + 1 data level.)

Binary quantization (STATED):
- On insert, tpuf stores "both the full-precision vector (f32 or f16 per
  dimension) and a transparently computed, quantized form of the vector (1-bit
  per dimension)". 16-32x compression.
- Uses RaBitQ; estimator gives a confidence interval, e.g. true 0.75 vs
  estimate [0.69, 0.83]; vectors with non-overlapping intervals can be ordered;
  overlapping ones "must be recompared using their full precision vectors."
- Query: search over quantized vectors, use error bounds to find all vectors
  that could be in true top-k, fetch their full-precision vectors, rerank.
  "less than 1% of data vectors in the narrowed search space need to be
  reranked to avoid an impact on recall."

Placement (STATED):
- Upper levels of the quantized tree live in L3: level L holds
  100^L x 1024/8 bytes; with a "504MiB shared L3 cache, we can fit all three
  upper levels ... the largest requiring 100^3 * 128 = 128 MiB".
- Lowest level of the quantized tree (quantized data vectors) in DRAM.
- Full-precision vectors "remain on local SSD"; fetched in reranking "through
  a highly concurrent scatter-gather"; NVMe random read 50-100us, many
  parallel I/Os.
- Quantized bandwidth: 500 x 100 x 1024 x 2 / 16 = 6MB per level.
- Quantized throughput table: 3 quantized centroid levels in L3 at 600GB/s ->
  33,000 QPS; quantized data level in DRAM at 300GB/s -> 50,000 QPS; full
  precision rerank 1% of one level on NVMe at 10GB/s -> 10,000 QPS.
  Theoretical limit moves from 100 to 10,000 QPS.

Compute-bound result (STATED):
- Production saturated ~1,000 QPS (10% of theoretical). Binary codes raise
  arithmetic intensity: "RaBitQ algorithm reuses each bit four times when
  computing distance estimates (section 3.3.2 of the paper), leading to 64x
  higher arithmetic intensity."
- AVX2 lacks accelerated popcount; switched a core estimation kernel to
  AVX-512 VPOPCNTDQ (3-cycle latency, 1/cycle throughput): +30% kernel
  microbenchmark, ~+5% end-to-end production throughput.

Distribution (STATED):
- Storage-dense VMs (GCP z3, AWS i7i, Azure Lsv4) with 10-40TiB local NVMe;
  cluster of machines each storing a subset of the index.
- "simple random sharding works well. During ingestion, each vector is randomly
  assigned to one of the shards of the index. An ANN search query is broadcast
  to all shards, and the global top-k is stitched together from the
  sub-results." Cost scales linearly with machine count.
- Product: "transparent namespace sharding: a single namespace partitioned
  across up to 256 shards"; combine with pinning to keep each shard warm on its
  own SSD.

NOT STATED in ann-v3: split/merge thresholds, whether centroid levels are
rebuilt or updated in place, exact tree height for smaller namespaces, rerank
precision choice per namespace (only "f32 or f16"), RaBitQ query bits (B_q),
whether multi-bit (extended) RaBitQ is used, cold-query round trip count for
v3 (only "bounded by tree height").

--------------------------------------------------------------------------------
## 6. tpuf blog: Native filtering (https://turbopuffer.com/blog/native-filtering)
--------------------------------------------------------------------------------

Title "Native filtering for high-recall vector search", Bojan Serafimov,
2025-01-21.

- Index: clustering-based, "inspired by SPFresh". "As documents are inserted,
  overwritten and deleted, the size of each cluster changes, but the SPFresh
  algorithm dynamically splits and merges clusters to maintain balance. Because
  the index is self-balancing, it doesn't need to be periodically rebuilt".
- Search = (1) find nearest clusters, (2) evaluate all candidates in them.
  "if the SSD cache is completely cold, we need to do at most 2 round-trips to
  object storage to run a query" (vs a dozen+ for graphs).
- Pre-filter plan: 100% recall but cost O(dimensions x matches). Post-filter:
  fast but can be 0% recall. Table: postfilter 0% / 20ms; prefilter 100% / 10s;
  target 90% / 25ms.
- Goal: "no matter what kind of filters we have, the number of candidates
  considered remains roughly the same as it would be for an unfiltered query."
- Attribute indexes are "aware of the primary vector index, understand the
  clustering hierarchy and react to any changes (like the SPFresh rebalancing
  operations)".
- Native plan: "1. Find the nearest clusters that contain at least one match;
  2. Evaluate matching candidates from those clusters". Example: matches only in
  clusters 4 and 5 so clusters 0-3 are skipped even though closer.
- Filter -> data for vector search: (a) the set of relevant clusters, (b) "(if
  needed) the number of matches in each cluster", (c) "(if needed) the exact
  bitmap of matches within a cluster".
- Address: "For each document, the primary vector index assigns an address in
  the form of {cluster_id}:{local_id}, where local_id is just a small number
  unique to that cluster." Attribute index refers to docs by address; "When an
  address changes, the attribute index needs to be updated."
- Blob files cannot be partially updated; LSM storage engine turns partial file
  updates into KV overwrites. Key = (attribute_value, cluster_id), value =
  Set<local_id>, compressed as bitmaps.
- Cold-path: "we pre-compute a downsampled version of each index to cluster
  granularity, which allows us to perform bitmap unions and intersections on the
  cluster level before fetching exact bitmaps (if at all needed). This two-step
  process also limits the number of blob storage round-trips".
- Example: row-level `path=foo/src/bar.rs -> [4:0, 5:2, 5:3, 5:4]`;
  cluster-level `path=foo/src/bar.rs -> [4, 5]`.

NOT STATED in the post: explicit selectivity thresholds, how the planner
switches between plans by selectivity, how many extra clusters are probed when
filters are selective, cost model. Related statements elsewhere:
- CMU talk (section 8.10): "the planner has to be aware of when it's better to
  filter versus score because sometimes it's better to score and then filter,
  and other times it's better to filter first."
- Postgres FM podcast: "our query planner is recall-aware. It does a lot of
  statistics and distribution of where the vectors are to ensure that we have
  high recall."
- Vector Podcast: filtered queries may need to "search maybe twice as many,
  maybe three times as many vectors to get the right recall."
- rip-vector-database (section 8.1) shows the inverted index maps an attribute
  value to ANN addresses, e.g. `K::AttrIndex("family", "Alcidae") -> vec![C0L3,
  C1L2, ...]`.

--------------------------------------------------------------------------------
## 7. tpuf blog index (https://turbopuffer.com/blog, cross-checked with rss.xml)
--------------------------------------------------------------------------------

The index page links 38 posts; rss.xml lists the same 38. Status codes:
R = read in full; T = full transcript fetched and keyword/snippet-searched for
technical content (not read end to end); O = fetched, judged off-topic by title
plus snippet scan, not read; CMU talk transcript was read in full (R).

| Date | Title | URL | Status |
|---|---|---|---|
| 2026-10-26 | The first search engine with fully vectorized query execution | /blog/fully-vectorized-search-engine | R |
| 2026-10-25 | Can Your AI Analyst Keep a Secret? (video) | /blog/video-can-your-ai-analyst-keep-a-secret | O |
| 2026-10-24 | How Bridgewater Turned 100 Million Documents Into an Edge (video) | /blog/video-how-bridgewater-turned-100-million-documents-into-an-edge | O |
| 2026-09-30 | RIP, vector database | /blog/rip-vector-database | R |
| 2026-09-29 | Why moving embedding inside turbopuffer drops search latency | /blog/native-embedding | R |
| 2026-09-04 | Post-training open-weight models for large-scale code search | /blog/large-scale-code-search | O |
| 2026-08-14 | How to ship a database every day | /blog/control-plane | R |
| 2026-08-03 | Building turbopuffer (AI Engineer x Pragmatic Engineer, video) | /blog/video-ai-engineer-pragmatic-engineer | T |
| 2026-07-01 | Connect AI to Billions of Legal Documents (Legora, video) | /blog/video-ai-engineer-legora | T |
| 2026-06-09 | RAG is dead, right?? (video) | /blog/video-rag-is-dead-right | O (0 keyword hits) |
| 2026-05-20 | Training SID-1 to beat GPT-5 at search with 1k+ QPS RL | /blog/reinforcement-learning-sid-ai | O |
| 2026-05-14 | Simon Eskildsen on scaling Shopify, building turbopuffer... (Cafe Cursor) | /blog/podcast-cafe-cursor | T |
| 2026-04-27 | Mixing numeric attributes into text search for better first-stage relevance | /blog/rank-by-attribute | R |
| 2026-04-12 | Building the database for trillion-scale AI search (video) | /blog/video-trillion-scale-search | T |
| 2026-03-12 | Retrieval After RAG: Hybrid Search, Agents, and Database Design (Latent Space) | /blog/podcast-latent-space | T |
| 2026-03-09 | Object storage-native database for search (CMU seminar, Andy Pavlo) | /blog/video-andy-pavlo-cmu | R (full transcript) |
| 2026-02-18 | Rust zero-cost abstractions vs. SIMD | /blog/zero-cost | R |
| 2026-02-12 | How to build a distributed queue in a single JSON file on object storage | /blog/object-storage-queue | R |
| 2026-01-21 | ANN v3: 200ms p99 query latency over 100 billion vectors | /blog/ann-v3 | R |
| 2026-01-14 | Designing inverted indexes in a KV-store on object storage | /blog/fts-v2-postings | R |
| 2026-01-07 | Why BM25 queries with more terms can be faster (and other scaling surprises) | /blog/bm25-latency-musings | R |
| 2025-12-09 | Vectorized MAXSCORE over WAND, especially for long LLM-generated queries | /blog/fts-v2-maxscore | R |
| 2025-12-04 | FTS v2: up to 20x faster full-text search | /blog/fts-v2 | R |
| 2025-11-13 | Faster vector search (Database School, Aaron Francis) | /blog/podcast-the-database-school-aaron-francis | T |
| 2025-11-04 | Billion-scale vector storage for RAG (Jason Liu) | /blog/podcast-jason-liu | T |
| 2025-10-30 | He built a new database in his bedroom (PMF Show) | /blog/podcast-pmf-show-he-built-new-database-bedroom-now-powers-cursor-notion-anthropic | O |
| 2025-09-18 | Economical way of serving vector search workloads (Vector Podcast) | /blog/podcast-vector-podcast-economical-way-serving-vector-search-workloads | T |
| 2025-09-12 | turbopuffer on Postgres FM | /blog/podcast-postgres-fm-turbopuffer | T |
| 2025-09-11 | Memory, evals, and efficient storage in AI systems (Bessemer) | /blog/podcast-bessemer | T |
| 2025-08-05 | How to build 10x cheaper with object storage (BarrChives) | /blog/podcast-barrchives-podcast-how-build-10x-cheaper-object-storage | T |
| 2025-07-22 | The infrastructure company powering the top AI apps (Unsupervised Learning) | /blog/podcast-unsupervised-learning-redpoint-ai-podcast-infrastructure-company-powering-top-ai-apps | T |
| 2025-05-29 | Billion-scale vector search with Notion (Data Council, video) | /blog/video-data-council-notion | T |
| 2025-03-29 | How do vector (search) databases work? (podcast) | /blog/podcast-how-do-search-databases-work | T |
| 2025-01-21 | Native filtering for high-recall vector search | /blog/native-filtering | R |
| 2024-11-16 | Building a database on object storage (podcast) | /blog/podcast-database-from-first-principles | T |
| 2024-09-11 | How to use AI to become a learning machine (Every) | /blog/podcast-every-how-use-ai-become-learning-machine | O |
| 2024-09-04 | Continuous recall measurement | /blog/continuous-recall | R |
| 2024-07-08 | turbopuffer: fast search on object storage | /blog/turbopuffer | R |

UNREAD with reason: the 7 rows marked O (off-topic: embedding model
training, RL, customer case-study videos, founder-story podcasts); every page
was fetched and a keyword scan found no indexing/storage content beyond
generic statements already covered. T rows were not read end to end because
they are 50-70KB conversational transcripts; facts quoted from them below come
from targeted snippet reads. No blog post on the index was skipped without being
fetched.

--------------------------------------------------------------------------------
## 8. Other tpuf posts: key mechanisms
--------------------------------------------------------------------------------

### 8.1 RIP, vector database (2026-09-30, Dan Harrison) - R
- tpuf v1: docs = id + vector. Started with SPANN, "eventually migrated to
  SPFresh to support incremental indexing. Vectors are clustered into groups,
  whose centroids are clustered in turn, repeated to form a tree with a single
  root."
- Storage layer = sorted unique KV map. Each cluster has a ClusterId; vectors
  in it get a dense LocalId; together = "ANN address" (e.g. C0L1). Keys:
  `K::Vector(C0L0)`, `K::Id(C0L0) = 7`; a centroid is itself a vector at the
  next level: `K::Vector(C1L4)`, `K::Id(C1L4) = C0`.
- v2 attribute filter index: `K::AttrIndex(attr, value) -> vec![ANN addrs]`;
  attributes stored under ANN address `K::Attr(C0L0, "family")`; FTS postings
  `K::FTS(attr, term) -> vec![(addr, term_count, doc_len)]`.
- Problems with ANN-address-as-primary-key: (1) storage amplification for
  multi-vector docs (contents duplicated per vector); (2) write amplification:
  "Any time a document is inserted, updated, or deleted, SPFresh may rebalance
  the vectors ... this rebalancing cascades to moving the full document
  contents, as well as any inverted (attribute and FTS) indexes that reference
  it. Updating just one vector can move hundreds of attributes and their
  indexes."; (3) block size constrained: "our ANN index works best with
  clusters of around 100-200 documents", so scans/aggregations are stuck at
  100-200-doc blocks.
- 100B+ vectors single index, 200ms p99 at 1k+ QPS on the current layout.
- tpuf v3 (storage, not ANN v3): stop keying on ANN address; ANN becomes "just
  another" secondary index. "100% of CI passes on turbopuffer v3"; not yet in
  production at time of post.

### 8.2 turbopuffer: fast search on object storage (2024-07-08, updated 2026-03-05) - R
- Cost model: RAM+3x SSD ~$3600/TB/mo; RAM cache 50% + 3x SSD $1600; 3x SSD
  $600; S3 + SSD cache (50% cached) $70; S3 $20. (1TB = 120M docs with 1536-d
  vectors + 2kB text.)
- "object-storage-first storage engine where object storage is the source of
  truth (LSM)". "any node can compact data". Each namespace = a prefix. Node
  death -> another node loads cache after a cold query (~500ms).
- Round trips: "p90 to object storage is around 250ms for <1MB"; "for a vector
  search query, we aim to limit it to a maximum of three roundtrips for
  sub-second cold latency."
- Numbers (older): 1M 768-d vectors (3GB): cold 444ms p90, warm 10ms p90.
  1M docs BM25 (300MB): cold 285ms p90, warm 18ms p90.
- Cursor: billions of vectors over millions of codebases, 95% cost drop.

### 8.3 Continuous recall measurement (2024-09-04, Morgan Gallant) - R
- Samples 1% of queries; exhaustive comparison; monitored. Target 90-95%
  recall@10 incl. filtered queries.
- Napkin (3 GiB/s SSD, 1536-d f32): exhaustive 1M=2s vs ANN 60ms; 10M 20s vs
  350ms; 100M 3.5min vs 2s; 1B 0.5h vs 10s. Ballpark vectors searched per query
  for an IVF index: sqrt(sqrt(n)) * sqrt(n) * q.
- Vector Podcast adds: exhaustive runs "on a separate worker fleet", metric to
  Datadog; "Many of our customers have 99.5% recall".

### 8.4 Distributed queue in one JSON file (2026-02-12, Dan Harrison) - R
- The indexing job queue "notifies indexing nodes to build and update search
  indexes after data is written to the WAL. The queue is not part of the write
  path". Old version: queues sharded per indexing node (slow node blocked its
  jobs). New: one `queue.json` on object storage + stateless broker; FIFO,
  at-least-once, 10x lower tail latency.
- Queue < 1 GiB. CAS (compare-and-set) on whole-file overwrite. GCS limit 1
  write/s per object; object replace up to ~200ms -> group commit -> broker
  does a single group-commit loop for all clients; ack only after the CAS write
  lands. Broker address stored in queue.json; new broker started if requests
  are slow; two brokers are safe due to CAS. Worker heartbeats written per
  claimed job; stale heartbeat -> another worker takes over.
- "group commit ... the same pattern turbopuffer uses for batching writes to
  the WAL."

### 8.5 The first search engine with fully vectorized query execution (2026-10-26, Adrien Grand) - R
- tpuf v3 (later this year) executes all queries via batch-at-a-time
  vectorized operators (vs Volcano). Average text query evaluates ~17 operators.
- SPFresh chosen because cluster partitions "can be scanned in batches";
  "doing more work, predictably, is faster than doing less work,
  unpredictably."

### 8.6 Rust zero-cost abstractions vs SIMD (2026-02-18) - R
- tpuf read path: "turbopuffer stores all indexed data in a Log-Structured
  Merge (LSM) tree. Key-value pairs are stored in sorted files (SSTables) on
  object storage." Each file has min/max key metadata; reads pick files by
  metadata then byte-range fetch key ranges. Merge iterator keeps newest value
  for duplicate keys.
- Per-element `next()` merge prevented vectorization: 100k ints 6.5ms;
  batched iterator (N=512) 110us. Customer ContainsAny BM25 query 220ms -> 47ms
  (filter bitmaps 67MB; NVMe 6,240 MB/s napkin). Current FTS p90 on 5M docs
  ~5-10ms hot.

### 8.7 FTS v2 / postings / MAXSCORE / BM25 latency / rank-by-attribute - R
- FTS v1 partitioned posting lists by vector cluster: key (term, cluster_id).
  On 40M MSMARCO the median per-cluster partition held ~1.5 postings, p90 ~11.
- FTS v2: posting blocks of ~256 postings independent of clusters; split when
  >512, merge when <128 (every block has >=1 full 128-posting bitpacked frame).
  Bitpacking (Quickwit port of simdcomp): ~741M postings/s/core decode
  (~4.5GB/s at 6B/posting vs zstd ~1GB/s).
- Index size 40M MSMARCO: v1 51.6 GiB -> v2 5.22 GiB (9.9x). Common Crawl 150M
  docs: most common term 833.1 MiB -> 340.0 MiB (avg postings/partition 57 ->
  316); 10,000th term 17.82 MiB -> 2.868 MiB (1.3 -> 303).
- Latency (5M Wikipedia, k=100), v1 -> v2: "san francisco" 8 -> 3ms; "the who"
  57 -> 7ms; "united states constitution" 20 -> 5ms; "lord of the rings" 75 ->
  6ms; long 14-term query 174 -> 20ms.
- Vectorized block-max MAXSCORE (Lucene-style): each postings iterator advanced
  many times in a batch before switching. Post notes analogy: WAND/HNSW =
  skipping first, MAXSCORE/SPFresh = throughput first.
- BM25 latency on 200M-doc Common Crawl (top_k=20, single thread, index in
  RAM): 1 term 1.0ms ... 15-term query 107.7ms (363M postings). Latency ~
  C*n^K with K 0.44-0.92 per query; top_k x10 -> ~+65% latency.
- rank-by-attribute: numeric/date attributes compiled into extra MAXSCORE
  clauses (sigmoid Decay/Saturate), scored at query time.
- Planned: same block-based posting structure for filtering, infix, prefix.

### 8.8 Native embedding (2026-09-29) - R
- Embedding call runs in parallel with reading namespace metadata from the
  index (metadata does not depend on the vector); cluster selection and scoring
  must wait for the query vector. Linear -150ms; Readwise median embedding
  latency 8x lower.

### 8.9 How to ship a database every day (2026-08-14) - R
- Control plane only; mentions ops jobs "one-off namespace reindexing,
  compacting a WAL, or garbage collecting the LSM". 100+ clusters.

### 8.10 CMU seminar transcript (2026-03-09, Simon Eskildsen) - R
Architecture / routing:
- LB consistent-hashes the namespace to the node most likely to have it
  cached; reads go memory cache -> NVMe cache -> object storage, fetching only
  needed blocks/subranges.
- "if you do a cold query on a million vectors or a few million vectors, it
  might take about 500 milliseconds to do the three to four round trips";
  in cache ~10ms, most of it the S3 freshness check; from disk ~20ms.
WAL and consistency:
- Write goes to the same node; written to the WAL on S3; success after S3
  commit; then written into that node's cache if prudent.
- "We don't actually use 0 and 2 and 3.bin. These are UUIDs committed into a
  manifest". Writes coalesced into a buffer, committed as a file, then
  "commit it into a manifest with compare and swap. When you do a read, we will
  do a consistent read on the manifest that has an inventory of the WAL."
- Freshness check = conditional GET (If-None-Match) on the manifest (metadata
  layer only): S3 ~8ms, GCS ~15-18ms, Azure ~5ms. Then "play the amount of the
  WAL over what we got back from the index"; "by default, turbopuffer is
  strongly consistent and will replay the WAL entirely on top of the index
  read."
- Q&A: if the WAL is e.g. 64MB ahead of the index, query consults the index
  clusters and replays the WAL on top, "we kind of do those two operations in
  parallel". Isolation for read-modify-write ops is read committed.
- New writes go into the WAL and into the NVMe cache (not memory cache) of the
  writing node, so the next query sees them without fetching from S3.
Indexing trigger:
- "When the WAL is far enough ahead of where we've last built an index, like
  the vector index, full-text search index, attribute indexes ... it will put
  it into the queue." Indexing ("compactor") nodes work the queue: compaction,
  index builds. (No numeric threshold given.)
- v1 rebuilt the whole vector index once the WAL progressed enough; v2 made
  vector indexing incremental (SPFresh) and introduced an LSM keyspace.
Storage layout:
- Per namespace prefix (randomized prefixes in reality): metadata files, WAL,
  LSM SSTables, and "a large metadata file that sort of spells out what keys
  are where". Hundreds of millions of namespaces. S3 LIST of 1000 entries takes
  0.5-1s; never used on the critical path.
- First RT: metadata ("lsm.json and the index.json. These might not actually be
  JSON files"), then upper tree layers, lower layers, then data.
- ~100MB/s per S3 connection: large objects split into parallel ranged GETs;
  small reads fetch whole block and adjacent blocks (1MB p99 ~80ms vs ~60ms for
  much smaller). Zero-copy on fetched ranges.
- Block size "around 128k" (balanced for NVMe and S3); direct I/O, no
  io_uring; copy from network not yet a bottleneck.
- LSM compaction: "more or less the simplest tiered compaction". Object-store
  tradeoffs: space amp cheap, write amp cheap, read amp more expensive, count of
  S3 ops matters, round trips matter.
NVMe cache:
- "We just use a FIFO ring buffer where you just continue to write ... At some
  point, you wrap around, and you start eating the tail." Read-through and
  write-through; prioritized (busy namespaces warmed first). v1 cache was a
  caching NGINX in front of S3.
SPFresh in production:
- Large cluster -> split; removals -> merge with adjacent clusters; vectors in
  nearby clusters may then belong elsewhere ("concurrency and implementation
  nightmare"). In production "almost a year, a year and a half"; "working on
  the new version of this". Hierarchical clustering = clusters of clusters (a
  tree). Quantize f16 -> binary; RaBitQ error bound decides which to rerank at
  full fidelity.
Object-storage tricks: speculate the next round trip and issue it in
parallel; metadata-layer requests faster than storage-layer (4kB file p99
~50ms vs metadata check p99 ~30ms); cached list starting points + thousands of
concurrent LISTs; 404s free on GCS.

### 8.11 Snippets from T-status talks (targeted reads only)
- Legora talk: "Ideally, you do around three [round trips]"; S3 p99 for a 1MB
  blob ~200ms; tree of clusters "a very, very complicated B-tree"; root
  centroids touched on every search so they sit high in the hierarchy ("almost
  all in DRAM"), leaves on SSD; NVMe cache treated as volatile like memory;
  for some workloads the disk cache was disabled and memory-only cache was
  acceptable.
- Database School (Aaron Francis): v1 = `centroids.json` (really binary) +
  `cluster_1.json` ... `cluster_128.json` per namespace; Cursor/Notion ran on v1
  through end of 2024; NVMe cache = one file the size of the disk, keys loaded
  into it.
- Jason Liu: consistency check against S3/GCS on every query; with eventual
  consistency "even the P99 is probably less than 10 milliseconds". tpuf does
  quantization internally; full precision kept for export.
- Vector Podcast (2025-09): per query, fetch "a little pointer file" to see the
  latest WAL entry; GCS check 12-16ms (small object ~8ms); search spans 1-2ms;
  eventual consistency then described as "up to one minute out of date" (docs
  now say up to ~1 hour, 60s default view refresh).
- Postgres FM: split illustration "let's say it's a thousand elements long"
  (illustrative, not a stated parameter); SPFresh also merges; "pgvector does
  not implement SPFresh; it is very difficult to implement correctly."
- Trillion-scale talk: 2024 growth 600M -> 10B vectors, 100k -> 10M namespaces,
  10k -> 1M writes/s; incremental indexing via SPFresh added at that point;
  100B problem broken into 100 x 1B shards with 100 searches per query;
  quantization rolled out to fit the 200ms budget; int8 vectors coming.
- Latent Space: ANN v3 on 100B vectors "p50 of around 40 milliseconds and a p99
  of 200 milliseconds"; "working on v4 and v5".
- Data Council (Notion): S3 auto-partitioning (no metadata store); "three to
  four round trips depending on the query plan" for ~1M vectors cold; metadata
  cached after the first query.
- How do vector databases work: query checks for an index file under the
  prefix; if none, exhaustive search; "apply the newest WAL on top of the index
  for that namespace".
- Building a database on object storage: whiteboard walk-through only (WAL of
  1.json, 2.json; list-based consistency; persist derived index with a WAL
  pointer; LSM to avoid rewriting whole index). Pedagogical, not the
  implementation.

--------------------------------------------------------------------------------
## 9. Synthesis: tpuf write path
--------------------------------------------------------------------------------

- WAL location: per namespace prefix; docs show `s3://tpuf/{namespace_id}/wal`
  and `/{org_id}/{namespace}/wal`. Docs diagram names files 01.bin, 02.bin...;
  CMU talk says real files are UUID-named and committed into a manifest by CAS.
- Format: NOT STATED beyond ".bin" files containing batched
  UPSERT/PATCH/DELETE operations. Atomic batches; all writes in an upsert apply
  together.
- Batching: group commit, at most 1 WAL entry per second per namespace;
  concurrent writes merged into one entry; up to 1s added latency. Upsert
  p50 165ms / p90 248ms / p99 850ms (512kb docs); tradeoffs page "up to 200ms".
- Durability: ack only after object-storage commit. Writing node also
  writes the batch into its NVMe cache (write-through).
- Indexer cadence: NOT STATED as a time interval. Statements: a committed write
  "triggers an asynchronous indexing job" (concepts); a job is enqueued "when
  the WAL is far enough ahead" of the last index (CMU, Data Council). Bounds:
  unindexed backlog > 2GB -> upserts get 429; eventual queries search <=128MiB
  of unindexed data; "tens of seconds" (small) to "tens of minutes" (large) to
  index + warm after big writes.
- Indexing nodes are separate from query nodes, auto-scaled; jobs go through a
  single-file object-storage queue with a stateless broker.
- Unindexed tail search: exhaustive scan of WAL entries after the index cursor;
  for strong reads the entire unindexed tail is replayed on top of the index
  read, done in parallel with the index search; counts reported as
  `exhaustive_search_count`.
- Consistency modes: strong (default; freshness check = conditional GET on
  manifest, ~8-18ms depending on cloud; ~10ms floor) vs eventual (no per-query
  check; cached view up to 60s, configurable to 3600s; <=128MiB unindexed
  searched; >99.8% of queries still consistent; worst case ~1h stale after
  >128MiB outstanding writes). Sharded: strong = single snapshot across shards;
  eventual = per-shard snapshots.
- S3 objects (names given in sources): `wal/` entries (`NN.bin` in docs,
  UUIDs in reality) + WAL manifest; `index/centroids.bin`,
  `index/clusters-N.bin`, namespace config (docs simplification); LSM SSTables
  + LSM/index metadata files ("lsm.json", "index.json" are illustrative names);
  global `queue.json` for indexing jobs. Real prefixes randomized.

--------------------------------------------------------------------------------
## 10. Synthesis: tpuf ANN index layout
--------------------------------------------------------------------------------

- Algorithm: SPFresh-style incremental clustered index (started as SPANN). The
  SPTAG centroid graph from SPFresh was replaced/extended by a hierarchical
  tree of centroids ("clusters of clusters").
- Cluster size: ~100 vectors (ann-v3); "around 100-200 documents" (rip post).
- Branching: ~100 children per node.
- Levels: 100B-scale example uses 3 quantized centroid levels + 1 data level
  (DERIVED from the ann-v3 tables). Smaller namespaces: NOT STATED.
- Tree update: SPFresh split/merge (and, per CMU, reassignment of neighbor
  vectors) maintained incrementally; no periodic rebuild. Rebalancing changes
  ANN addresses and so moves document contents and updates attribute/FTS
  indexes (current storage v2). Split/merge thresholds NOT STATED.
- Index scope: one ANN index per namespace by default; with sharding, one
  index per shard (shard = hash(id) % num_shards, shared WAL); max 256 shards,
  1TB / 500M docs per shard.
- Rebalancing across shards: none (fixed assignment; reshard = copy to new
  namespace). Within an index: SPFresh split/merge.
- Centroid caching: upper levels naturally hot -> DRAM; at 100B scale the
  quantized upper levels fit in L3 (504MiB; largest level 128MiB at 1024-d).
  Cold: centroid index downloaded from object storage in RT2.
- Quantization: RaBitQ 1 bit/dim for both centroid and data levels (ann-v3
  says "quantized ANN tree" levels). Quantized data level in DRAM. Query-side
  bits NOT STATED (RaBitQ paper default B_q = 4; ann-v3 "reuses each bit four
  times" is consistent with B_q = 4).
- Rerank: full-precision vectors (as stored, f32 or f16) on local SSD;
  error-bound-selected candidates (<1% of narrowed space) fetched by concurrent
  scatter-gather on NVMe (50-100us random reads).
- Probe budget at 100B: ~500 leaf clusters per machine.
- Cold query: 3-4 object-storage round trips typical (metadata; filter index +
  centroid index + unindexed WAL; clusters); native-filtering post says "at most
  2" for the index itself; ann-v3 says bounded by tree height. ~400-500ms for
  ~1M docs; 874ms p50 for the 10M benchmark.
- Scatter-gather (multi-shard): query broadcast to every shard, global top-k
  merged; slow shard sets tail.
- Latency at scale: 100B vectors p99 200ms at >1k QPS (blog); pinned 100B
  p50 46ms, p90 61ms, p99 185ms (pinning doc); "p50 around 40ms" (podcast).

--------------------------------------------------------------------------------
## 11. Synthesis: native filtering
--------------------------------------------------------------------------------

- Address: `{cluster_id}:{local_id}` (ClusterId + dense LocalId; rip post calls
  it the ANN address, e.g. C0L1).
- Row-level index: LSM key (attribute_value, cluster_id) -> bitmap of local_ids.
- Cluster-level index: precomputed downsample attribute_value -> set of
  cluster_ids; boolean algebra done on cluster sets first, exact bitmaps
  fetched only if needed.
- Plan: rank centroids, keep only clusters with >=1 match, evaluate only
  matching rows; target = same candidate count as unfiltered query. Per-cluster
  match counts used "if needed".
- Selectivity-dependent switching: not described in the native-filtering post;
  other sources only say the planner is "recall-aware", uses statistics on the
  distribution of matches vs vectors, and sometimes filters first vs scores
  first.
- Maintenance: attribute indexes react to SPFresh rebalancing (address
  changes -> index updates). This write amplification is a stated motivation
  for the tpuf v3 storage rewrite.
- FTS v1 also keyed postings by cluster; FTS v2 moved to ~256-posting blocks
  (128-512 split/merge) independent of clusters.

--------------------------------------------------------------------------------
## 12. Synthesis: performance numbers (all STATED)
--------------------------------------------------------------------------------

| Scenario | p50 | p90 | p99 | Source |
|---|---|---|---|---|
| Vector warm, 10M docs, 768-d f16, ~15GB, strong | 14ms | 17ms | 27ms | performance.md, vector.md |
| Vector cold, same | 874ms | 1214ms | 1686ms | performance.md |
| Vector cold, "1M documents" | 874ms | - | - | architecture.md (conflicts) |
| Vector warm, "1M documents" | 14ms | - | - | architecture.md |
| BM25 warm, 1M docs, ~300MB | 13ms | 18ms | 29ms | performance.md |
| BM25 cold, same | 316ms | 381ms | 559ms | performance.md |
| Upsert, 512kb | 165ms | 248ms | 850ms | performance.md |
| 100B vectors (pinned) | 46ms | 61ms | 185ms | pinning.md |
| 100B vectors, >1k QPS | ~40ms (podcast) | - | 200ms | ann-v3, Latent Space |
| 1M 768-d (2024 post) cold / warm | - | 444ms / 10ms | - | blog/turbopuffer |
| 1M BM25 (2024 post) cold / warm | - | 285ms / 18ms | - | blog/turbopuffer |
| Cold ~1M docs, 3-4 RTs | ~400-500ms | - | - | architecture.md, CMU |

Recall: target 90-95% recall@10 (concepts, continuous-recall); limits table
"90-100%", hardcoded configuration; many customers ~99.5% (podcast).
Namespace sizes: up to 500M docs / 1TB per shard; 128B docs / 256TB per
namespace; seen 100B @ 200TB.

--------------------------------------------------------------------------------
## 13. terencezl case study (third party)
--------------------------------------------------------------------------------

URL: https://terencezl.github.io/blog/2026/02/03/case-study-turbopuffer-ann-v3/
Dated Feb 3, 2026. Author Terence Z. Liu. Text read; embedded images (tpuf
charts) could not be read.

- Context: tpuf sizing guide formerly advised against single corpora above a
  certain size ("likely 1B"); multi-tenant amortization vs single huge
  namespace.
- DRAM for 1-bit codes: 100B x 1024/8 B = 12.5TiB (author's DERIVED number;
  centroid levels not included).
- Config A (match blog, DRAM-bound): 13 x i4i.32xlarge (1TiB DRAM, 29TiB NVMe
  RAID0, 128 vCPU). On-demand 13 x $10.98/h = $142.8/h (~$103k/mo); 3-yr
  savings plan 13 x $5.08/h = $66.04/h (~$48k/mo).
- fio on one i4i.32xlarge RAID0: 16k reads, 1024 jobs: 14.0GiB/s (15.1GB/s),
  ~919k IOPS, mean clat ~1.1ms, p99 3.6ms, p99.9 14.4ms.
- Argument: 13 nodes x 15GB/s = 195GB/s aggregate NVMe, so SSD is
  over-provisioned in the blog's per-machine math; put RaBitQ codes on SSD too.
- Config B (SSD-bound): (200TiB + 12.5TiB) / 29TiB = 7.3 -> 8 x i4i.32xlarge
  (~40% cheaper). 8 x 15GB/s = 120GB/s; 120GB / 6MB = 20,000 QPS (still
  compute-bound). Even unquantized f16: 120GB / 100MB = 1,200 QPS.
- Config C (CPU-heavy): c6id.32xlarge (128 vCPU, 256GB, 7.4TiB):
  212.5TiB / 7.4 = 28.7 -> 29 instances; 29 x $2.696/h = $78/h (1.2x of A)
  with 2.23x the CPUs.
- INT8 originals (non-uniform scalar quantization, <0.01 accuracy loss
  claimed): (100TiB + 12.5TiB) / 7.4 = 15.2 -> 16 c6id = $43/h (65% of A),
  1.23x CPUs. INT4: max loss 0.03 (query fp vs corpus quantized), 0.06 (both
  quantized).
- 100 QPS target: i3en.24xlarge (96 vCPU, 768GB, 58.5TiB): 112.5TiB / 58.5 =
  1.9 -> 2 instances = $9.44/h (14% of A).
- 1-10 QPS: r6in.4xlarge + 2 x 64TB gp3 = ~$14.8/h (more than the 100 QPS
  config); S3 storage alone for 112.5TiB ~ $3.1/h.
- Bytes per query used: 6MB per level quantized, 100MB per level f16 (taken
  from the tpuf blog). Memory per vector: 128 B for 1024-d 1-bit code;
  2048 B f16 original; 1024 B int8.
- Conclusion: quantized vectors on SSD, compute-optimized instances, revisit
  original precision.

--------------------------------------------------------------------------------
## 14. SPFresh / LIRE (arXiv 2410.14452; SOSP '23)
--------------------------------------------------------------------------------

Problem: in-place updates to a SPANN index degrade it. Fig 2 (SIFT, SPANN):
index built by applying 0.5M updates to a 1.5M base vs static 2M: recall drops
>1 point, tail latency 4x. Causes: posting growth and fixed centroids not
tracking distribution shift. Global rebuild costs (Table 1, billion scale):
DiskANN 1100GB / 32 cores / 2 days (or 64GB, 16 cores, 5 days); SPANN 260GB /
45 cores / 4 days.

Base index (SPANN, section 3.1): postings on disk; in-memory SPTAG graph index
over posting centroids; balanced small postings via hierarchical balanced
clustering; boundary vectors replicated across postings.

NPA (nearest partition assignment): each vector should live in the posting
whose centroid is nearest. Naive split can violate NPA for vectors in the split
posting and in neighboring postings (Fig 4).

LIRE operations:
- Insert: append to nearest posting (as SPANN). External API.
- Delete: tombstone via version map; vector never appears in results;
  physically removed later. External API.
- Split (internal): when a posting exceeds a length limit, evenly split into
  two using SPANN's multi-constraint balanced clustering; first GC deleted
  vectors and only split if still over the limit. Triggers reassign for the
  split postings and nearby postings.
- Merge (internal): when a posting is below a lower threshold, merge into its
  nearest posting (delete the smaller posting + centroid, append its vectors to
  the other). Reassign only the vectors from the deleted posting. Merges are
  triggered by the Searcher when it sees undersized postings.
- Reassign: for candidates, search the vector's new nearest posting, NPA check
  to drop false positives, then append to the new posting and delete from the
  old (via version bump).
- Numeric split/merge thresholds: NOT STATED in the paper (only "preset maximum
  length", "length limit", "minimum length threshold").

Reassign conditions after a split (Euclidean), old centroid A_o, new A_1, A_2:
- (1) vector v in the old (split) posting is a candidate iff
  D(v, A_o) <= D(v, A_i) for all i in {1,2}  (old centroid was at least as
  close as both new ones, so some neighbor B may now be closer).
- (2) vector v in a nearby posting (centroid B) is a candidate iff
  D(v, A_i) <= D(v, A_o) for some i in {1,2} (a new centroid got closer than
  the old one).
- Both are necessary, not sufficient conditions. Only "several A_o's nearest
  postings" are scanned. Default reassign range = nearest 64 postings
  (Fig 11: accuracy gain from 64 -> 128 marginal; top0/8/64/128 tested).
- Merge-triggered reassign needs no neighbor check.

Convergence proof: state = centroid set C (memberships M determined by C);
each split changes |C| by +1 and |C| <= |V|, so split-reassign cascades
terminate.

Architecture (Fig 5):
- In-place Updater: appends to posting tail; global in-memory version map
  (1 byte per vector: 7-bit reassign version + 1-bit delete flag); vectors on
  disk carry their version; stale if in-memory version > disk version. Sends
  split jobs when a posting exceeds the split limit.
- Local Rebuilder: job queue of split/merge/reassign; background
  multi-threaded; updates the in-memory SPTAG index with new centroids after
  split/merge complete.
- Concurrency: fine-grained posting-level write lock for append/split/merge;
  reads lock-free; reassign uses CAS on version map (abort if stale); lock
  contention <1% even skewed; <0.001% of inserts hit a posting deleted by a
  concurrent split (abort + retry).
- Block Controller: SPDK user-space raw NVMe; in-memory dense block mapping
  posting_id -> SSD block offsets (40 B per entry; "For one billion vectors,
  there only exist 0.1 billion postings" -> ~4GB mapping); free block pool;
  concurrent I/O queue. A posting typically spans 3-4 SSD blocks of
  <vector id, version, raw vector> tuples. APIs: GET, ParallelGET, APPEND
  (read-modify-write only the last block, copy-on-write + CAS mapping update),
  PUT.
- Crash recovery: periodic snapshot (centroid index, version map, block
  mapping, free pool; ~40GB for billion scale, 2-3s flush) + WAL of updates
  between snapshots; block-level copy-on-write with released blocks held until
  the next snapshot.

Foreground vs background: insert/delete in foreground (1 insert thread serves
600+ insert QPS); split/merge/reassign in background Local Rebuilder; 2:1
foreground:background thread ratio balances the pipeline (1 background thread
keeps up with up to 2 foreground threads).

Experiments (Azure Lsv3, 16 vCPU, 128GB, local NVMe):
- Workload A: SPACEV 100M, 1% delete + 1% insert per day for 100 days
  (600-1200 update QPS; DiskANN baseline uses streamingMerge every 30M
  vectors, R=64, L=40 search). 10ms hard latency cut for search.
- SPFresh P99.9 search latency stable ~4ms; SPANN+ (append-only) grows from
  4ms to >10ms; DiskANN spikes >20ms during rebuilds. SPFresh 2.41x lower
  P99.9 than DiskANN on average.
- Only 0.4% of insertions cause rebalancing; average 2 splits per
  rebalancing, max 160 with cascade length 3; merges 0.1% of updates; per
  reassign event 5,094 vectors evaluated, 79 actually reassigned.
- Insert latency avg 1.5ms. Memory <20GB (5.30x lower than baselines);
  DiskANN uses +60GB for streamingMerge +15GB second index.
- 86% of vectors have >1 replica; average 5.47 replicas per vector (similar to
  static build).
- SIFT (near uniform): SPANN+ close to SPFresh (little shift).
- Billion-scale stress (SIFT1B / SPACEV1B, 1% daily for 20 days; threads:
  4 update, 8 search, 3 background = 15): peak ~4K QPS search + ~2K QPS update
  on one NVMe; saturates IOPS (above the 400K guaranteed); recall10@10 stable
  >0.862 (uniform) and >0.807 (skewed) searching the nearest 64 postings;
  ~74GB memory, ~1300% CPU.
- Ablation (Fig 10): in-place only -> +split -> +split/reassign moves the
  recall-latency curve toward the static index.

--------------------------------------------------------------------------------
## 15. SPANN (arXiv 2111.08566; NeurIPS 2021)
--------------------------------------------------------------------------------

- Memory-disk hybrid inverted index: centroids in memory, posting lists on
  SSD. Code in microsoft/SPTAG. Deployed in Bing ("hundreds of billions").
- Challenges: posting length limit (bounded disk reads), boundary issue,
  diverse query difficulty (SIFT1M: 80% of queries need 6 postings for
  recall@1=100%, 90.48% need 12, 99% need 114).
- Posting length limitation: multi-constraint balanced clustering objective
  min ||X - HC||_F^2 + lambda * sum_i (sum_l h_li - |X|/N)^2; made scalable as
  hierarchical balanced clustering (recursively split into k clusters until
  each holds <= limit vectors), complexity O(|X| m k log_k N) instead of
  O(|X| m N).
- Centroid replaced by the real vector closest to it (navigation work also
  scores real candidates).
- Centroid index: in-memory SPTAG (space-partition trees + relative
  neighborhood graph), sub-millisecond nearest-centroid search.
- Posting expansion (closure multi-cluster assignment) on the final
  clustering step: x goes into posting i_j iff
  Dist(x, c_ij) <= (1 + eps1) * Dist(x, c_i1), with centroids sorted by
  distance. Only boundary vectors duplicated.
- RNG rule: skip cluster i_j for x if Dist(c_ij, x) > Dist(c_i(j-1), c_ij)
  (avoid duplicating into postings in the same direction).
- Query-aware dynamic pruning: search posting i_j iff
  Dist(q, c_ij) <= (1 + eps2) * Dist(q, c_i1), among the closest K.
- Hyperparameters used: at most 8 closure replicas per vector; max posting
  size 12KB for byte vectors, 48KB for float vectors; eps1 = 10.0; eps2 = 0.6
  (recall@1) and 7.0 (recall@10) (eps values confirmed in arXiv HTML).
  The paper does not say whether Dist is squared L2; eps values are as printed
  (eps1 = 10.0 looks large for plain L2, so check SPTAG code before reusing).
- Number of postings: about 10-12% of vectors for the billion-scale runs
  (memory matched to DiskANN: ~32GB SIFT1B/SPACEV1B, 60GB DEEP1B); ablation:
  16% centroids saturates performance on SIFT1M; >8 replicas gives no gain.
- HBC beats hierarchical k-means and random centroids; HBC clusters 1M points
  into 160K clusters in ~50s with 64 threads; whole index ~2 min.
- Results: >2x faster than DiskANN to 90-95% recall at the same memory on
  SIFT1B, SPACEV1B, DEEP1B; ~1ms for 90% recall@1/@10 with 32GB memory;
  DiskANN cannot reach 90% in <4ms on SPACEV1B. Best VQ capacity vs in-memory
  graphs on SIFT1M.
- Hardware: 2x Xeon 8171M (52 cores), 128GB, 2.6TB SSD RAID-0.
- Distributed: balanced partition + closure across M machines, best-fit bin
  packing by historical query access; 32 partitions: random dispatch to 32
  machines vs balanced clustering 9, + closure 8, + dynamic pruning 6.3
  (~80.3% less compute+IO); closure adds ~20% vectors per machine.
- DERIVED: 12KB byte posting / ~100-128 B per byte vector => roughly ~100
  vectors per posting; 48KB float / 384-512 B (96-128 x f32) => ~100-128
  vectors. Consistent with tpuf's ~100-vector clusters.

--------------------------------------------------------------------------------
## 16. RaBitQ (arXiv 2405.12497; SIGMOD 2024)
--------------------------------------------------------------------------------

Construction:
- Normalize: o = (o_r - c)/||o_r - c|| with c = centroid (in practice the IVF
  cluster centroid); q likewise relative to the same centroid.
  ||o_r - q_r||^2 = ||o_r - c||^2 + ||q_r - c||^2 - 2 ||o_r - c|| ||q_r - c|| <q, o>.
- Codebook: hypercube vertices {+1/sqrt(D), -1/sqrt(D)}^D rotated by a random
  orthogonal matrix P (a Johnson-Lindenstrauss transform). Only P is stored.
- Code: signs of P^-1 o -> D-bit string x_b. Default length = smallest
  multiple of 64 >= D (pad with zeros; padding raises bits and accuracy).
  Bits per dim = 1 (vs PQ default 2D bits, M = D/2 with k=4).
- Precompute per vector: ||o_r - c|| and <o_bar, o> (plus popcount of x_b).
  <o_bar, o> concentrates around ~0.8 (exact expectation 0.798-0.800 for D in
  [1e2, 1e6]).

Estimator and bound:
- Estimator <o,q> ~= <o_bar, q> / <o_bar, o>; unbiased (Theorem 3.2).
- Error: P{ |<o_bar,q>/<o_bar,o> - <o,q>| >
  sqrt((1 - <o_bar,o>^2) / <o_bar,o>^2) * eps0 / sqrt(D - 1) } <= 2 exp(-c0 eps0^2).
- Confidence interval: <o_bar,q>/<o_bar,o> +- sqrt((1 - <o_bar,o>^2)/<o_bar,o>^2)
  * eps0 / sqrt(D - 1), failure prob 2 exp(-c0 eps0^2). Error O(1/sqrt(D)) whp,
  asymptotically optimal for D-bit codes. eps0 = Theta(sqrt(log(1/delta))); in
  practice eps0 = 1.9 ("nearly perfect recall at around eps0 = 1.9", Fig 5,
  sweep 0.0-4.0).
- The naive estimator <o,q> ~= <o_bar,q> (PQ-style) is biased.

Query quantization:
- q' = P^-1 q, uniform scalar quantization to B_q-bit unsigned ints over
  [v_l, v_r], Delta = (v_r - v_l)/(2^B_q - 1), randomized rounding (unbiased).
- Theorem 3.3: B_q = Theta(log log D) keeps the added error O(1/sqrt(D)).
  Default B_q = 4 (error converges at ~4; B_q = 1 much worse, explains weak
  binary hashing).

Computation:
- <x_bar, q_bar> = (2 Delta/sqrt(D)) <x_b, q_u> + (2 v_l/sqrt(D)) sum x_b
  - (Delta/sqrt(D)) sum q_u - sqrt(D) v_l.
- Single code: decompose q_u into B_q bit-planes; <x_b, q_u> = sum_j 2^j
  <x_b, q_u^(j)> -> B_q AND+popcount ops on D-bit strings (each data bit used
  B_q = 4 times). ~3x faster than PQ/OPQ table lookup at equal accuracy.
- Batch: same FastScan SIMD trick as PQx4fs: split D bits into D/4 4-bit
  segments, LUT of 16 entries per segment, codes packed in batches of 32,
  shuffle-based lookup in registers.

Rerank strategy (IVF + RaBitQ):
- Probe N_probe IVF clusters; estimate all codes; if a vector's lower bound
  of distance > exact distance of current best (k-th) neighbor, drop it, else
  compute exact distance. No rerank-count hyperparameter (PQ/OPQ need 500,
  1,000, 2,500 tuned per dataset).

Numbers:
- Datasets: MSong (992,272 x 420), SIFT (1M x 128), DEEP (1M x 256),
  Word2Vec (1M x 300), GIST (1M x 960), Image (2,340,373 x 150).
- IVF with 4,096 clusters; K = 100; single thread; AVX2 (Zen2).
- Max relative error of RaBitQ <=40% on all datasets; PQx4fs/OPQx4fs ~100% max
  relative error except SIFT/DEEP; on MSong PQ/OPQ recall <60% even with
  reranking (recall falls as more buckets probed).
- RaBitQ with D-bit codes more accurate than PQ/OPQ with 2D-bit codes.
- Index time GIST, 32 threads: RaBitQ 117s, PQ 105s, OPQ 291s, LSQ >24h.
- RaBitQ+IVF beats OPQ+IVF and HNSW on QPS-recall on all six datasets.
- Unbiasedness verified on 10^7 pairs (GIST).

--------------------------------------------------------------------------------
## 17. Extended RaBitQ (arXiv 2409.09913)
--------------------------------------------------------------------------------

- Motivation: 1-bit RaBitQ = 32x compression; without reranking recall is low;
  goal is moderate compression (B bits/dim) with no raw-vector rerank.
- Simple padding extension ("RaBitQ (pad)") error decays only as
  O(1/sqrt(B D)); new method decays exponentially in B.
- Codebook: vectors with B-bit unsigned integer coordinates, shifted to be
  centered (y = y_u - (2^B - 1)/2), normalized, randomly rotated by P;
  size 2^(B D). B = 1 reduces exactly to original RaBitQ.
- Encoding: find y maximizing cosine with o' = P^-1 o; Lemma: the optimum is a
  rounding of t * o' for some rescale t; enumerate critical values of t
  ((x + 0.5)/o'[i]) in ascending order with a min-heap, O(1) incremental
  update each, up to D * 2^(B-1) candidates; complexity O(2^B D log D).
  Million-scale 3,072-d dataset quantizes "in a few minutes" at B = 5-7.
- Estimator: same <o_bar,q>/<o_bar,o>; inherits unbiasedness and bound.
  <o_bar, q> = (1/||y||) (<y_u, q'> - ((2^B - 1)/2) sum q'[i]); computable
  with the same kernels as scalar quantization.
- Theorem 3.2: B = Theta(log((1/D) * (1/eps^2) log(1/delta))) bits/dim suffice
  for error eps w.p. 1 - delta (asymptotically optimal space-error tradeoff).
- Empirical formula: with >99.9% probability, absolute inner-product error
  eps < 2^-B * c_eps / sqrt(D), c_eps = 5.75.
- IVF integration: MSB of every dimension = original 1-bit RaBitQ code. Store
  MSB plane y_0 separately from remaining bits y_last
  (y_u = 2^(B-1) y_0 + y_last). First estimate with MSBs via FastScan; drop if
  the bound proves it cannot be NN; else read remaining bits and refine
  incrementally. B = 5 / 9 -> y_last fits 4-bit / 8-bit SQ kernels.
- Results (IVF, K = 100, no reranking with raw vectors): "4-bit, 5-bit and
  7-bit quantization suffices to produce over 90%, 95% and 99% recall on all
  the tested datasets respectively"; abstract: ~6.4x compression -> >95% and
  ~4.5x -> >99% recall without raw vectors; 5-bit gives near-perfect average
  distance ratio while recall ~97%; OpenAI-embedding datasets: 3-bit >95%
  recall; B = 8 >99%.
- 2-bit: no explicit recall number in text; at B = 1-2 LVQ and SQ errors are
  "larger than ours by orders of magnitude"; RaBitQ (pad) competitive at 1-2
  bits but decays slowly.
- vs LVQ: for B > 6, LVQ average relative error 1.3x-3.1x larger at equal bits;
  gap bigger for B < 6. PQ/OPQ fail to beat SQ/LVQ at >= 4 bits/dim.
- Space (Table 2, GB, million-scale datasets; columns RaBitQ-3/4/5/7/8): e.g.
  0.18/0.23/0.28/0.39/0.44; another row 1.19/1.54/1.90/2.62/2.97 (dataset
  labels for rows did not survive PDF text extraction).
- Datasets incl. OpenAI-1536, OpenAI-3072, MSMARCO (Cohere v3), Youtube,
  Word2Vec, MSong, GIST.

--------------------------------------------------------------------------------
## 18. Discrepancies and caveats found across sources
--------------------------------------------------------------------------------

1. Cold/warm 874ms / 14ms: architecture.md says "for 1M documents";
   performance.md and vector.md say 10M docs (768-d f16, ~15GB). Treat
   performance.md (has full percentiles) as current.
2. Cold round trips: architecture "3-4"; 2024 intro post "maximum of three";
   native-filtering "at most 2" (index navigation only, cold SSD); ann-v3
   "bounded by tree height"; Legora talk "ideally around three".
3. Cluster size: ann-v3 ~100 vectors; rip post 100-200 docs; Postgres FM
   "a thousand elements" is an illustration only.
4. Eventual staleness: Vector Podcast (2025-09) "up to one minute"; current
   docs: 60s default cached view, max_staleness up to 3600s, worst case ~1h
   after >128MiB outstanding writes.
5. WAL file naming: docs diagrams 01.bin..; CMU talk: UUIDs + CAS manifest.
6. S3 metadata freshness: tradeoffs.md S3 p50 10ms / p90 17ms; CMU talk S3
   ~8ms, GCS 15-18ms, Azure 5ms; Vector Podcast GCS 12-16ms.
7. Recall: concepts/blog 90-95% recall@10 target; limits table 90-100%.
8. "SPFresh" in tpuf is not the paper verbatim: centroid SPTAG graph replaced
   by a multi-level centroid tree; disk layer is an LSM on object storage, not
   SPDK raw blocks; RaBitQ codes added. Split/merge/reassign details of tpuf's
   implementation are not published.
9. tpuf v3 (storage rewrite, ANN as secondary index) is distinct from ANN v3
   (hierarchical tree + RaBitQ). As of the 2026-09/10 posts storage v3 was not
   yet in production.
10. ann-v3 lists 1-bit RaBitQ only; no tpuf source mentions extended
    (multi-bit) RaBitQ.

--------------------------------------------------------------------------------
## 19. Explicitly NOT found in any source read
--------------------------------------------------------------------------------

- How often the indexer runs (time interval) or the exact WAL-lag threshold
  that enqueues an indexing job (only "far enough ahead"; bounds 128MiB / 2GB).
- WAL entry binary format and manifest format.
- tpuf split/merge size thresholds, reassign neighborhood size, whether
  centroids of upper tree levels are re-clustered or updated incrementally.
- Tree height for typical (<=500M) shards; probe count for non-100B
  namespaces; dynamic probe pruning (SPANN eps2-style) in tpuf.
- Whether boundary replication (SPANN closure / RNG) is used by tpuf.
- RaBitQ query bits (B_q) in tpuf; whether rerank reads f16 or f32 when the
  namespace was written as f32 (only "f32 or f16" stored as written).
- Selectivity thresholds in the filtered-ANN planner.
- Object names inside the LSM (SSTable naming) beyond illustrative
  "lsm.json"/"index.json".
- Per-shard vs global probe budget when a sharded namespace is queried (each
  shard is an independent index; ann-v3 quotes ~500 clusters "on each
  machine").

--------------------------------------------------------------------------------
## 20. Directly comparable points for the kosha gap analysis (from sources only)
--------------------------------------------------------------------------------

- Index unit: tpuf has one mutable SPFresh tree per namespace (or per shard,
  max 256) maintained incrementally via split/merge; kosha has one flat
  SPANN/SPFresh index per immutable segment with a global probe budget across
  segments' centroids. tpuf's sharded case is the closest analogue
  (independent indexes, broadcast, merge), but tpuf shards are hash-assigned
  and each has its own probe budget per machine.
- Centroid navigation: tpuf replaced the SPTAG centroid graph with a ~100-way
  centroid tree so cold navigation costs <= tree-height round trips and upper
  levels stay in DRAM/L3; kosha ranks all segments' centroids (flat) under one
  budget.
- Quantization: tpuf stores 1-bit RaBitQ codes for every level, keeps
  quantized leaves in DRAM, full vectors on NVMe, reranks <1% via error
  bounds (RaBitQ eps0 = 1.9 style).
- Unindexed data: tpuf searches the unindexed WAL tail exhaustively per query
  (strong) or <=128MiB (eventual), with a 2GB backlog cap.
- Filtering: tpuf attribute indexes key on (value, cluster_id) with a
  cluster-level downsample, which depends on stable cluster addresses; tpuf
  itself calls the address-coupling a write-amplification problem and is moving
  to a non-ANN primary key (tpuf storage v3).
- FTS: tpuf moved postings off cluster boundaries to ~256-posting blocks
  (128-512) for 10x smaller indexes.
