# Stack: crates, dependencies, on-disk formats

Local doc. Versions are the ones resolved in `Cargo.lock` at main a4ddac80 (workspace 0.7.0,
edition 2021, toolchain `stable` = rustc 1.100.1 in the dev container; the repo `Dockerfile`
builds with 1.97.1).

## Workspace crates (dependency direction is downward only)

| crate | why it exists | depends on | what breaks if it changes |
|---|---|---|---|
| `kosha-vector-spfresh` | SPANN/SPFresh index core: `ClusterIndex`, LIRE ops, flush build, RaBitQ, `hierarchy.rs` (namespace tree), orthant directory | `serde` only | segment builds (flush, compaction) and every kNN plan; must stay I/O-free so it can be reused by tools and tests |
| `kosha-core` | shared types: `Manifest`, `Footer`, `VectorFieldMeta`, queries, schema | serde, roaring, regex, jiff | every crate; footer/manifest JSON is persisted, fields must be additive with `serde(default)` |
| `kosha-segment` | segment files: writer, reader, vector index format, tree codecs (`vector_tree.rs`) | core, spfresh, zstd, roaring, crc32fast, bytemuck, rayon | on-disk compatibility of every segment |
| `kosha-query` | search planner and execution (BM25, kNN, hybrid) | core, segment, rayon, rustc-hash | search results and latency |
| `kosha-write` | WAL, buffers, flush, compaction | core, segment, crc32c, zstd, uuid, fail | durability, segment layout, manifest publishes |
| `kosha-control` | manifest store (Postgres CAS), API keys | sqlx 0.8.6, argon2 =0.5.3 | manifest consistency |
| `kosha-cache` | NVMe cache accounting | core | cache eviction |
| `kosha-server` | HTTP/gRPC, S3 storage, hydration, metrics, `search timing:` log | everything above, tokio 1.53, aws-sdk-s3 1.138.1, hyper (pinned =1.10.1 direct), prometheus-client 0.26 | the service |
| `kosha-opensearch`, `kosha-grep`, `kosha-cli`, `kosha-build-segments` | API compat, grep, CLI, offline builds | - | not touched here |

## Third-party dependencies that matter for the vector path

| dep | version | used for | risk on change |
|---|---|---|---|
| serde / serde_json | 1.0.229 / 1 | footer, manifest, namespace centroid JSON | field defaults keep old JSON readable |
| rayon | 1.12.0 | parallel segment planning, posting scans | thread pool sizing affects latency numbers |
| bytemuck | 1.25.2 | f32 posting bytes scored in place without `unsafe` (#435) | read path speed |
| crc32fast | 1.5.0 | footer CRCs, `vector.tree` trailing CRC32 | tree decode refuses mismatches |
| zstd | 0.13.3 | doc store, inverted index compression | not on the vector path |
| roaring | 0.11.5 | doc sets, filter bitmaps | filtered kNN |
| instant-distance | 0.6.1 | legacy HNSW build (bench comparison only) | none for the new path |
| criterion (dev) | 0.5.1 | `benches/build_query_cost.rs` | bench only |

No dependency was added for this work.

## On-disk formats touched or added

Segment vector index (unchanged, `crates/kosha-segment/src/lib.rs` ~2620-2690):
`vector.idx` magic `KVE2`, `vector.offsets` magic `KVOF`, header versions
1 flat f32, 2 unit-norm, 3 radius-aware, 4 i8, 5 RaBitQ, 6/7/8 quantile radii for f32/i8/RaBitQ.
Writers pick the version from `KOSHA_VECTOR_WRITE_VERSION` and quantization.

Added (additive, own magic and version, old readers never open them):

| file | magic / version | content | written by |
|---|---|---|---|
| `vector.leaves` (`vector.<slot>.leaves`) | `KVLF` / 1 | `tree_version:u64, count:u32, leaf_id:u32 x count` (one per posting, `vector.offsets` order) | any writer with a tree plan |
| `vector.tree` (`vector.<slot>.tree`) | `KVT1` / 1 | full `TreeParts`: version, dim, fanout, beam, next_leaf, leaf ids/parents/centroids, upper levels (parent, centroids, children), forward table, CRC32 | compaction outputs (and the bootstrap) only |

Footer (`VectorFieldMeta`, kosha-core): two optional fields, omitted when unused so existing
footers stay byte-identical: `tree_version: Option<u64>` (the column has a leaves sidecar),
`tree_object: bool` (the segment carries `vector.tree`). Older binaries ignore unknown footer
fields (no `deny_unknown_fields` on `Footer`/`VectorFieldMeta`), and read the column as an
ordinary clustered index: aligned postings are valid `vector.idx`/`vector.offsets` entries
whose centroids happen to be the leaf centroids.

Manifest: unchanged. The current tree is derived (highest `tree_version` among listed
segments with `tree_object`), so no manifest field and no change to the 120+ `Manifest`
struct literals in the workspace.

## Compatibility rules

- A reader that does not know `KVLF`/`KVT1` never opens them (it has no reason to).
- A reader that knows them but finds a missing/corrupt/mismatched sidecar logs a WARN and
  reads the column unaligned (`SegmentReader::vector_posting_leaves` returns `None`).
- `vector.tree` decode checks magic, format, CRC, sizes and structural consistency
  (`VectorTree::from_parts`); any failure is an error, never a panic.
- Bumping `KVT1`/`KVLF` format requires a decoder for format 1 to stay.
