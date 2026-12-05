# Connections: writer, indexer, query node, manifest, segments, tree

Local doc. How the pieces talk, what bytes move between them, and how tree versions stay
consistent. Code pointers at the feature branch `feat/tpuf-vector-architecture`.

## Components

- **Writer / indexer** (`kosha-write::Indexer`, run by `kosha-server` in `standalone`,
  `ingest` or `indexer` roles): WAL append, in-memory buffer, flush, compaction. At most one
  compaction in flight per namespace (`NamespaceHandle::compact`, `kosha-write/src/lib.rs:538`).
- **Manifest store** (`kosha-control`, Postgres CAS): one row per namespace, `Manifest` JSON
  (`kosha-core/src/lib.rs`, struct `Manifest`). Publishes are compare-and-swap on version.
- **Object store** (S3 / RustFS `minio` service): segment directories under the namespace
  prefix, WAL objects (`_wal/...`), namespace centroid snapshot.
- **Query node** (`kosha-query::Searcher` inside `kosha-server`): holds a cached manifest,
  hydrates segment files from S3 into the NVMe cache on demand, plans and runs searches.

## What a segment holds (vector part)

Per vector column at slot `n` (slot 0 drops the `.n`):

| file | always | content |
|---|---|---|
| `vector.n.idx` | yes | posting entries `[doc_seq][f32 x dim]` (or i8 / RaBitQ codes) |
| `vector.n.offsets` | yes (v2+) | per posting: centroid, byte range, radius (and quantiles) |
| `vector.n.leaves` | tree-aligned columns | `KVLF`: tree version + one leaf id per posting |
| `vector.n.tree` | compaction outputs with a tree plan | `KVT1`: the whole namespace tree at `tree_version` |
| `doc_vectors.bin` | when vectors are stored there | exact f32 vectors for rescoring |

`footer.json` lists the column in `vector_fields` with `tree_version` / `tree_object`, which is
what makes the new files part of the segment's file set: `vector_index_files` (upload, GC,
warm runs), `knn_vector_files` (query hydration; leaves and tree optional) and
`vector_files_present` all read them from the footer.

## Flows

### Flush (writer)

1. Phase 1 under the namespace state lock: snapshot the buffer, reserve segment ids.
2. `Indexer::vector_tree_plans` (state unlocked): clone the manifest, find every field with a
   tree (`vector_tree::tree_fields`), decode the current tree once per version
   (`VectorTreeCache`).
3. `SegmentWriter::with_vector_tree(field, {tree, rebalance: false})`: at finalize the column
   is not clustered; `VectorTree::assign_postings` routes every vector to a leaf (beam with
   `min_beam`), postings are centred on leaf centroids, and `vector.leaves` is written at the
   tree's version. No `vector.tree` is written.
4. Publish adds the segment to the manifest (CAS). The tree reference does not change.

The `delete_by_query` flush path (`flush_namespace_in`) writes unaligned segments; their
vectors are re-keyed at the next compaction.

### Compaction (indexer)

1. Plan under the state lock; clone the manifest when `KOSHA_VECTOR_TREE` is on.
2. `Indexer::compaction_tree_plans`: every field with a tree gets `{tree, rebalance: major}`
   where `major` = inputs hold >= 50% of the namespace's documents. A major compaction also
   bootstraps (`tree: None`) any input vector field without a tree.
3. Seeds: `seed_merged_vector_index` hands each input posting to the writer with its leaf id
   from that input's `vector.leaves` (aligned inputs are seeded whatever their size).
4. Finalize: `aligned_postings` groups members by the leaf they were stored under, assigns
   uncovered or unaligned vectors with the tree, and calls `hierarchy::compact_aligned`:
   resolve old leaf ids through the forward table, merge postings of the same leaf, and with
   `rebalance` run LIRE (Split > max, Merge < min, Reassign). Each Split/Merge retires leaf
   ids, adds forward entries, bumps the version and refreshes only the upper nodes above the
   changed leaves. Output: `vector.leaves` and `vector.tree` at the new version.
5. Publish (CAS, state lock): the output replaces its inputs. Guard: if the current tree
   version in the manifest is not the one this compaction started from, the output is dropped
   (WARN `vector tree: ... dropped`), as when an input disappeared.

### Query (query node)

1. Manifest (cached) -> segments to search.
2. `knn_plan` opens segments and counts centroids as today.
3. With `KOSHA_KNN_TREE_ROUTING` and an unrestricted, unquantized, finite query:
   `knn_tree_route` loads the current tree (`VectorTreeCache::current` -> holder segment's
   `vector.tree`, hydrated with the segment's kNN files), loads each probed segment's leaves
   (cached per segment id), checks `leaves.len() == postings`, builds `LeafRemap`s, routes
   `T = max(num_candidates, 5% of leaves)` leaves, and hands each segment
   `KnnSegmentRanking::from_candidates(postings for those leaves)`. The existing planned scan
   (`KnnProbeBudget::Planned`) reads them; rescoring and merging are unchanged.
4. Any probed segment unaligned or unresolvable -> the default global-budget planner for the
   whole query (no partial routing).

## Version skew: readers at tree version N, segments written at N+1

The design question asked before coding. Rules and why they hold:

1. **A new tree version is only ever created by a compaction, inside its own output segment,
   and becomes current only when the manifest listing that segment is published.** The
   current version is `max(tree_version of listed segments with tree_object)`, so the
   manifest CAS orders versions; there is no separate pointer to race.
2. **A segment at version N+1 can only be listed in a manifest whose current tree is >= N+1**:
   compaction outputs carry their own tree; flush segments are written at the version of the
   manifest they read and published into a manifest whose tree is the same or newer (newer
   only via a compaction, which never removes the tree it created).
3. **A reader holding manifest M sees only M's segments**, so it never meets N+1 segments
   while holding tree N from the same M. A reader with a stale cached tree but a newer
   manifest reloads: `VectorTreeCache` keys by `(namespace, field)` and compares the cached
   version with the manifest's current version.
4. **Older segments under a newer tree** resolve through the forward table: `resolve(leaf)`
   follows retired ids to current leaves; `LeafRemap` lists an old posting under every
   current leaf it maps to, so a query touching any successor reads it.
5. **Unknown leaf ids** (forward entry pruned, manifest rolled back, branch from an older
   namespace): `resolve` returns `None` -> that query falls back to the default planner. No
   wrong answers, only lost routing. Forward pruning (`VectorTree::prune_forward`) is not
   called yet; the table grows by one entry per split/merge until a full compaction.
6. **Two compactions racing** cannot both bump the tree: one compaction per namespace per
   writer, and the publish guard drops an output whose start version is no longer current.
7. **Reassign drift**: LIRE Reassign moves vectors between neighbouring leaves without
   retiring ids, so an old segment's posting L may hold a vector now nearer leaf J. It is
   still found when the beam reaches L (it usually does: L and J are neighbours). Measured in
   the churn/drift benches; a full compaction removes it.

## Bytes moved per operation

| operation | reads | writes |
|---|---|---|
| flush | tree (once per version per process, from local cache) | segment files + `vector.leaves` (4 B/posting + 20 B) |
| compaction | inputs' `vector.idx`/`offsets`/`leaves`, `doc_vectors.bin`; current tree | output segment + `vector.leaves` + `vector.tree` |
| query (tree route) | tree (cached), per segment `vector.leaves` (cached), chosen postings' byte ranges | - |

Tree size: `leaves * dim * 4` + upper levels (~1/fanout of that) + ids/parents/forward.
200k x 1536-d with ~64-vector leaves: ~3.1k leaves -> ~19 MB. 10M vectors: ~156k leaves ->
~0.96 GB f32 (a quantized centroid copy is the obvious next step; see architecture.md).
