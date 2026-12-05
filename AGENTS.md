# AGENTS.md

Local agent guide for this fork of kosha (Rust search engine: S3 source of truth, NVMe cache,
disposable compute; BM25, kNN, hybrid behind an Elasticsearch-shaped API). Local only: never
commit this file, `CLAUDE.md` or `.claude/` to feature branches (hidden via
`.git/info/exclude`). A copy lives on the fork's orphan branch `workflow-notes`.

## Restore in a fresh clone

```sh
git fetch origin workflow-notes
git restore --source=FETCH_HEAD --worktree -- .claude AGENTS.md CLAUDE.md
printf '.claude/\nAGENTS.md\nCLAUDE.md\n' >> .git/info/exclude
```

To update the copy: commit the changed files on `workflow-notes` only (never on a feature
branch) and push that branch.

## Rules

Read `.claude/rules/*.md` before writing code, commits or docs. Highlights: ASCII only;
conventional commits with no attribution; explicit `git add <paths>`; every change behind a
flag that defaults off; `kosha-vector-spfresh` stays I/O-free; no `unsafe`.

## Repo map

- `crates/kosha-vector-spfresh`: SPANN/SPFresh postings + LIRE (`ops/`), flush build
  (`build.rs`, `kmeans.rs`), RaBitQ (`rabitq.rs`), namespace vector tree (`hierarchy.rs`).
  No I/O. Benches: `tests/hierarchy_bench.rs` (ignored), `benches/`.
- `crates/kosha-segment`: segment files. Vector index `vector.idx`/`vector.offsets` (format
  versions in `lib.rs` ~2620-2690); tree codecs `src/vector_tree.rs` (`vector.tree` KVT1,
  `vector.leaves` KVLF); `SegmentWriter::with_vector_tree`.
- `crates/kosha-query`: search planner; kNN plan `Searcher::knn_plan`, tree routing
  `Searcher::knn_tree_route`, global budget `effective_knn_budget`.
- `crates/kosha-write`: WAL, flush, compaction (`Indexer`; tree plans in
  `vector_tree_plans` / `compaction_tree_plans`).
- `crates/kosha-core`: `Manifest`, `Footer`, `VectorFieldMeta` (`tree_version`, `tree_object`).
- `crates/kosha-server`: HTTP/gRPC, S3 storage, `search timing:` log line.
- `DESIGN.md`: sections 6.2 (segment), 7 (write/compaction), 8 (read), 9 (cache).
- `scripts/bench/prep_dbpedia.py`: dbpedia-openai parquet -> base.f32/queries.f32/gt100.u32.

## Everything runs in Docker

Nothing but `git` and `docker` on the host. Wrapper: `.claude/docker/dc` (compose with
`docker-compose.yml` + `.claude/docker/compose.dev.yml`, profile `dev`).

Services: `dev` (cpus 4-6, builds/tests), `bench` (cpus 0-3, 7g), `bench2` (cpus 7-10, 6g),
`prep` (writable `/data`). Mounts: repo `/work`, data `~/kosha-bench/data` -> `/data` (ro),
results `~/kosha-bench/results` -> `/results`. Named volumes for `/cargo` and `/target`.
Toolchain pinned by `RUSTUP_TOOLCHAIN=1.100.1` (matches `stable`).

```sh
.claude/docker/dc build dev
.claude/docker/dc run --rm dev cargo fmt --all
.claude/docker/dc run --rm dev cargo clippy --all-targets --all-features -- -D warnings
.claude/docker/dc run --rm dev cargo test --release -p kosha-vector-spfresh
.claude/docker/dc run --rm dev cargo test --release -p kosha-segment --test vector_tree
.claude/docker/dc run --rm dev cargo test --release -p kosha-query --test vector_tree_routing
# data (writes ~/kosha-bench/data)
.claude/docker/dc run --rm prep python3 scripts/bench/prep_dbpedia.py --shards 6 \
  --base 200000 --queries 1000 --raw /data/raw --out /data/dbpedia-200k
# benches (one at a time; the VM has 8.8 GB, two 200k runs OOM)
.claude/docker/dc run --rm -e KOSHA_BENCH_DBPEDIA=/data/dbpedia-200k \
  -e KOSHA_BENCH_OUT=/results/200k bench2 cargo test --release -p kosha-vector-spfresh \
  --test hierarchy_bench <fragmentation|churn_stationary|churn_drift|routing|rabitq|filtering|cold_path_model> \
  -- --ignored --nocapture --test-threads 1
# MinIO / Postgres for cold-path runs
docker compose up -d minio createbuckets postgres
```

## Flags added here (all default off)

- `KOSHA_VECTOR_TREE=1`: flush assigns to tree leaves; compaction merges by leaf, bootstraps
  the tree (output >= 50% of namespace docs), LIRE-rebalances on major compactions.
- `KOSHA_KNN_TREE_ROUTING=1`: kNN routes through the tree when every probed segment is aligned.

## Status

Branch `feat/tpuf-vector-architecture` (7 commits on `dev`), PR
https://github.com/vakharwalad23/kosha/pull/1 into `dev` on the fork. Raw bench outputs and
the dbpedia data were deleted on 2026-12-06; every number is in the experiment log (E0-E8) of
`.claude/docs/architecture.md` and in the PR. Regenerate data with the `prep` command above.
Local server for cold-path runs: `server` service in `.claude/docker/compose.dev.yml`
(binary from `/target/release/kosha-server`, build with `--features migrate`), recreate with
`KOSHA_VECTOR_TREE=0|1 KOSHA_KNN_TREE_ROUTING=0|1 .claude/docker/up-server`.
Cold loop: `.claude/docker/cold-loop <out> <tag> <ns>...` (recreates the server per query).
Known pre-existing failures on main: `kosha-server` test
`a_knn_search_that_loses_a_segment_to_an_error_is_a_503`, `churn_stability` gate.

## Research docs (local)

`.claude/docs/architecture.md` (tpuf vs kosha, gap table, design, experiment log),
`stack.md` (crates, deps, format versions), `connections.md` (writer/indexer/query/manifest
data flow, version skew), `observability.md` (log fields, debugging recall/latency).
Raw source notes (tpuf docs/blog, papers; STATED vs DERIVED): `.claude/research/sources.md`.

## Constraints

- Apache-2.0 upstream; contributions are PRs to `dev` on the fork only.
- On-disk changes: new files with magic + version; old readers ignore them.
- Acceptance: recall@10 within 0.5 pt of baseline at same or lower cost; no BM25 regression.
