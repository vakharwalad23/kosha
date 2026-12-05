# Clean code

- No dead code, no junk files, no leftover debug prints or commented-out blocks.
- Shortest working diff; reuse existing helpers before adding new ones.
- No new dependency for what a few lines can do.
- Benches and experiment harnesses live under `tests/*_bench.rs` (ignored) or `benches/`.
