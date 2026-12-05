# Docs

- Upstream-facing findings go only into files upstream already tracks: the crate README,
  `docs/configuration.md`, `docs/benchmarks.md`, `docs/metrics.md`.
- Every new flag is documented in `docs/configuration.md` with default and effect.
- Local research lives in `.claude/docs/` (exactly four files): architecture.md, stack.md,
  connections.md, observability.md. Never referenced from tracked files.
- Record container CPU/memory limits and arch with every benchmark number.
