# Logging

- Every new path logs enough to audit and debug a query: structured `key=value` fields in the
  same style as the `search timing:` line (`crates/kosha-server/src/main.rs`).
- Optional fields are appended only when the path ran, so existing lines stay byte-identical.
- Warnings name the namespace, segment, field and the fallback taken (`WARN: vector tree: ...`).
- New counters go to Prometheus in the `docs/metrics.md` style.
