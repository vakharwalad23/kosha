# Modular code

- Client-facing APIs (HTTP, gRPC, Python and Rust clients, on-disk formats) change only by
  addition: new optional fields, new files with their own magic + version.
- Internals stay behind crate boundaries; prefer `pub(crate)`.
- `kosha-vector-spfresh` has no I/O and no workspace dependencies. Codecs and file I/O live in
  `kosha-segment`.
- Every experiment sits behind a flag that defaults off (`KOSHA_*`, documented in
  `docs/configuration.md`).
