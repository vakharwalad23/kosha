# Type and concurrency safety

- `unsafe_code` is forbidden workspace-wide; no exceptions.
- No data races: prefer channels and scoped ownership (`std::thread::scope`) over shared
  mutable state.
- Document every lock's scope in a comment at the field: what it guards, what is never done
  while holding it (I/O, decoding).
- Parse untrusted bytes with bounds checks; corrupt input returns an error, never panics.
