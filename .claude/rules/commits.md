# Commits and PRs

- Conventional Commits: `type(scope): subject`, imperative, lowercase start, no period,
  <= 72 chars. Types: feat, fix, docs, style, refactor, perf, test, build, ci, chore, revert.
- Small commits: one logical change each (`feat(vector): ...`, `perf(knn): ...`, `test(...)`).
- No co-author trailers, no tool attribution, no mention of chat, sessions, agents or local files.
- Never commit `.claude/`, `AGENTS.md`, `CLAUDE.md` to feature branches (they live only on
  the orphan `workflow-notes` branch). Never `git add -A`, `git add .`,
  `git commit -a`. Stage explicit paths; run `git diff --cached --name-only` before every commit.
- Before every push: `git log origin/dev..HEAD --name-only` must not list the local files.
- Before every commit (in the dev container): `cargo fmt`, `cargo clippy --all-targets
  --all-features -- -D warnings`, `cargo test` for touched crates.
- Branches: feature -> dev -> main. PRs go to `dev` on the fork, never upstream.
- PR body: Summary, Changes, Testing, linked issues. Nothing else.
