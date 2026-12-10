# PocketQuant2

- Rules and gotchas: start at `instructions/index.md`.
- `graphify-out/` is a knowledge graph of this repo. Read `graphify-out/GRAPH_REPORT.md` for the map, or run
  `graphify query "<question>"`, `graphify path "A" "B"`, `graphify explain "Name"`.
- After code changes: `graphify update .` (no tokens). After doc changes: `/graphify . --update`.
- Open bugs: `research/codex_review_2026-12-10.md`; its framework findings are fixed (`tests/test_framework_fixes.py`).
- `live/` is a framework only. Don't deploy it unless asked.
