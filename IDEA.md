---
status: active
progress: 100
---

# NFL Projections

<!--
IdeaBRD parses this file. It is the source of truth for this idea's tile:
the app re-reads it on every open and commits its own edits back here, so
the shape below matters more than it looks. Anything the parser
(backend/app/ideafile.py) can't read is dropped silently.

  frontmatter  status: one of idea, active, paused, done. progress: 0-100.
               Any other key is ignored.
  # heading    The idea title (first H1).
  prose        Everything outside the Todos section becomes the tile's
               notes, shown on the board — so keep it short. Documentation
               written here is published, not filed away.
  ## Todos     That heading exactly (or "## To-Dos"); "## ToDo", "## TODO"
               and "## Tasks" do not match and the whole list is lost.
               Inside it, only "- [ ] open" / "- [x] done" lines survive:
               sub-headings and blank-line grouping are discarded, and a
               wrapped item is cut at the line break, so keep each to-do on
               one line. The next "## " heading ends the list.
  (#12)        A to-do ending in an issue reference is backed by that issue
               in this repo. The issue wins: its title becomes the to-do's
               text and its open/closed state the checkbox, both here and on
               the board. Ticking the box in the app closes the issue.

Working in this repo? This file is the to-do list — use it rather than
starting a parallel one. Tick items off as you finish them, add new ones as
you find them, and keep status/progress honest: a TODO.md, a plan in a chat
window or a checklist in a commit message is invisible to everyone reading
the board. For work worth assigning, discussing, or writing up at length,
open a real issue and append its "(#12)" to the line — the item is then
tracked by number instead of text, and the issue holds the detail this file
has no room for (prose here is published to the board, not filed away).

To-dos without an issue are matched to the board by exact text, so rewording
one replaces it rather than editing it in place — expect a checked item to
come back unchecked if you reword it. Issue-backed to-dos are matched by
number instead, so keep the "(#12)" and reword freely; drop the reference and
the item becomes an ordinary to-do again (the issue itself is left alone).

HTML comments are stripped on read, so this block never reaches the board.
-->

The projection engine: a seed-ensembled neural network that projects next-week player stats and FanDuel points, with a floor/median/ceiling band from a quantile model, depth-chart roles and nflverse injury reports. It also turns projections into DFS player pools and lineups. One package, nfl_projections/, installed by NFL-API.

Every experiment and its measured effect is logged in EXPERIMENTS.md; ROADMAP.md holds what to try next. The lesson so far: context features lose to a player's own recent usage, so new features have to move expected volume or see players the rolling stats can't.

## Todos

- [x] Measure skill over the naive trailing-average baseline offline
- [x] Benchmark against external FantasyPros-style projections
- [x] Blend yards and catches with a fading average instead of the last five games: better in all 5 backtest seasons and in 2026 (EXPERIMENTS.md)
- [x] Try a LightGBM/XGBoost baseline on the same features
- [x] Split out a dedicated QB model
- [x] Decide whether FantasyPros' consensus may feed the projections: it orders players better than we do, most of all running backs (EXPERIMENTS.md)
- [x] Rate running backs faster when their role changes, the biggest gap to the experts
- [x] Quarterbacks who just took the job are no longer projected off their bench games
- [x] Outlier check against an expert projection file, with the likely reason for each gap (scripts/outliers.py)
- [x] Test mixing public usage into the wide receiver projections, the best remaining lead (EXPERIMENTS.md)
- [x] Teach the test replica the two new steps (new starting quarterbacks, top receivers) so its self-check passes again
