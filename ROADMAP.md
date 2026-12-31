# Model improvement roadmap

Companion to [`EXPERIMENTS.md`](EXPERIMENTS.md) (the ledger of what was tried and
measured). This is the forward-looking list: validation gaps, new feature
avenues, and the honest priors for each, written after the first 13 experiments.

**Guiding finding from the ledger:** context features (opponent FPA — tested 3
ways, pbp scheme splits, volatility) all failed because single-game fantasy
variance dwarfs their signal, and a player's own recent usage already carries
the predictable part. New features can only win through two channels:
**(a) moving expected volume/opportunity** (the stable component), or
**(b) informing players the rolling features can't see** (rookies, role
changes, low-sample). Rank everything against that lens.

## Validation gaps (run these regardless)

1. **Skill-over-naive margin** — DONE (points: EXPERIMENTS.md roadmap item 1;
   yards and catches: 2026-12-30). Was: we've never measured MAE for "predict the
   rolling average" or "predict season average." That number is the honest
   denominator for every accuracy claim. Cheapest, most important test.
2. **External benchmark** — DONE 2026-12-31: FantasyPros' consensus orders players
   better than the 2026 published board (.410 against .365), mostly at RB, on role
   changes. See EXPERIMENTS.md; `experiments/external_consensus.py` reruns it.
3. **GBDT baseline** — DONE, 4.240 against the ensemble's 4.201. Was: LightGBM/XGBoost on the same features. Tabular data this
   size usually favors GBDTs; if one hits ≤4.17 it's a better production model
   (seconds to train, no TF in the job image) and gives feature importances.
4. ~~**Multi-seed + seed-ensembling**~~ — DONE, and **shipped 2026-08-05**:
   single seed 4.237 ± 0.052, 5-seed ensemble 4.201. `train_ensemble` is the
   default everywhere (`config.DEFAULT_N_SEEDS`, CLI `--seeds`).
5. **Per-position models** — DONE, QB tied and the rest lost. Was: QB (MAE ~7, corr ~0.4) is the weak spot with
   distinct dynamics; a dedicated QB model is the plausible first split.
6. ~~**Prospective accuracy tracking**~~ — BUILT 2026-08-05 in NFL-API:
   `scripts.score_projections` (daily cron) scores each week's stored
   projections against actuals into the frozen `projection_accuracy` table and
   `GET /projections/accuracy` reports MAE / bias / correlation / band
   coverage, split by position and week, **against the naive trailing-5
   baseline** so the skill-over-naive margin (gap 1) accrues prospectively too.
   Rows are never rewritten and projections computed after kickoff are refused,
   so the record stays honest. Nothing to read until 2026 wk1 games are played.
7. ~~**Quantile floor calibration**~~ — CLOSED 2026-08-09, and not the way this
   entry assumed. The band now ships at 5/95 nominal, giving an honest 80.3%
   interval with a calibrated ceiling (0.903). The FLOOR is not fixable: 19.1%
   of player-weeks score zero or less and predictions clip at 0, so no
   non-negative floor can cover better than ~0.19 — the measured 0.196 is at
   that bound. Read it as a ~20th percentile. Stop treating it as a defect.

## New features, ranked

### Tier 1 — strong mechanism, free data, untested

- **Vegas lines** (`spread_line`, `total_line` are already in
  `nflreadpy.load_schedules()`). Implied team total is the market's aggregate
  of everything — injuries, matchup, weather, pace — and directly moves the
  expected scoring environment. Highest-expected-value untested feature.
- **xFP (expected fantasy points from opportunity)** via pbp: value each
  target by depth/field position, each carry by down-distance/goal-line.
  Rolling xFP is more stable than rolling actual FP. Companion: **TD luck**
  (actual − expected TDs, trailing) as a regression-candidate signal.
  `nfl_projections/pbp.py` already parses the raw inputs.
- **Role-change volume transfer (the Rico Dowdle fix)** — the worst backtest
  misses were all role changes. When injuries/depth charts elevate a player,
  build his feature row from team-position volume, not just his own thin
  history. Targets tail errors specifically.

### Tier 2 — coaching & player grades (real mechanisms, honest caveats)

- **Coaching features**: pace (plays/game), pass rate over expected
  (`pass_oe`, already in pbp.py), red-zone pass rate, and **regime-change
  flags** (new HC/play-caller, midseason firing). Legitimate channel — the
  coach sets *own-team volume* — but in stable weeks rolling usage already
  reflects it. Hypothesis to test: helps mainly at regime boundaries; measure
  MAE on regime-change weeks separately and gate the feature there if so.
- **Player grades** (NFL-API `EnhancedNFLPlayerGrader` /
  `player_season_analytics`): if derived from the same box scores, mostly
  redundant for veterans — but valuable as a **prior for low-information
  players** (rookies, elevated backups with 1–2 games), blended by games
  played. Genuinely new info in this space (PFF, routes run, YPRR) is paid;
  per-route receiving data would be the one paid source worth considering.

### Tier 3 — cheap adds, modest expectations

- Schedule spots: days rest, Thursday flag, post-bye, travel (from schedules).
- Weather/venue: `roof`, `temp`, `wind` (in schedules); wind >15mph suppresses
  passing. Vegas totals already price most of this in.
- Home/away alone, promoted out of the failed matchup bundle.

## Recommended order

1. Naive baseline + GBDT + multi-seed (one session; establishes the floor and
   maybe a better production model).
2. Vegas lines + schedule spots (data already loaded).
3. xFP / TD-luck rolling features.
4. Prospective accuracy tracking in NFL-API.
5. Role-change volume transfer.
6. Coaching regime features, then player-grade priors — tested against the
   regime/low-sample hypotheses so we learn *where* they help.

Same discipline as always: standard 2025 backtest, log in EXPERIMENTS.md,
revert what loses.
