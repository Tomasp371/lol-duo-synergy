# Picks-only forecasts · M0 through M2

**M2 ranked first on 20,000 games.** It correctly predicted 11,029 winners, 343 more than the historical side baseline. The clearest evidence for patch weighting is the improvement in probability forecasts. The gain in winner accuracy over M1 is less certain.

The models predict a Blue win using the two sets of picks. No team rating, player, role, ban, draft order, current-game statistic or market price enters the predictors. Each row is a game. All four comparisons below use the same test rows.

## Test results

| Model | Winner accuracy | Correct | Log loss ↓ | Brier score ↓ |
| --- | ---: | ---: | ---: | ---: |
| M0 · historical Blue win rate | 53.430% | 10,686 | 0.690806 | 0.248830 |
| M1 · individual champions | 54.535% | 10,907 | 0.687206 | 0.247042 |
| M2 · patch-weighted champions | **55.145%** | **11,029** | **0.685176** | **0.246039** |
| Check · patch-weighted Blue win rate | 53.430% | 10,686 | 0.690877 | 0.248865 |

Accuracy picks Blue at a probability of 50% or above. M0 favored Blue every week. Log loss penalizes confident errors. The Brier score is the mean squared probability error. Weighting side alone did not improve either score.

| Test slice | Games | M0 accuracy | M1 accuracy | M2 accuracy | M2 log loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2025 | 10,034 | 53.31% | 53.79% | 54.31% | 0.686671 |
| 2026 through Dec 6 | 9,966 | 53.55% | 55.29% | 55.99% | 0.683671 |
| Tier 1 across both years | 4,343 | 53.93% | 54.11% | 55.05% | 0.683970 |

Tier 1 uses the repository's existing league filter on predictions from the all-league models. This slice overlaps the year rows. M2 had lower log loss than M1 on 29 of 45 observed patch labels. Patch samples differ in size.

### How much confidence to place in the difference

- Versus M0, M2 reduced mean log loss by 0.00563 (95% interval 0.00422 to 0.00694) and improved accuracy by 1.715 percentage points (1.05 to 2.40).
- Versus M1, M2 reduced mean log loss by 0.00203 (0.00083 to 0.00322). Accuracy rose by 0.610 percentage points (−0.005 to 1.228). The latter interval includes zero.
- In 1,688 games where M2 put Blue between 60% and 65%, it averaged 61.79% and Blue won 62.56%. Only 149 games received Blue probabilities of 65% or higher. Treat the tails cautiously.

Intervals resample 9,313 inferred series groups 2,000 times with replacement, pairing models on every game. The [comparison table](comparisons.csv) also resamples 99 forecast weeks. The estimates describe this historical replay. They do not capture all dependence between teams and patches, or uncertainty from choosing the model family.

## Try a draft

Use Python 3.11 or 3.12 and run from the repository root on the forecasting branch.

```bash
python -m pip install -r requirements-forecast.txt
python predict_draft.py --blue Gnar Vi Ahri Lucian Nami --red Ornn Wukong Azir Jinx Lulu
```

The included [refit](refit.json) uses all eligible games through December 6, 2026, for new predictions. Historical evaluation always used earlier data. Names are case-insensitive. Quote names containing spaces. The scorer rejects unknown names to help catch typos. In historical testing, a previously unseen pick receives zero individual effect and a flag. This happened in 61 test games.

## Reproduce the replay

Place one annual Oracle's Elixir export per year from 2014 through 2026 in `data/`. [Source links and data instructions](../../README.md#quick-start--reproduction) are in the original analyzer. The [run manifest](run.json) includes source filenames, content hashes and package versions. Do not also include the smaller 9,951-game reconstruction. Duplicate game identifiers across files cause the run to stop.

```bash
python run_forecast.py --input data/*_LoL_esports_match_data_from_OraclesElixir.csv \
  --validation-start 2022-01-01 --test-start 2025-01-01 --jobs 4 --output runs/first
python -m pytest -q
```

Choose a new output folder for each run. Use one job if memory is limited. The run writes a per-game predictions table with patch labels as text, picks, winners, forecast cutoffs and training counts, plus exclusions, validation grid, diagnostics and final fitted parameters. Read patch labels as text to preserve versions such as `16.10`.

## Data and evaluation rules

1. Read patches as strings. Reuse the existing row cleaner, then require ten distinct champion picks, one player per side and role, two team names, consistent dates, league, duration and patch, and complementary results. Of 103,186 games, 102,431 qualified. The first exclusion reason was missing or invalid patch for 703, repeated picks for 36, team identification for 13, inconsistent outcomes for two and incomplete or invalid rows for one. Mirror-pick formats are outside this experiment.
2. Infer a series from a league and unordered team names with no gap over 36 hours between meetings. This can group nearby rematches or miss delayed games. Assign the entire group to its first day's forecast week. Require the group's last game to fall before the day preceding a training cutoff. Treat source dates as Coordinated Universal Time.
3. Start with 2014–2021 history. Tune on 33,782 games from 149 weekly windows in 2022–2024. Pick the lowest pooled log loss on the [validation grid](validation.csv). Keep these settings fixed for 2025–2026. Refit every week using earlier eligible outcomes, including completed weeks in the test era. Predictions for each week are made before incorporating that week's results.
4. M1 and M2 use ridge-regularized logistic regression with an intercept. Each champion contributes +1 on Blue, −1 on Red or 0 when absent. The vocabulary comes from each training window. Both selected inverse penalty strength `C = 0.01` from 0.0001, 0.001, 0.01, 0.1 and 1. M2 multiplies each historical loss by `2 ** (-patch_age / half_life)`. The winning half-life was eight patches among two, four and eight. Age counts minor version steps relative to the newest training patch, with one step between observed seasons. Unnormalized weights also reduce the effective sample size relative to the penalty.
5. Analyze the [overall scores](metrics.csv), [calibration](calibration.csv), [years](by_year.csv), [patches](by_patch.csv) and [Tier 1](tier1.csv). No interaction terms have been fitted. Strong teams may prefer specific champions. The results show predictive information in picks and cannot isolate causal synergy. Reserve new data for independent confirmation of future models chosen after inspecting this replay.
