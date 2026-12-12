# Player history, lineup ratings and data coverage

M10 picked 13,119 winners correctly across 20,000 organized games. That is 628 more than the previous team-and-picks model. The largest gain came from adding experience. **Rosters matter most when the team name tells you little about who is playing.** This is a historical association and the benchmark has been examined repeatedly.

[All models](organized/metrics.csv) · [Paired comparisons](organized/comparisons.csv) · [Subgroups](organized/slices.csv) · [Calibration](organized/calibration.csv) · [Earlier 2024 check](organized/development_check.csv) · [Coefficients](organized/parameters.json)

## Which games do we have?

The two sources have independent loaders, histories, fits and output files. No games or fitted ratings cross between them. The exports use the same 86 columns so the same analysis code can read each file separately.

| Source | Dates | Usable games | Forecasts | What it covers |
| --- | --- | ---: | ---: | --- |
| [Oracle’s Elixir](https://oracleselixir.com/tools/downloads) | Jan 14, 2014 – Dec 6, 2026 | 102,431 | 20,000 | Organized leagues and tournaments from major competitions to regional and developmental play |
| [GPTilt, 10K League of Legends Challenger Matches](https://huggingface.co/datasets/gptilt/lol-basic-matches-challenger-10k) | Feb 17 – May 16, 2025 | 9,896 | 9,042 | Nine server platforms, matches collected through Challenger accounts. Rank at match time and exact queue are unverified |

### Organized play

[Overall](scope.csv) · [By season](by_season.csv) · [By league](by_league.csv) · [By league and season](by_league_season.csv) · [165 raw fields by row type](fields.csv) · [Prior history per observation](replay_support.csv)

The full archive has 127 league and event labels, 283 patch labels, 173 champions and 11,058 usable player identifiers. The replay includes 54 competitions, 45 patch labels and 3,543 players. There are 4,343 games in the repository’s [Tier 1 grouping](../../src/clean.py), including major leagues and international events. The rest include regional leagues and development circuits. Examples across the replay include 1,479 Chinese League of Legends Pro League games, 1,057 League of Legends Champions Korea games, 1,033 Korean Challengers League games and 556 North American Challengers League games. The Korean Challengers League is organized play.

| Evidence available | Full archive | 2025–26 replay | What you can test |
| --- | ---: | ---: | --- |
| Both sides, ten unique champions and result | 102,431 | 20,000 | Champion strength, counters and combinations |
| All ten player identifiers usable | 98,812 | 18,876 | Player experience, substitutions and roster continuity |
| First-pick indicator on both sides, one affirmative | 83,436 | 19,929 | Side versus first selection |
| Team pick slots complete and consistent with player picks | 83,310 | 19,905 | Draft ordering after checking the format |
| All ten ban fields populated | 91,951 | 19,551 | Ban patterns within comparable formats |
| All ten gold differences recorded at minute 15 | 92,590 | 19,007 | Historical early leads or a separate 15-minute forecast |
| All ten gold differences recorded at minute 25 | 86,278 | 17,949 | Later game states, conditional on games lasting long enough |

Counts use the eligible games only. Source field tables count nonempty cells, including numeric zeros. They measure availability, not correctness. Match statistics, including gold, experience, farm, fights, vision and objectives, describe play after the draft. Only **older games’** 15-minute gold differences enter these pregame models. The exports lack a reliable clock for draft reveals, live odds, voice communication and scrim history. Final player–champion assignments may have been corrected after a game.

### How much history supports an individual matchup?

Count each prior appearance only when its entire series ended before the weekly embargo. Among 196,484 identified player appearances in the replay, the median was **209 previous games per player and eight on the chosen champion**. There were 26,165 appearances with no previous recorded game on that champion. Across fully identified teams, the median was 22 prior games per teammate pair and 11 for an exact five-player roster, ignoring positions.

Only 350 games had ten identified starters each with at least ten previous games on the champion. That makes a hard minimum expensive. M9 shrinks small samples toward zero instead. Names can change and a player’s first observed appearance may reflect the archive’s coverage.

## Model results for organized games

| Model | Change | Accuracy | Log loss |
| --- | --- | ---: | ---: |
| Team + M2 | Previous team Elo and champion benchmark | 62.455% | 0.644251 |
| M7 | Add player career experience | 64.595% | 0.627414 |
| M8 | Add recency-weighted team and player strengths, teammate and lineup history | 65.160% | 0.620071 |
| M9 | Add player–champion familiarity and adjusted past results | 65.240% | 0.619605 |
| M10 | Add a rating learned from prior 15-minute gold leads | **65.595%** | **0.616748** |
| M11 | Histogram gradient-boosted trees on M10’s inputs | 65.370% | 0.618154 |

Lower log loss is better. The weekly bootstrap interval for M10’s accuracy improvement over team + M2 is +2.45 to +3.86 percentage points. Resampling 9,313 inferred series gives +2.54 to +3.73. The matched M10 control without current picks scored 64.710%. Picks added 177 correct winners, with a weekly interval of +0.46 to +1.33 points. These are descriptive intervals from 2,000 paired resamples. They do not adjust for repeated model exploration.

| Subset | Games | Team + M2 | M10 |
| --- | ---: | ---: | ---: |
| 2025 | 10,034 | 62.02% | 64.93% |
| 2026 | 9,966 | 62.89% | 66.27% |
| At least one previously unseen five-player lineup | 5,270 | 61.54% | 67.31% |
| Ten starters with at least 30 prior games each | 11,552 | 62.31% | 63.75% |
| Tier 1 | 4,343 | 63.92% | 64.47% |

Tier 1 accuracy improved by 0.55 points, with a [series interval](organized/tier1_comparisons.csv) of −0.53 to +1.63 points. M10 improved log loss over the old benchmark, while M9 had slightly lower Tier 1 log loss than M10. For 3,908 games where M10 put Blue strictly between 45% and 55%, its accuracy was 53.40%. The overall rate describes a mixture of contests of very different difficulty.

### Estimation and checks

- The [original replay rules](../m0-m6/METHODS.md) apply. Weekly inputs use only series completed before a one-calendar-day gap. The models learn calibration coefficients on 2022–24 and freeze them before the 2025–26 replay. A second chronological comparison fits the earlier portion of development and scores 2024. The M2 settings had already been chosen using all development years.
- Missing or repeated player identifiers are masked. M7–M11 train their final predictors on complete lineups only and use the original team-and-picks forecast for the 1,124 incomplete games. The no-picks control uses the earlier team-only model in those cases. The matched baseline measures the effect of this change in training population.
- Experience, teammate games, five-player games and champion appearances use the difference between Blue and Red means of log(1 + prior count). The five-player identity ignores role order and organization name. Movement means a change from the last observed team name. Rebrands can look like transfers.
- Team and lineup form use separate regularized Bradley–Terry fits on up to 1,095 days, with a 180-day half-life. Team and player prior standard deviations are 0.45 and 0.25. The Gaussian ridge gold model uses the same design with the Blue team’s earlier gold lead divided by 2,000. Missing gold observations are left out of this fit.
- For specialist form a joint fit includes champion terms with prior standard deviation 0.10. Sum a player’s signed win residuals on each champion, weighted by recency, then divide by weighted exposure plus ten. The side gap is multiplied by ten. A negative control replaces own champion familiarity with previous appearances on the opposing champion in the same position. A second draft-only comparison keeps only champion coefficients from a joint patch-weighted fit.
- M7–M10 use logistic calibration. M11 uses the same ten inputs as M10 with 120 boosting iterations, seven leaves, a learning rate of 0.06 and no random validation split. This fixed configuration trailed M10 in log loss. Its result says little about other possible tree settings.

## Challenger-sourced games, separate analysis

The [source documentation](https://huggingface.co/datasets/gptilt/lol-basic-matches-challenger-10k#dataset-creation) describes sampling through Challenger accounts and warns of mixed ranks. These files contain no rank-at-match field or queue identifier. A game is never labeled as ten Challengers or verified Grandmaster play. Selection through the ladder can bias historical comparisons. Use these games to investigate patterns within the sample.

The configured regional splits contained 10,002 unique games. We excluded 94 marked early endings, 11 additional games under five minutes and one incomplete role assignment. There are 2,480 Korean server games, 1,409 Europe West and 1,282 North American, plus six other platforms. The data cover eight patch labels (15.03–15.10) with gaps in time. The first 854 games serve as initial history. Seven nonempty weekly windows starting March 24 scored 9,042 games. Each game has its own series key.

M0–M6 use the same fixed settings as the earlier experiments and independent ranked-only fits. M4 had the highest accuracy at 52.80%, versus 52.00% for the side baseline. M6 had the lowest log loss at 0.692162, a very small gain over 0.692484. Six of seven weeks had a global split R-hat above 1.01, so treat Bayesian intervals as approximate. The cohorts differ in match selection, time span, training volume and team structure. Comparing these percentages directly cannot establish whether solo-queue knowledge transfers to pro play.

[Sample and file hashes](challenger/run.json) · [Model scores](challenger/metrics.csv) · [Calibration](challenger/calibration.csv) · [Diagnostics](challenger/diagnostics.csv)

### Reading the two exports

Read `patch` and `gameid` as text to preserve `15.10`. Each row represents one game. Filter `sample` to `replay` for scored rows. `winner` and `blue_win` store actual outcomes. M0–M11 are Blue win probabilities with matching winner columns. M6 bounds are 95% credible intervals. Blank fields indicate unavailable inputs or unavailable forecasts. The Challenger file omits team ratings, player-history models and verified rank data. Organized records omit server fields. Forecasts involving player assignments are retrospective unless those assignments are confirmed at prediction time.

## Reproduce the study

Use the [environment and raw files for M0–M6](../m0-m6/METHODS.md). For the separate GPTilt sample, install PyArrow to read Parquet. From the [published files](https://huggingface.co/datasets/gptilt/lol-basic-matches-challenger-10k/tree/main) place only `region_americas-00000.parquet`, `region_asia-00000.parquet` and `region_europe-00000.parquet` under each of `data/gptilt/matches/` and `data/gptilt/participants/`. The alternate files beginning with `train_region` overlap the configured splits and are ignored. Check file hashes against the linked manifest. Run the following commands from the repository root with new output directories. Skip the first replay if it already exists.

```bash
python -m pip install -r requirements-forecast.txt pyarrow
python run_extended.py --input data/*_LoL_esports_match_data_from_OraclesElixir.csv --output runs/all --jobs 4
python run_lineups.py --input data/*_LoL_esports_match_data_from_OraclesElixir.csv --output runs/lineups --jobs 4
python ranked_sample.py --folder data/gptilt --output runs/challenger --jobs 4
python export_analysis.py --drafts runs/all/predictions.csv --lineups runs/lineups/predictions.csv \
  --challenger runs/challenger/predictions.csv --output runs/analysis
python -m pytest -q
```

The lineup and Challenger commands run independently. The export command writes separate files without pooling observations. The organized data inventory also writes field completeness by year and row type to `fields_by_source.csv`. No raw match rows, player identifiers or downloaded Parquet files are committed.
