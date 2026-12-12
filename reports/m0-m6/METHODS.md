# Reproducing the seven draft models

The target is one Blue win probability per game. Model numbers denote alternative specifications. Each takes two **unordered sets of five champions**. Team names, reported roles, series game numbers, player names, prices, in-game stats and video timing never enter M0–M6. All performance tables use the same game identifiers and the same tie rule, Blue at 50% or higher.

## Run a forecast

With Python 3.11 or 3.12 in the repository root, install the forecast dependencies. The included fits use all eligible history through December 6, 2026. These are for new hypothetical drafts. Use the weekly replay for historical questions.

```bash
python -m pip install -r requirements-forecast.txt
python predict_draft.py --blue Gnar Vi Ahri Lucian Nami --red Ornn Wukong Azir Jinx Lulu
python predict_draft.py --blue Gnar Vi Ahri Lucian Nami --red Ornn Wukong Azir Jinx Lulu \
  --teams "T1" "Gen.G" --exploratory
```

The second command includes team controls for the named teams, Blue first. Team names and champion names are case insensitive. Unknown names are rejected to catch spelling errors. The [team snapshot](team/ratings.json) stays fixed at the last observed date. Team ratings can be stale after a transfer, rebrand or offseason. For a new fit set `--model runs/all/refit.json` and optionally `--ratings runs/team/ratings.json`.

## Rebuild the replay

The [original manifest](../m0-m2/run.json) lists all 13 Oracle's Elixir exports, their hashes and the Python environment. Use one annual file per year in `data/`. Training M6 requires a C++17 compiler available as `c++` or set via `CXX` on Linux or macOS. The sampler compiles a local shared library into a temporary directory. Loading trained forecasts requires no compiler.

```bash
python run_extended.py --input data/*_LoL_esports_match_data_from_OraclesElixir.csv \
  --jobs 4 --output runs/all
python team_control.py --input data/*_LoL_esports_match_data_from_OraclesElixir.csv \
  --extended runs/all --output runs/team
python role_control.py --input data/*_LoL_esports_match_data_from_OraclesElixir.csv \
  --output runs/role_control
python build_explorer.py --input runs/all/predictions.csv --team runs/team/predictions.csv \
  --output runs/replay.html
python -m pytest -q
```

Use new run directories. Reduce jobs to limit memory. The explorer is a standalone local page. Predictions and raw data stay out of Git. The main replay saves forecast rows, exclusions, parameter choices and diagnostics. M6 writes per-week draws and a separate final refit. Floating-point math and sampler trajectories can vary by compiler and processor.

## Time and data rules

- The [data loader](../../src/forecast/games.py) retained 102,431 of 103,186 games. It requires ten distinct picks, two teams, one player per position and complementary outcomes. Group nearby meetings of the same two teams in one league, including side swaps, using a 36-hour gap. This can merge nearby rematches. Series keys are inferred.
- Development used 33,782 games in 149 weekly windows in 2022–24. No series ending on or after December 31, 2024 was eligible for development. Each weekly fit excludes the preceding calendar day and all later games. Each forecast covers entire series starting in its week. Earlier scored weeks can become training history.
- The 2025–26 replay covered 20,000 games in 9,313 inferred series across 99 weekly fits. This period had already been inspected for M0–M2. The results are historical comparisons with no claim of an untouched confirmatory test. The source's game number is used only to report first versus later games.
- Unseen champions have zero individual and pair contributions in M1–M5. M6 draws their effects and vectors from the population prior. All 61 games with a new champion stay in the scores. The minimum of the 20 allied pair counts measures rarity using all eligible past games. There were 993 games with a previously unseen pair and 7,639 with a pair seen fewer than 15 times.
- Compare mean log loss first. Brier score is mean squared probability error. For uncertainty, sample whole inferred series with replacement 2,000 times, keeping the same games for both models. Repeat by forecast week as a sensitivity check. Intervals are descriptive, conditional on fitted predictions, with no multiple-testing adjustment.

## What each model learned

M0 predicts the historical Blue win rate. M1 and M2 use one signed champion column per training champion with ridge-penalized logistic regression. The [development sweep](../m0-m2/validation.csv) selected inverse penalty 0.01 for each. M1 weights every game equally. M2 gives a game of age $a$ in training patches weight $2^{-a/8}$. Ages count minor patch steps and one step at each season transition. All three refit weekly.

**M3–M5** learn a common space for ally synergy and opponent counters. Within each training fold, start with the residual $y-p$ of the relevant individual-strength model. Let $z$ be a pair's signed indicator, positive for Blue versus Red and negative for the reverse. For allies this means on Blue versus on Red. For opponents the order determines the sign. Compute one regularized Newton update per pair,

$$
A_{ij} = \frac{\sum w z(y-p)}{25+\sum w z^2 p(1-p)}.
$$

The two tables are symmetric for allies and antisymmetric for opponents. Set their diagonals to zero. Use the leading left singular vectors of the two tables concatenated horizontally as shared champion vectors. Project both tables onto this same subspace. Sum ten allied scores for Blue minus ten for Red, then add all 25 directional opposing scores. Add the shrunken result to the base log odds. The allies-only comparisons omit the counter term when scoring while retaining the shared representation.

| Model | Individual effects | Pair tables | Selected dimensions | Multiplier |
| --- | --- | --- | ---: | ---: |
| M3 | M1 | Equal weight, M1 residuals | 4 | 0.25 |
| M4 | M2 | Same as M3 | 4 | 0.05 |
| M5 | M2 | Equal blend of static tables and patch-weighted M2 residual tables | 4 | 0.125 |

The [grid](interaction_grid.csv) tested dimensions 2 and 4 with five positive multipliers. The additive baselines are the zero-multiplier comparisons. M4 hit the lower bound and trailed M2 in development. M5 ranked first on development log loss. Dynamic here means re-estimating the interaction space for each week with recent data weighted more heavily. It does not estimate a separate random walk for every champion and patch.

**M6** fits the four-dimensional interaction architecture jointly from scratch. The weights are the same as M2. Each week has one set of latent champion vectors. The model samples the side term, all individual effects, all embeddings, the two interaction matrices and three shrinkage scales. It averages the resulting probabilities. It uses the patch-weighted likelihood directly, so uncertainty refers to a generalized Bayesian posterior conditional on this decay rule.

All underlying coordinates are independent standard normals. The side term is half its coordinate. Champion effects multiply their coordinates by $0.2\,\mathrm{sigmoid}(0.65s)$. The symmetric and skew components of a standard normal matrix receive separate scales $0.014\,\mathrm{sigmoid}(u)$ and $0.014\,\mathrm{sigmoid}(v)$. These proper, bounded scales regularize large interaction effects. The coordinates $s,u,v$ are learned alongside the other parameters. No embedding axes have individual meanings.

[Hamiltonian Monte Carlo](../../src/forecast/bayes.py) runs four independent chains with 96 warmup steps and 384 retained draws each. A [compiled gradient](../../src/forecast/joint.cpp) and randomized lengths of 6–11 leapfrog steps keep the computation practical. The gradient proposal omits rows weighted below 0.02. The acceptance test uses the exact log density **including every training row**, correcting the proposal. Tests compare that density against explicit pair sums, compare the analytic gradient against finite differences and recover a simulated 70–30 matchup with swapped sides. Overall acceptance and energy errors above 100 are logged. The [mixing checks](../../src/forecast/diagnostics.py) calculate rank-normalized and folded split R-hat and bulk effective sample size on the side term, three scales and individual draft probabilities. The reported 95% intervals describe uncertainty in a win probability under this model. They do not predict the range of a binary result.

## Separate controls and follow-up

The team control uses weekly Elo gaps, with a 400-point rating scale, update factor 20 and 50% carry into each new year. Ratings update in batches by series completion day. All team models learn an intercept and a coefficient on the gap using 2022–24 weekly forecasts. The second adds the M2 champion contribution with its weekly intercept removed. The third adds the M5 change in log odds. Calibration coefficients stay fixed in the replay. Team identity uses case-insensitive names, so rebrands and roster changes introduce error.

The **exploratory residual** variant was proposed after inspecting the benchmark. In each training window, regress the M5 interaction adjustment on the signed individual champion columns, with M2 weights and 0.01 added to the normal matrix diagonal. Subtract the fitted additive component. Add the remaining adjustment to M2 or to the calibrated team-plus-picks log odds with unit coefficient. The historical comparison uses this fixed specification. Evaluate it prospectively before drawing a stronger conclusion.

### Retrospective role control

**The analyzer’s historical lifts did not reliably improve forecasts.** Adding both lifts and their missing indicators got 12 more winners right in 20,000 games, but slightly worsened log loss. The paired log loss improvement was −0.000036, with a 95% series bootstrap interval from −0.000230 to +0.000149. Adding lifts to a model that already had the missing indicators gave +0.000090, with an interval from −0.000080 to +0.000257.

| Forecast | Accuracy | Log loss | Brier score |
| --- | ---: | ---: | ---: |
| M2, picks only | 55.145% | 0.685176 | 0.246039 |
| M2 settings with champion roles | 55.160% | 0.685470 | 0.246181 |
| Calibrated roles | 55.085% | 0.685501 | 0.246193 |
| Calibrated roles and missing indicators | 55.065% | 0.685627 | 0.246254 |
| Calibrated roles, indicators and lifts | 55.145% | 0.685537 | 0.246210 |

At a 50% forecast, raising Blue’s bottom lane lift advantage by one percentage point would move the fitted forecast to about 50.12%, holding everything else fixed. For mid–jungle, the estimate would move to 50.03%. These are examples of how the fitted model responds to its inputs. The replay offers little evidence that the changes improve predictions.

The final lane assignments let us check the original duo analyzer on the same professional games. These positions may be corrected after a game, so the comparison cannot establish when a forecast was available.

We refit champion strength by role every week using M2’s eight-patch half-life and ridge setting. For each side, we rebuilt bot–support and mid–jungle lift from completed series ending at least one full calendar day before the cutoff. The analyzer uses the full available history. Each pair needs at least 15 games together, each champion needs 30 games in that role and 10 with another partner, and the observed lift is multiplied by $n/(n+20)$. Only 14,226 games had all four lifts. Missing values receive zero lift and a separate indicator. We keep Blue minus Red differences separate for the two lanes.

The eligible pairs, game counts, wins and lifts agreed exactly with `src/synergy.py` at both training cutoffs. The January 2022 check covered 556 bottom lane pairs and 1,026 mid–jungle pairs, and January 2025 covered 762 and 1,442. We trained the final logistic coefficients on 33,782 games across 149 weekly forecasts from 2022–24, then froze them for evaluation. Weekly champion strengths and duo histories continued to update as completed series became available.

```bash
python role_control.py --input data/*_LoL_esports_match_data_from_OraclesElixir.csv --output runs/role_control
```
