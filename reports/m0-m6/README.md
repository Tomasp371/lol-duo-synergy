# Do champion combinations improve professional League forecasts?

**Champion picks carry a measurable signal even after accounting for team strength.** The strongest evidence comes from individual champions with recent patches weighted more heavily. Adding them to a team rating got 126 more winners right in 20,000 games. Adding the M5 pair score on top got another ten right, too small a difference to distinguish from noise.

[Score a draft and reproduce the models](METHODS.md) · [Full scores](metrics.csv) · [Paired comparisons](comparisons.csv) · [Calibration](calibration.csv) · [Season and rarity splits](slices.csv) · [By patch](by_patch.csv)

## Picks and side only

These are 99 weekly forecasts for January 11, 2025 through December 6, 2026. Each fit used only completed series with a full calendar day clear. The 2022–24 [development replay](development_metrics.csv) set the strength penalties, decay rate, dimensions and interaction multipliers. The test period had previously been inspected for M0–M2, so treat this as a repeated historical benchmark. Lower log loss and Brier score are better.

| Model | Inputs | Correct | Accuracy | Log loss | Brier score |
| --- | --- | ---: | ---: | ---: | ---: |
| M0 | Historical Blue rate | 10,686 | 53.430% | 0.690806 | 0.248830 |
| M1 | Individual champions | 10,907 | 54.535% | 0.687206 | 0.247042 |
| M2 | Individual champions with eight-patch half-life | 11,029 | 55.145% | 0.685176 | 0.246039 |
| M3 | M1 with static allies and counters | 10,918 | 54.590% | 0.686819 | 0.246853 |
| M4 | M2 with static allies and counters | 11,037 | 55.185% | 0.685156 | 0.246030 |
| M5 | M2 with patch-weighted interactions | **11,045** | **55.225%** | **0.685108** | **0.246005** |
| M6 | Joint Bayesian strengths and interactions | 11,033 | 55.165% | 0.685918 | 0.246404 |

M3 improved log loss over M1 by 0.000387, with a 95% series bootstrap interval from 0.000048 to 0.000729. Most of that advantage disappeared once individual champion strength already adapted to patches. M5 changed M2's favorite 500 times and gained 16 correct calls. Its log loss gain was 0.000069, with an interval from −0.000130 to +0.000269. The accuracy difference was +0.080 percentage points, with an interval from −0.125 to +0.306. **Keep M2 as the reference for picks-only forecasts.**

| Period | Games | M2 accuracy | M5 accuracy | M6 accuracy |
| --- | ---: | ---: | ---: | ---: |
| 2025 game one | 4,803 | 56.34% | 56.44% | 56.42% |
| 2025 later games | 5,231 | 52.44% | 52.71% | 53.18% |
| 2026 game one | 4,518 | 55.56% | 55.42% | 54.85% |
| 2026 later games | 5,448 | 56.35% | 56.41% | 56.22% |

## Does a one-point duo advantage amplify?

Using the original analyzer's prior-game lifts, average the bottom–support and mid–jungle scores on each team. Compare the larger average with the eventual winner. All four scores were available in 14,226 games. The higher-scoring side won 51.40% overall.

| Absolute difference between averages | Games | Higher side won | 95% interval, resampling series |
| --- | ---: | ---: | ---: |
| 0.5 to under 1.5 percentage points | 3,034 | 50.49% | 48.79–52.25% |
| 2.5 to under 5 points | 4,587 | 52.28% | 50.81–53.65% |
| 5 to under 10 points | 2,276 | 53.08% | 51.09–55.17% |

The one-point group gives little support for a large multiplier. This [exploratory breakdown](role/duo_gaps.csv) uses final positions, selects games with enough history and does not adjust for team strength. The [role control](role/metrics.csv) found no reliable gain in log loss from adding lifts and missing indicators to calibrated champion-role predictions. Lucian and Nami specifically played together in 430 replay games and won 220 (51.16%). That raw rate includes the strength of their teams, the opposition and the rest of each draft.

## When you know the teams

| Separate control | Correct | Accuracy | Log loss |
| --- | ---: | ---: | ---: |
| Team Elo and side | 12,365 | 61.825% | 0.648325 |
| Team Elo, side and M2 champion effects | 12,491 | 62.455% | 0.644251 |
| Same inputs plus M5 interactions | 12,501 | 62.505% | 0.644226 |

Team ratings plus M2 switched 2,186 favorites and were right 1,156 times on those disagreements. The 95% interval for additional accuracy was +0.20 to +1.09 points when resampling weeks. Adding M5 moved it by +0.05 points with an interval from −0.03 to +0.13. Team ratings use historical names and outcomes. They cannot account directly for roster changes. Draft preferences may still reveal information about the teams.

[Team comparisons](team/comparisons.csv) · [By year](team/by_year.csv) · [Tier 1 subset](team/tier1.csv) · [Frozen coefficients](team/run.json)

## An exploratory improvement to verify on future games

Individual champion effects could reproduce 69.5% of the squared M5 adjustment on future drafts, measured on log odds. Subtracting this component left a smaller score for interactions. Adding only that residual to M2 reached **55.310%** accuracy and 0.685037 log loss. Applying it to the team-plus-picks model reached **62.590%** and 0.644117 log loss, 27 additional correct predictions over the team-plus-picks reference.

This idea came from examining the replay. Its picks-only log loss gain over M2 was 0.000222 in 2025 and 0.000055 in 2026. Freeze this version and test it on games after December 6, 2026 before promoting it. No market data entered this experiment.

## Bayesian uncertainty

M6 averaged 1,536 posterior draws per week. Its log loss exceeded M2 by 0.000742 (95% interval 0.000324 to 0.001133). On 6,307 games assigned 55–65% for Blue, it predicted 57.36% on average and Blue won 59.43%. Its median 95% interval for a game's underlying Blue probability spanned 17.65 percentage points.

The sampler recorded no divergences and 84.5% mean acceptance. **Mixing was imperfect.** At least one global parameter exceeded split R-hat 1.01 in 73 of 99 weeks, with a maximum of 1.045. Among game probabilities, 348 of 20,000 exceeded 1.01. Independent pairs of chains disagreed on 332 favorites. Their log losses were 0.685933 and 0.685912, both worse than M2. Treat the individual intervals as approximate and avoid interpreting small differences in accuracy.

[Weekly diagnostics](diagnostics.csv) · [Independent chain groups](chain_check.csv) · [Design and priors](METHODS.md) · [Frozen settings](design.json)
