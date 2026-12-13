# League of Legends Pro-Play Duo Synergy & Winrate Lift Analyzer

**Forecasting branch** · [Collect Master, Grandmaster and Challenger games directly from Riot](reports/riot/README.md) · [Player models, data coverage and separate Challenger sample](reports/lineups/README.md) · [M0–M6 results on 20,000 professional games](reports/m0-m6/README.md) · [Score a draft or reproduce the replay](reports/m0-m6/METHODS.md) · [Original baselines](reports/m0-m2/README.md)

Patch-weighted champion picks predicted 55.145% of winners. Adding those picks to a historical team rating raised accuracy from 61.825% to 62.455%. The known-roster model M10 reached 65.595% on the same 20,000 games. The Challenger-sourced sample is separate. The original duo analysis follows below.

Quantifies which **Bot + Support** and **Mid + Jungle** champion pairings in professional League of Legends outperform their champions' winrates with *other* partners—and which combinations underperform their individual baselines.

> **2026 Snapshot:** Across **99,510 player records** from **9,951 pro matches** (44 global leagues, Oracle's Elixir 2026 data), **468 duos** (`195` Bot + Support, `273` Mid + Jungle) met all eligibility thresholds. The standout finding: raw popularity and raw winrate routinely mislead—the #1 most-played Bot duo (`Yunara + Lulu`, 1,126 games) posted **`-3.4%` smoothed lift** (`-13.4%` in Tier-1), while `Kalista + Renata Glasc` posted **`+26.0%` lift in Tier-1** despite a flat `50.0%` raw winrate (`19.4%` expected when separated).

![Bot + Support Synergy Lift Scatter](outputs/charts/bot_sup_lift_scatter.png)

---

## Methodology & Math

Using match data from [Oracle's Elixir](https://oracleselixir.com/tools/downloads), the pipeline filters team summary rows (`19,902` dropped), remakes (`gamelength < 300s`), and matches with corrupted/duplicate role entries, then pairs same-side role partners (`bot + sup`, `mid + jng`) using strict `1:1` merge validation.

To prevent tiny samples or locked-in pairings from skewing rankings, duos must pass **three** thresholds:
- Minimum individual games for both champions in their respective roles (`--min-champ-games`, default `30`)
- Minimum games played together as a duo (`--min-duo-games`, default `15`; `10` for Tier-1 slice)
- Minimum games played by each champion *with other partners* (`--min-other-games`, default `10` under `leave_pair_out`)

### Why Leave-Pair-Out Baselines Matter

By default (`--baseline leave_pair_out`), each champion's baseline $\text{WR}_A$ and $\text{WR}_B$ is computed **excluding** games played as the `(A, B)` duo. Including the duo's own games (`--baseline inclusive`) creates an artificial negative lift on locked-in winning pairs: two champions playing 100 games exclusively together with 60 wins give each champion a 60% overall winrate, an additive baseline of `0.60 + 0.60 - 0.50 = 70%`, and a reported `-10.0%` raw (`-8.3%` smoothed) lift—even with zero alternative-partner games to test counterfactual synergy. Leave-pair-out baselines (plus `other_games` and `co_pick_share` columns in exported CSVs) eliminate that artifact.

### Key Formulas

- **Expected Baseline Winrate:**
  $$\text{Expected WR}_{A,B} = \mathrm{clip}\left(\text{WR}_A + \text{WR}_B - 0.50,\ 0,\ 1\right)$$
- **Raw Synergy Lift:**
  $$\text{Raw Lift}_{A,B} = \text{Actual Duo WR}_{A,B} - \text{Expected WR}_{A,B}$$
- **Bayesian-Smoothed Lift** (shrinks noisy small-sample pairs toward `0%`, default $k = 20$):
  $$\text{Smoothed Lift}_{A,B} = \frac{n_{A,B}}{n_{A,B} + k} \cdot \text{Raw Lift}_{A,B}$$
- **95% Wilson Score Interval** around `Actual WR` and **Combined `GD@15`** (`golddiffat15_a + golddiffat15_b`) to separate early-lane dominance from late-game teamfight synergy.

---

## 2026 Pro-Play Findings (All Leagues)

Run configuration: `9,951` matches (`99,510` player rows, 44 leagues), `--baseline leave_pair_out`, `--min-champ-games 30`, `--min-duo-games 15`, `--min-other-games 10`, `--shrinkage-k 20`.

### Bot + Support (`195` Eligible Duos)

- **Partner Choice Swings the Same Carry:** `Zeri + Rell` leads the entire Bot + Support table (`+13.8%` smoothed lift, `+345` GD@15, `n=30`), whereas `Zeri + Lulu` sits near the very bottom (`-14.5%` lift, `n=53`).
- **Late-Game vs. Lane Synergy:** `Jhin + Leona` achieves `+11.9%` smoothed lift across `93` games despite averaging **`-162` GD@15** (winning mid/late fights after conceding lane), contrasting sharply with lane-stomp duos like `Draven + Nautilus` (`+1,214` GD@15, `+9.5%` lift).
- **Classic High-Volume Synergy Holds Up:** `Xayah + Rakan` (`+10.7%` across `440` games) and `Kalista + Renata Glasc` (`+10.2%` across `386` games) retain double-digit positive lift even after removing their shared games from individual baselines.
- **Most-Played Staples Diverge:** The #1 most-played duo (`Yunara + Lulu`, `1,126` games) shows `-3.4%` smoothed lift, while #2 (`Ashe + Seraphine`, `1,077` games) posts `+5.8%` lift.

#### Top 10 Positive-Lift Bot + Support Duos
| Duo | Games | Pick Rate | Actual WR | Expected WR | Raw Lift | Smoothed Lift | Avg GD@15 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Zeri + Rell | 30 | 0.15% | 66.7% | 43.7% | +22.9% | +13.8% | +345 |
| Jhin + Leona | 93 | 0.47% | 58.1% | 43.5% | +14.5% | +11.9% | -162 |
| Miss Fortune + Alistar | 24 | 0.12% | 70.8% | 49.8% | +21.0% | +11.5% | -208 |
| Xayah + Rakan | 440 | 2.21% | 57.5% | 46.3% | +11.2% | +10.7% | +85 |
| Yunara + Nautilus | 178 | 0.89% | 58.4% | 46.7% | +11.7% | +10.5% | +252 |
| Lucian + Yuumi | 23 | 0.12% | 60.9% | 41.5% | +19.4% | +10.4% | +422 |
| Kalista + Renata Glasc | 386 | 1.94% | 53.4% | 42.7% | +10.7% | +10.2% | +172 |
| Draven + Nautilus | 21 | 0.11% | 71.4% | 52.8% | +18.6% | +9.5% | +1214 |
| Jinx + Alistar | 23 | 0.12% | 65.2% | 47.7% | +17.6% | +9.4% | -189 |
| Varus + Alistar | 162 | 0.81% | 59.3% | 49.1% | +10.2% | +9.1% | +139 |

#### Bottom 5 Negative-Lift Bot + Support Duos
| Duo | Games | Pick Rate | Actual WR | Expected WR | Raw Lift | Smoothed Lift | Avg GD@15 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Ezreal + Blitzcrank | 15 | 0.08% | 13.3% | 58.9% | -45.6% | -19.5% | -433 |
| Yunara + Seraphine | 17 | 0.09% | 17.6% | 55.4% | -37.8% | -17.4% | +293 |
| Viktor + Nautilus | 20 | 0.10% | 20.0% | 50.0% | -30.0% | -15.0% | -924 |
| Zeri + Lulu | 53 | 0.27% | 30.2% | 50.2% | -20.0% | -14.5% | -47 |
| Ezreal + Alistar | 144 | 0.72% | 41.0% | 54.5% | -13.5% | -11.9% | -458 |

![Bot + Support Games Together vs Winrate](outputs/charts/bot_sup_wr_scatter.png)
![Bot + Support Top-10 Synergy Heatmap](outputs/charts/bot_sup_heatmap.png)

---

### Mid + Jungle (`273` Eligible Duos)

- **Top Synergy Combos:** `Syndra + Dr. Mundo` (`+13.8%`, `n=27`), `Syndra + Naafiri` (`+11.2%`, `n=57`), and high-volume engage/setup pairs like `Viktor + Pantheon` (`+10.3%`, `n=99`), `Azir + Jarvan IV` (`+9.6%`, `n=133`), and `Orianna + Nocturne` (`+9.2%`, `n=180`).
- **Lowest Lift:** `Ryze + Ambessa` (`-14.0%`, `n=35`) and `Sylas + Jarvan IV` (`-13.8%`, `n=51`, averaging `-1,047` GD@15).

#### Top 10 Positive-Lift Mid + Jungle Duos
| Duo | Games | Pick Rate | Actual WR | Expected WR | Raw Lift | Smoothed Lift | Avg GD@15 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Syndra + Dr. Mundo | 27 | 0.14% | 70.4% | 46.3% | +24.1% | +13.8% | +500 |
| Syndra + Naafiri | 57 | 0.29% | 63.2% | 48.0% | +15.2% | +11.2% | +412 |
| Viktor + Pantheon | 99 | 0.50% | 58.6% | 46.2% | +12.4% | +10.3% | -109 |
| Sylas + Skarner | 18 | 0.09% | 72.2% | 51.1% | +21.1% | +10.0% | -96 |
| Lissandra + Lee Sin | 19 | 0.10% | 68.4% | 48.3% | +20.1% | +9.8% | +675 |
| Sylas + Sejuani | 22 | 0.11% | 68.2% | 49.6% | +18.6% | +9.7% | +200 |
| Azir + Jarvan IV | 133 | 0.67% | 55.6% | 44.6% | +11.0% | +9.6% | -6 |
| Hwei + Nocturne | 15 | 0.08% | 66.7% | 44.4% | +22.2% | +9.5% | +543 |
| Orianna + Nocturne | 180 | 0.90% | 60.6% | 50.3% | +10.2% | +9.2% | +426 |
| Yone + Skarner | 16 | 0.08% | 68.8% | 48.4% | +20.4% | +9.1% | -366 |

#### Bottom 5 Negative-Lift Mid + Jungle Duos
| Duo | Games | Pick Rate | Actual WR | Expected WR | Raw Lift | Smoothed Lift | Avg GD@15 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Ryze + Ambessa | 35 | 0.18% | 28.6% | 50.6% | -22.1% | -14.0% | +53 |
| Sylas + Jarvan IV | 51 | 0.26% | 35.3% | 54.5% | -19.3% | -13.8% | -1047 |
| Azir + Trundle | 34 | 0.17% | 32.4% | 49.8% | -17.4% | -11.0% | -451 |
| Anivia + Naafiri | 30 | 0.15% | 36.7% | 54.6% | -17.9% | -10.7% | -176 |
| Ahri + Viego | 16 | 0.08% | 18.8% | 41.9% | -23.2% | -10.3% | +505 |

![Mid + Jungle Synergy Lift Scatter](outputs/charts/mid_jng_lift_scatter.png)
![Mid + Jungle Top-10 Synergy Heatmap](outputs/charts/mid_jng_heatmap.png)

---

### All Leagues vs. Tier-1 Comparison (`2,023` Tier-1 Matches)

Filtering to Tier-1 competitions (`LCK`, `LCS`, `LEC`, `LPL`, `MSI`, `WLDs`, `--min-duo-games 10`, `80` Bot + Support and `129` Mid + Jungle eligible duos; full CSVs and charts in `outputs/tier1/`) sharpens several patterns:

- **Why Synergy Lift Beats Raw Winrate:** `Kalista + Renata Glasc` (`112` Tier-1 games) finishes at an unremarkable `50.0%` raw winrate, yet ranks **#1 in Tier-1 (`+26.0%` smoothed lift)** because both champions struggle badly when separated (`19.4%` expected WR).
- **The Meta Split Amplifies in Tier-1:** `Ashe + Seraphine` (`271` games, `6.70%` pick rate) climbs to **`+11.2%` lift** (`62.7%` WR), while `Yunara + Lulu` (`259` games, `6.40%` pick rate) drops to the **#1 lowest-lift Bot duo in Tier-1 (`-13.4%` lift**, `44.8%` WR vs. `59.2%` expected).
- **"Wins Lane, Loses Game" Signal:** `Caitlyn + Karma` (`47` Tier-1 games) averages **`+423` GD@15** yet finishes at **`-11.6%` smoothed lift** (`40.4%` WR vs. `57.0%` expected).
- **Consistent Cross-Tier Combos:** `Xayah + Rakan` (`+10.7%` global -> `+12.2%` Tier-1 across `104` games) and `Azir + Jarvan IV` (`+9.6%` global -> `+12.5%` Tier-1 across `55` games) hold up strongly at the highest level of play.

#### Tier-1 Top 5 Bot + Support Duos
| Duo | Games | Pick Rate | Actual WR | Expected WR | Raw Lift | Smoothed Lift | Avg GD@15 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Kalista + Renata Glasc | 112 | 2.77% | 50.0% | 19.4% | +30.6% | +26.0% | +63 |
| Ezreal + Leona | 30 | 0.74% | 73.3% | 48.6% | +24.7% | +14.8% | +462 |
| Jhin + Neeko | 20 | 0.49% | 70.0% | 44.7% | +25.3% | +12.6% | +274 |
| Xayah + Rakan | 104 | 2.57% | 63.5% | 48.9% | +14.6% | +12.2% | +100 |
| Ashe + Seraphine | 271 | 6.70% | 62.7% | 50.7% | +12.0% | +11.2% | +181 |

#### Tier-1 Top 5 Mid + Jungle Duos
| Duo | Games | Pick Rate | Actual WR | Expected WR | Raw Lift | Smoothed Lift | Avg GD@15 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Syndra + Jarvan IV | 33 | 0.82% | 69.7% | 45.5% | +24.2% | +15.1% | +494 |
| Azir + Jarvan IV | 55 | 1.36% | 60.0% | 42.9% | +17.1% | +12.5% | -83 |
| Ahri + Lee Sin | 13 | 0.32% | 84.6% | 54.5% | +30.1% | +11.9% | +820 |
| Anivia + Skarner | 12 | 0.30% | 75.0% | 43.7% | +31.3% | +11.7% | -1 |
| Azir + Qiyana | 10 | 0.25% | 80.0% | 45.0% | +35.0% | +11.7% | +846 |

---

## Methodological Caveats & Limitations

1. **Team-Strength & Draft Confounding:** Top seeds in major regions disproportionately pilot high-execution pairings, while weaker teams may fall back on comfort picks—both affect observed lift independently of champion mechanics. Comparing `--leagues all` vs. `--leagues tier1` helps surface regional skill gaps.
2. **Counterfactual Limits:** Even with leave-pair-out baselines, champions are not assigned randomly; negative lift shows a pair underperformed its champions' records with other partners, not proof that a specific alternative partner would have won more in those drafts.
3. **Patch Drift:** Season-wide aggregation blends pre- and post-nerf patches; filtering to specific patches can isolate meta snapshots at the cost of smaller sample sizes.
4. **Additive vs. Log-Odds Baseline:** $\text{WR}_A + \text{WR}_B - 0.50$ is transparent and well-calibrated near 50%, whereas a logistic/log-odds model handles extreme winrates better.

---

## Quick Start & Reproduction

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download Oracle's Elixir match data
Download the annual pro-play CSV from [oracleselixir.com/tools/downloads](https://oracleselixir.com/tools/downloads) and place it in `data/` (ignored by `.gitignore`).

### 3. Run the analysis
Analyze all leagues (`bot_sup` and `mid_jng`) with default leave-pair-out baselines:
```bash
python run_analysis.py --input data/2026_LoL_esports_match_data_from_OraclesElixir.csv --pair all
```

Compare against Tier-1 leagues only (`LCK`, `LPL`, `LEC`, `LCS`, `LTA`, `LTA N`, `LTA S`, `MSI`, `WLD`):
```bash
python run_analysis.py --input data/2026_LoL_esports_match_data_from_OraclesElixir.csv --leagues tier1 --min-duo-games 10 --outdir outputs/tier1
```

---

## Project Structure

```text
lol-duo-synergy/
├── README.md
├── pyproject.toml           # Pytest pythonpath configuration
├── requirements.txt
├── .gitignore
├── run_analysis.py          # CLI entrypoint & reporting
├── src/
│   ├── __init__.py
│   ├── clean.py             # Schema checks, team/remake filtering, duplicate-role detection
│   ├── synergy.py           # 1:1 duo pairing, leave-pair-out baselines, lift, Wilson CI
│   └── visualize.py         # Log-scale scatter plots and Top-10 synergy heatmap
├── tests/
│   └── test_synergy.py      # 14 unit, regression, and smoke tests
├── data/                    # Place downloaded Oracle's Elixir CSVs here (gitignored)
└── outputs/                 # Generated audit JSON, CSVs, and PNG charts (global + tier1/)
```

## Running Tests

```bash
pytest -v
```
