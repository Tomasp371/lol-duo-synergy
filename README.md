# League of Legends Pro-Play Duo Synergy & Winrate Lift Analyzer

Quantifies which **Bot + Support** and **Mid + Jungle** champion pairings in professional League of Legends outperform the sum of their individual winrates—and which popular meta duos are statistical traps.

> **Core Thesis:** Raw duo winrate is misleading. Two individually overpowered S-tier champions winning 55% together isn't synergy—it's just individual champion strength. This project measures **Empirical-Bayes smoothed Synergy Lift** above each champion's role baseline, paired with 15-minute gold differential (`GD@15`) to separate early lane bullies from late-game scaling combos.

---

## Methodology & Math

Using match data from [Oracle's Elixir](https://oracleselixir.com/tools/downloads), the pipeline filters team summary rows, remakes (`gamelength < 300s`), and matches with corrupted/duplicate role entries, then pairs same-side role partners (`bot + sup`, `mid + jng`) using strict `1:1` merge validation.

To keep tiny samples from polluting rankings, duos must pass **two** thresholds:
- Minimum individual games for both champions in their respective roles (`--min-champ-games`, default `30`)
- Minimum games played together as a duo (`--min-duo-games`, default `15`)

### Key Formulas

- **Expected Baseline Winrate:**
  $$\text{Expected WR}_{A,B} = \operatorname{clip}\!\left(\text{WR}_A + \text{WR}_B - 0.50,\ 0,\ 1\right)$$
- **Raw Synergy Lift:**
  $$\text{Raw Lift}_{A,B} = \text{Actual Duo WR}_{A,B} - \text{Expected WR}_{A,B}$$
- **Bayesian-Smoothed Lift** (shrinks noisy small-sample pairs toward `0%`, default $k = 20$):
  $$\text{Smoothed Lift}_{A,B} = \frac{n_{A,B}}{n_{A,B} + k} \cdot \text{Raw Lift}_{A,B}$$
- **95% Wilson Score Interval** around `Actual WR` and **Combined `GD@15`** (`golddiffat15_a + golddiffat15_b`) to distinguish early-lane dominance from late-game teamfight synergy.

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download Oracle's Elixir match data
Download an annual pro-play CSV from [oracleselixir.com/tools/downloads](https://oracleselixir.com/tools/downloads) and place it in `data/` (ignored by `.gitignore`).

### 3. Run the analysis
Analyze all leagues (`bot_sup` and `mid_jng`):
```bash
python run_analysis.py --input data/2025_LoL_esports_match_data.csv --pair all
```

Compare against Tier-1 leagues only (`LCK`, `LPL`, `LEC`, `LCS`/`LTA`, `MSI`, `WLD`):
```bash
python run_analysis.py --input data/2025_LoL_esports_match_data.csv --leagues tier1 --min-duo-games 10 --outdir outputs/tier1
```

Outputs are written to `outputs/` (or `--outdir`):
- `data_audit.json` — exact row counts dropped at every cleaning stage
- `bot_sup_synergy.csv` & `mid_jng_synergy.csv` — full ranked metrics
- `charts/*_lift_scatter.png`, `charts/*_wr_scatter.png`, `charts/*_heatmap.png`

---

## Findings *(Update After Running on Your CSV)*

Once you run `run_analysis.py` on the downloaded Oracle's Elixir dataset, paste your top/bottom Markdown tables from the CLI output and commit the generated charts under `outputs/charts/`:

### Bot + Support Synergy Overview
```markdown
![Bot + Support Synergy Lift Scatter](outputs/charts/bot_sup_lift_scatter.png)
![Bot + Support Pick Rate vs Winrate](outputs/charts/bot_sup_wr_scatter.png)
![Bot + Support Top-10 Synergy Heatmap](outputs/charts/bot_sup_heatmap.png)
```

- **Top Positive-Lift Duos:** *(paste CLI table here)*
- **Bottom Anti-Synergy / Trap Duos:** *(paste CLI table here)*
- **All Leagues vs. Tier-1 Takeaways:** *(summarize 2–3 key observations here)*

---

## Methodological Caveats & Limitations

1. **Team-Strength Confounding:** Top seeds in major regions disproportionately pilot high-execution pairings, which can inflate apparent champion synergy. Comparing `--leagues all` vs. `--leagues tier1` helps surface this effect.
2. **Self-Inclusion Bias in Baselines:** Hard-locked duos (e.g., *Xayah + Rakan*) make up a large fraction of each champion's individual games, pulling their baseline winrates toward the duo's own winrate and slightly compressing measured lift.
3. **Patch Drift:** Season-wide aggregation blends pre- and post-nerf patches; filtering to specific patches can isolate meta snapshots at the cost of smaller sample sizes.
4. **Additive vs. Log-Odds Baseline:** $\text{WR}_A + \text{WR}_B - 0.50$ is transparent and well-calibrated near 50%, whereas a logistic/log-odds model handles extreme winrates better.

---

## Project Structure

```text
lol-duo-synergy/
├── README.md
├── requirements.txt
├── .gitignore
├── run_analysis.py          # CLI entrypoint & reporting
├── src/
│   ├── __init__.py
│   ├── clean.py             # Schema checks, team/remake filtering, duplicate-role detection
│   ├── synergy.py           # 1:1 duo pairing, baselines, lift, Bayesian smoothing, Wilson CI
│   └── visualize.py         # Lift scatter, raw WR scatter, and Top-10 heatmap
├── tests/
│   └── test_synergy.py      # Synthetic unit & smoke tests
├── data/                    # Place downloaded Oracle's Elixir CSVs here (gitignored)
└── outputs/                 # Generated audit JSON, CSVs, and PNG charts
```

## Running Tests

```bash
pytest -v
```
