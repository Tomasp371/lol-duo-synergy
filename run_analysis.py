"""CLI entrypoint for the League of Legends Duo Synergy & Winrate Lift Analyzer."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from src.clean import load_and_clean
from src.synergy import BASELINE_MODES, PAIR_MODES, compute_synergy, format_markdown_table
from src.visualize import plot_lift_scatter, plot_synergy_heatmap, plot_wr_scatter

PAIR_LABELS: dict[str, str] = {
    "bot_sup": "Bot + Support",
    "mid_jng": "Mid + Jungle",
}


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Analyze pro-play LoL duo synergy lift and generate summary CSVs, tables, and charts."
    )
    parser.add_argument("--input", required=True, help="Path to Oracle's Elixir match CSV file.")
    parser.add_argument(
        "--pair",
        choices=["bot_sup", "mid_jng", "all"],
        default="all",
        help="Duo pairing mode to analyze (default: all).",
    )
    parser.add_argument(
        "--min-champ-games",
        type=int,
        default=30,
        help="Minimum individual role games required for both champions (default: 30).",
    )
    parser.add_argument(
        "--min-duo-games",
        type=int,
        default=15,
        help="Minimum games played together for a duo to be ranked (default: 15).",
    )
    parser.add_argument(
        "--shrinkage-k",
        type=float,
        default=20.0,
        help="Empirical-Bayes shrinkage constant k >= 0 (default: 20.0).",
    )
    parser.add_argument(
        "--baseline",
        choices=list(BASELINE_MODES),
        default="leave_pair_out",
        help="Individual baseline mode: 'leave_pair_out' (default) or 'inclusive'.",
    )
    parser.add_argument(
        "--min-other-games",
        type=int,
        default=None,
        help="Minimum games each champion must play with other partners (default: 10 for leave_pair_out, 0 for inclusive).",
    )
    parser.add_argument(
        "--leagues",
        choices=["all", "tier1"],
        default="all",
        help="Analyze all leagues or Tier-1 leagues only (default: all).",
    )
    parser.add_argument(
        "--complete-only",
        action="store_true",
        help="Restrict to rows where datacompleteness == 'complete'.",
    )
    parser.add_argument(
        "--outdir",
        default="outputs",
        help="Directory for generated CSVs, audit JSON, and PNG charts (default: outputs).",
    )
    return parser


def resolve_and_validate_args(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser | None = None,
) -> argparse.Namespace:
    """Resolve default --min-other-games and validate numeric/mode CLI arguments."""
    baseline = getattr(args, "baseline", "leave_pair_out")
    min_other = getattr(args, "min_other_games", None)
    if min_other is None:
        min_other = 10 if baseline == "leave_pair_out" else 0
    args.baseline = baseline
    args.min_other_games = min_other

    errors: list[str] = []
    if not math.isfinite(args.shrinkage_k) or args.shrinkage_k < 0.0:
        errors.append(f"--shrinkage-k must be a finite number >= 0 (got {args.shrinkage_k}).")
    if args.min_champ_games < 1:
        errors.append(f"--min-champ-games must be >= 1 (got {args.min_champ_games}).")
    if args.min_duo_games < 1:
        errors.append(f"--min-duo-games must be >= 1 (got {args.min_duo_games}).")
    if baseline == "leave_pair_out" and min_other < 1:
        errors.append(f"--min-other-games must be >= 1 when --baseline is 'leave_pair_out' (got {min_other}).")
    if baseline == "inclusive" and min_other < 0:
        errors.append(f"--min-other-games must be >= 0 when --baseline is 'inclusive' (got {min_other}).")

    if errors:
        msg = " ".join(errors)
        if parser is not None:
            parser.error(msg)
        raise ValueError(msg)

    return args


def _clear_managed_outputs(outdir: Path) -> None:
    """Remove previously generated CSVs and charts for all pair modes without touching subdirectories."""
    charts_dir = outdir / "charts"
    for mode in PAIR_MODES:
        (outdir / f"{mode}_synergy.csv").unlink(missing_ok=True)
        for chart_name in (f"{mode}_lift_scatter.png", f"{mode}_wr_scatter.png", f"{mode}_heatmap.png"):
            (charts_dir / chart_name).unlink(missing_ok=True)


def run_pipeline(args: argparse.Namespace) -> dict[str, Path]:
    """Execute cleaning, synergy calculation, CSV/chart export, and console reporting."""
    args = resolve_and_validate_args(args)

    cleaned_df, audit = load_and_clean(
        csv_path=args.input,
        complete_only=args.complete_only,
        leagues=args.leagues,
    )

    audit["run_config"] = {
        "pair": args.pair,
        "baseline": args.baseline,
        "min_champ_games": args.min_champ_games,
        "min_duo_games": args.min_duo_games,
        "min_other_games": args.min_other_games,
        "shrinkage_k": args.shrinkage_k,
    }

    outdir = Path(args.outdir)
    charts_dir = outdir / "charts"
    outdir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)
    _clear_managed_outputs(outdir)

    audit_path = outdir / "data_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print("=== Data Audit Summary ===")
    print(json.dumps(audit, indent=2))

    pair_modes = list(PAIR_MODES.keys()) if args.pair == "all" else [args.pair]
    artifacts: dict[str, Path] = {"audit": audit_path}

    for mode in pair_modes:
        label = PAIR_LABELS.get(mode, mode)
        synergy_df = compute_synergy(
            cleaned_df,
            pair_mode=mode,
            min_champ_games=args.min_champ_games,
            min_duo_games=args.min_duo_games,
            shrinkage_k=args.shrinkage_k,
            baseline_mode=args.baseline,
            min_other_games=args.min_other_games,
        )

        csv_out = outdir / f"{mode}_synergy.csv"
        synergy_df.to_csv(csv_out, index=False)
        artifacts[f"{mode}_csv"] = csv_out

        lift_png = charts_dir / f"{mode}_lift_scatter.png"
        wr_png = charts_dir / f"{mode}_wr_scatter.png"
        heat_png = charts_dir / f"{mode}_heatmap.png"

        if plot_lift_scatter(synergy_df, label, lift_png):
            artifacts[f"{mode}_lift_scatter"] = lift_png
        if plot_wr_scatter(synergy_df, label, wr_png):
            artifacts[f"{mode}_wr_scatter"] = wr_png
        if plot_synergy_heatmap(synergy_df, label, heat_png):
            artifacts[f"{mode}_heatmap"] = heat_png

        print(f"\n=== {label} ({len(synergy_df)} eligible duos) ===")
        print("\nTop 10 Positive-Lift Duos:")
        print(format_markdown_table(synergy_df, top_n=10, ascending=False))
        print("\nBottom 10 Negative-Lift Duos:")
        print(format_markdown_table(synergy_df, top_n=10, ascending=True))

    return artifacts


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    resolve_and_validate_args(args, parser=parser)
    run_pipeline(args)


if __name__ == "__main__":
    main()
