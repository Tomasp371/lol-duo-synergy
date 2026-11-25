"""Matplotlib chart generators for duo synergy analysis."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib.colors import TwoSlopeNorm
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import pandas as pd

CANDIDATE_LOG_TICKS: tuple[int, ...] = (1, 2, 3, 5, 10, 15, 30, 60, 120, 300, 600, 1200, 2500, 5000)


def _configure_games_log_xaxis(ax: plt.Axes, games: pd.Series) -> None:
    """Configure a data-fitted log-scale X-axis with clean integer ticks."""
    ax.set_xscale("log")
    min_games = max(1.0, float(games.min()))
    max_games = max(min_games, float(games.max()))

    if min_games == max_games:
        low, high = min_games * 0.75, max_games * 1.35
    else:
        low, high = min_games * 0.88, max_games * 1.12

    candidates = list(CANDIDATE_LOG_TICKS)
    while candidates[-1] < high:
        candidates.append(candidates[-1] * 2)

    ticks = [t for t in candidates if low <= t <= high]
    if len(ticks) < 2:
        ticks = sorted({int(round(min_games)), int(round(max_games))} | set(ticks))

    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(low, high)


def _make_diverging_norm(values: pd.Series, center: float = 0.0) -> TwoSlopeNorm:
    """Build a TwoSlopeNorm guaranteed to satisfy vmin < vcenter < vmax."""
    valid = pd.to_numeric(values, errors="coerce").dropna()
    if valid.empty:
        max_abs = 1.0
    else:
        max_abs = max(float((valid - center).abs().max()), 1e-6)
    return TwoSlopeNorm(vmin=center - max_abs, vcenter=center, vmax=center + max_abs)


def _select_standout_indices(synergy_df: pd.DataFrame) -> list[int]:
    """Select top 5 lift, bottom 5 lift, and top 3 games-played row indices without duplicates."""
    top_lift = synergy_df.nlargest(5, "smoothed_lift").index.tolist()
    bot_lift = synergy_df.nsmallest(5, "smoothed_lift").index.tolist()
    top_games = synergy_df.nlargest(3, "games").index.tolist()

    seen: set[int] = set()
    ordered: list[int] = []
    for idx in top_lift + bot_lift + top_games:
        if idx not in seen:
            seen.add(idx)
            ordered.append(idx)
    return ordered


def _annotate_points(
    ax: plt.Axes,
    df: pd.DataFrame,
    indices: list[int],
    x_col: str,
    y_vals: pd.Series,
) -> None:
    """Annotate selected scatter points with subtle alternating offsets."""
    offsets = [(6, 6), (6, -10), (-6, 6), (-6, -10)]
    for i, idx in enumerate(indices):
        row = df.loc[idx]
        dx, dy = offsets[i % len(offsets)]
        ha = "left" if dx >= 0 else "right"
        ax.annotate(
            str(row["duo"]),
            xy=(float(row[x_col]), float(y_vals.loc[idx])),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8,
            ha=ha,
            alpha=0.9,
        )


def plot_lift_scatter(synergy_df: pd.DataFrame, pair_label: str, out_path: Path) -> bool:
    """Plot Games Played Together (log scale) vs. Smoothed Synergy Lift, colored by combined GD@15."""
    if synergy_df.empty:
        return False

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    y_vals = synergy_df["smoothed_lift"] * 100.0
    gd15 = pd.to_numeric(synergy_df["avg_combined_gd15"], errors="coerce")

    if gd15.notna().any():
        norm = _make_diverging_norm(gd15, center=0.0)
        scatter = ax.scatter(
            synergy_df["games"],
            y_vals,
            c=gd15.fillna(0.0),
            cmap="RdBu",
            norm=norm,
            s=65,
            alpha=0.85,
            edgecolors="#1f2937",
            linewidths=0.6,
        )
        cbar = fig.colorbar(scatter, ax=ax)
        cbar.set_label("Avg Combined Gold Diff @ 15")
    else:
        ax.scatter(
            synergy_df["games"],
            y_vals,
            color="#2563eb",
            s=65,
            alpha=0.85,
            edgecolors="#1f2937",
            linewidths=0.6,
        )

    ax.axhline(0.0, color="#4b5563", linestyle="--", linewidth=1.1, label="0% Lift (Expected Baseline)")
    _configure_games_log_xaxis(ax, synergy_df["games"])
    _annotate_points(ax, synergy_df, _select_standout_indices(synergy_df), "games", y_vals)

    ax.set_title(f"{pair_label}: Games Together vs. Smoothed Synergy Lift", fontsize=13, fontweight="bold")
    ax.set_xlabel("Games Played Together (log scale)")
    ax.set_ylabel("Smoothed Synergy Lift (Percentage Points)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def plot_wr_scatter(synergy_df: pd.DataFrame, pair_label: str, out_path: Path) -> bool:
    """Plot Games Played Together (log scale) vs. Actual Winrate, colored by Smoothed Synergy Lift."""
    if synergy_df.empty:
        return False

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    y_vals = synergy_df["actual_wr"] * 100.0
    lift_pct = synergy_df["smoothed_lift"] * 100.0
    norm = _make_diverging_norm(lift_pct, center=0.0)

    scatter = ax.scatter(
        synergy_df["games"],
        y_vals,
        c=lift_pct,
        cmap="coolwarm",
        norm=norm,
        s=65,
        alpha=0.85,
        edgecolors="#1f2937",
        linewidths=0.6,
    )
    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label("Smoothed Synergy Lift (pp)")

    ax.axhline(50.0, color="#4b5563", linestyle="--", linewidth=1.1, label="50% Winrate")
    _configure_games_log_xaxis(ax, synergy_df["games"])
    _annotate_points(ax, synergy_df, _select_standout_indices(synergy_df), "games", y_vals)

    ax.set_title(f"{pair_label}: Games Together vs. Actual Winrate", fontsize=13, fontweight="bold")
    ax.set_xlabel("Games Played Together (log scale)")
    ax.set_ylabel("Actual Winrate (%)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def plot_synergy_heatmap(
    synergy_df: pd.DataFrame,
    pair_label: str,
    out_path: Path,
    top_k: int = 10,
) -> bool:
    """Plot a Top-K x Top-K Smoothed Synergy Lift heatmap."""
    if synergy_df.empty:
        return False

    top_a = (
        synergy_df.groupby("champion_a")["games"]
        .sum()
        .nlargest(top_k)
        .index.tolist()
    )
    top_b = (
        synergy_df.groupby("champion_b")["games"]
        .sum()
        .nlargest(top_k)
        .index.tolist()
    )

    sub = synergy_df.loc[
        synergy_df["champion_a"].isin(top_a) & synergy_df["champion_b"].isin(top_b)
    ].copy()
    if sub.empty:
        return False

    sub["lift_pct"] = sub["smoothed_lift"] * 100.0
    lift_mat = sub.pivot(index="champion_a", columns="champion_b", values="lift_pct").reindex(
        index=top_a, columns=top_b
    )
    games_mat = sub.pivot(index="champion_a", columns="champion_b", values="games").reindex(
        index=top_a, columns=top_b
    )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cmap = plt.get_cmap("RdBu").with_extremes(bad="#e5e7eb")
    norm = _make_diverging_norm(pd.Series(lift_mat.to_numpy().ravel()), center=0.0)

    fig_w = max(8.0, 0.9 * len(top_b) + 2.5)
    fig_h = max(6.0, 0.65 * len(top_a) + 2.0)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    masked = lift_mat.to_numpy(dtype=float)
    im = ax.imshow(masked, cmap=cmap, norm=norm, aspect="auto")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Smoothed Synergy Lift (pp)")

    ax.set_xticks(range(len(top_b)))
    ax.set_xticklabels(top_b, rotation=35, ha="right")
    ax.set_yticks(range(len(top_a)))
    ax.set_yticklabels(top_a)

    max_abs = max(abs(norm.vmin), abs(norm.vmax), 1e-6)
    for r_idx in range(len(top_a)):
        for c_idx in range(len(top_b)):
            val = masked[r_idx, c_idx]
            n_val = games_mat.iloc[r_idx, c_idx]
            if pd.notna(val) and pd.notna(n_val):
                text_color = "#ffffff" if abs(val) > 0.6 * max_abs else "#111827"
                ax.text(
                    c_idx,
                    r_idx,
                    f"{val:+.1f}%\n(n={int(n_val)})",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=text_color,
                )

    ax.set_title(f"{pair_label}: Top-{len(top_a)} × Top-{len(top_b)} Synergy Lift Heatmap", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True
