"""Regenerate every figure in the documentation.

    python docs/figures/make_figures.py

Each figure is written twice, once for a light background and once for a dark
one, because GitHub renders markdown in whichever theme the reader chose. The
markdown embeds them behind a ``<picture>`` element so the browser picks.

Every number plotted is computed by calling the library, never transcribed.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
# Deterministic element ids: without a fixed salt matplotlib derives SVG clip
# and glyph ids from a per-process random value, so identical figures differ
# byte-for-byte on every run.
matplotlib.rcParams["svg.hashsalt"] = "nodal-docs"

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path(__file__).parent

THEME = {
    "light": {
        "surface": "#fcfcfb",
        "ink": "#0b0b0b",
        "ink2": "#52514e",
        "grid": "#e1e0d9",
        "s1": "#2a78d6",
        "s2": "#eb6834",
        "s3": "#1baf7a",
    },
    "dark": {
        "surface": "#1a1a19",
        "ink": "#ffffff",
        "ink2": "#c3c2b7",
        "grid": "#2c2c2a",
        "s1": "#3987e5",
        "s2": "#d95926",
        "s3": "#199e70",
    },
}


def styled(mode, figsize=(7.2, 4.0), nrows=1, ncols=1, **kw):
    t = THEME[mode]
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, facecolor=t["surface"], **kw)
    for ax in np.atleast_1d(axes).ravel():
        ax.set_facecolor(t["surface"])
        ax.grid(True, color=t["grid"], linewidth=0.8, alpha=0.9)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(t["grid"])
        ax.tick_params(colors=t["ink2"], labelsize=9, length=3)
        ax.xaxis.label.set_color(t["ink2"])
        ax.yaxis.label.set_color(t["ink2"])
    return fig, axes, t


def save(fig, name, mode):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}-{mode}.svg", format="svg", metadata={"Date": None})
    plt.close(fig)


def title(ax, text, t):
    ax.set_title(text, color=t["ink"], fontsize=11, loc="left", pad=10)


def legend(ax, t, **kw):
    leg = ax.legend(frameon=False, fontsize=9, **kw)
    for text in leg.get_texts():
        text.set_color(t["ink2"])


from nodal.backtest import RollingOrigin, evaluate  # noqa: E402
from nodal.iso import load_prices  # noqa: E402
from nodal.models.baselines import SeasonalNaive  # noqa: E402

INDEX, PRICES = load_prices("ERCOT", "HB_HOUSTON", "2026-01-01", "2026-04-01")


# ---------------------------------------------------------------------------
# 1. What the splitter guarantees
# ---------------------------------------------------------------------------
def fig_folds(mode):
    splitter = RollingOrigin(horizon=24, initial=336, step=48, embargo=12)
    folds = list(splitter.split(1200))[:8]

    fig, ax, t = styled(mode, figsize=(7.2, 4.2))
    for i, fold in enumerate(folds):
        ax.barh(
            i,
            fold.train.stop - fold.train.start,
            left=fold.train.start,
            height=0.6,
            color=t["s1"],
            linewidth=0,
        )
        gap = fold.test.start - fold.train.stop
        if gap:
            ax.barh(
                i, gap, left=fold.train.stop, height=0.6, color=t["ink2"], alpha=0.35, linewidth=0
            )
        ax.barh(
            i,
            fold.test.stop - fold.test.start,
            left=fold.test.start,
            height=0.6,
            color=t["s2"],
            linewidth=0,
        )

    ax.annotate("train", xy=(120, len(folds) - 0.5), color=t["s1"], fontsize=10, fontweight="bold")
    ax.annotate("embargo", xy=(folds[0].train.stop - 60, -1.1), color=t["ink2"], fontsize=9)
    ax.annotate(
        "test",
        xy=(folds[0].test.start + 30, len(folds) - 0.5),
        color=t["s2"],
        fontsize=10,
        fontweight="bold",
    )
    ax.set_yticks(range(len(folds)))
    ax.set_yticklabels([f"fold {i + 1}" for i in range(len(folds))])
    ax.set_xlabel("period")
    ax.invert_yaxis()
    title(ax, "Expanding training window, fixed horizon, explicit embargo", t)
    save(fig, "rolling-origin", mode)


# ---------------------------------------------------------------------------
# 2. Where the value lives
# ---------------------------------------------------------------------------
def fig_concentration(mode):
    ordered = np.sort(PRICES)[::-1]
    share = np.cumsum(ordered) / ordered.sum()
    pct_hours = np.arange(1, len(ordered) + 1) / len(ordered) * 100

    fig, ax, t = styled(mode)
    ax.plot(pct_hours, share * 100, color=t["s1"], linewidth=2.0)
    ax.plot([0, 100], [0, 100], color=t["ink2"], linewidth=1.2, linestyle="--")
    ax.annotate(
        "if value were spread evenly",
        xy=(62, 62),
        xytext=(0, -18),
        textcoords="offset points",
        color=t["ink2"],
        fontsize=9,
        rotation=32,
    )

    for pct in (1.0, 5.0):
        idx = int(len(ordered) * pct / 100)
        ax.scatter([pct], [share[idx] * 100], s=42, color=t["s2"], zorder=5)
        ax.annotate(
            f"top {pct:g}% of hours\ncarry {share[idx] * 100:.0f}% of value",
            xy=(pct, share[idx] * 100),
            xytext=(14, -6),
            textcoords="offset points",
            color=t["s2"],
            fontsize=9,
        )
    ax.set_xlabel("hours, ranked by price (%)")
    ax.set_ylabel("cumulative share of total value (%)")
    title(ax, "A metric that averages over hours understates the hours that matter", t)
    save(fig, "value-concentration", mode)


# ---------------------------------------------------------------------------
# 3. Scores by forecast horizon
# ---------------------------------------------------------------------------
def fig_horizon(mode):
    horizons = [6, 12, 24, 48, 72]
    crps, p10, p90 = [], [], []
    for h in horizons:
        s = evaluate(
            PRICES,
            SeasonalNaive(season=168),
            RollingOrigin(horizon=h, initial=336),
            INDEX,
            n_scenarios=120,
        )
        crps.append(s["crps"])
        p10.append(s["pinball_10"])
        p90.append(s["pinball_90"])

    fig, ax, t = styled(mode)
    ax.plot(horizons, crps, color=t["s1"], linewidth=2.0, marker="o", markersize=5)
    ax.plot(horizons, p10, color=t["s2"], linewidth=2.0, marker="o", markersize=5)
    ax.plot(horizons, p90, color=t["s3"], linewidth=2.0, marker="o", markersize=5)
    for series, colour, label in (
        (crps, t["s1"], "CRPS"),
        (p10, t["s2"], "pinball q=0.10"),
        (p90, t["s3"], "pinball q=0.90"),
    ):
        ax.annotate(
            label,
            xy=(horizons[-1], series[-1]),
            xytext=(-6, 8),
            textcoords="offset points",
            ha="right",
            color=colour,
            fontsize=10,
            fontweight="bold",
        )
    ax.set_xlabel("forecast horizon (hours)")
    ax.set_ylabel("score (USD/MWh)")
    title(ax, "Seasonal-naive skill against horizon", t)
    save(fig, "scores-by-horizon", mode)


FIGURES = {
    "rolling-origin": fig_folds,
    "value-concentration": fig_concentration,
    "scores-by-horizon": fig_horizon,
}


def main():
    for name, fn in FIGURES.items():
        for mode in ("light", "dark"):
            fn(mode)
        print(f"  {name}")
    print(f"{len(FIGURES)} figures written to {OUT}")


if __name__ == "__main__":
    main()
