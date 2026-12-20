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
    for series, color, label in (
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
            color=color,
            fontsize=10,
            fontweight="bold",
        )
    ax.set_xlabel("forecast horizon (hours)")
    ax.set_ylabel("score (USD/MWh)")
    title(ax, "Seasonal-naive skill against horizon", t)
    save(fig, "scores-by-horizon", mode)


# ---------------------------------------------------------------------------
# 4. The leaderboard: every model, identical folds
# ---------------------------------------------------------------------------
def _board():
    from nodal.backtest import RollingOrigin
    from nodal.iso import load_prices
    from nodal.leaderboard import run_leaderboard
    from nodal.models.baselines import SeasonalNaive
    from nodal.models.jump_diffusion import MeanRevertingJumpDiffusion
    from nodal.models.regime import RegimeSwitchingAR

    index, prices = load_prices("ERCOT", "HB_HOUSTON", "2026-01-01", "2026-04-01")
    board = run_leaderboard(
        prices,
        index,
        {
            "seasonal naive": SeasonalNaive(season=168),
            "jump diffusion": MeanRevertingJumpDiffusion(),
            "regime switching": RegimeSwitchingAR(),
        },
        RollingOrigin(horizon=24, initial=336),
        reference="seasonal naive",
    )
    return index, prices, board


def fig_leaderboard(mode):
    """Skill and calibration together, because one without the other misleads.

    CRPS rewards sharpness and accuracy at once, so a model can rank well on it
    while being badly overconfident. The coverage panel is what stops that
    passing unnoticed.
    """
    _, _, board = _board()
    rows = board.ranked()
    names = [e.name for e in rows]
    y = np.arange(len(rows))

    fig, axes, t = styled(mode, figsize=(7.6, 4.0), ncols=2, sharey=True)
    left, right = axes

    shades = [t["s1"] if e.name != board.reference else t["ink2"] for e in rows]
    left.barh(y, [e.crps for e in rows], color=shades, linewidth=0)
    for i, e in enumerate(rows):
        skill = board.skill(e)
        label = "reference" if e.name == board.reference else f"{skill:+.1%}"
        left.annotate(
            f"{e.crps:.2f}   {label}",
            xy=(e.crps, i),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=t["ink2"],
            fontsize=9,
        )
    left.set_yticks(y)
    left.set_yticklabels(names, fontsize=9)
    left.set_xlim(0, max(e.crps for e in rows) * 1.55)
    left.set_xlabel("CRPS (USD/MWh, lower is better)")
    left.grid(False, axis="y")
    # ranked() is best-first, and barh puts index zero at the bottom, so
    # invert to put the winner on top where a reader looks for it.
    left.invert_yaxis()
    title(left, "Skill against seasonal naive", t)

    cover = [100 * e.coverage_80 for e in rows]
    right.barh(y, cover, color=[t["s3"] if c >= 75 else t["s2"] for c in cover], linewidth=0)
    right.axvline(80.0, color=t["ink"], linewidth=1.4, linestyle="--")
    for i, c in enumerate(cover):
        # Right-aligned at a fixed position rather than trailing each bar:
        # a bar ending near the nominal line would otherwise print its label
        # straight through the line.
        right.annotate(
            f"{c:.1f}%",
            xy=(118, i),
            xytext=(0, 0),
            textcoords="offset points",
            va="center",
            ha="right",
            color=t["ink2"],
            fontsize=9,
        )
    right.set_xlim(0, 120)
    right.set_xlabel("coverage of the nominal 80% interval (%)")
    right.grid(False, axis="y")
    naive = next(e for e in rows if e.name == board.reference)
    title(right, f"Calibration - the baseline covers {100 * naive.coverage_80:.0f}%", t)
    save(fig, "leaderboard", mode)


# ---------------------------------------------------------------------------
# 5. What the structural models see that a baseline does not
# ---------------------------------------------------------------------------
def _caiso(node: str = "TH_NP15_GEN-APND", year: int = 2025):
    """A settled year of real CAISO day-ahead prices, through mkt.

    The figures that make a claim about how power prices behave are drawn from
    the market rather than from SyntheticSource. The synthetic one stays where
    it belongs - the quickstart, and the leaderboard example in the README,
    both of which exist to run without a network - but a figure captioned
    "two facts about a power price" has to be about prices somebody paid.

    mkt caches by request, so this is slow once and free afterwards.
    """
    from datetime import UTC, datetime

    from mkt import caiso

    series = caiso.load_lmp(
        node, datetime(year, 1, 1, tzinfo=UTC), datetime(year + 1, 1, 1, tzinfo=UTC)
    )
    values = np.asarray(series.values, dtype=float)
    index = series.timestamps.astype("datetime64[h]")
    keep = np.isfinite(values)
    return index[keep], values[keep]


def fig_price_structure(mode):
    """Two facts about a power price that a seasonal baseline cannot represent.

    It jumps, and the jumps revert. A model with heavy-tailed i.i.d.
    innovations matches the marginal distribution exactly and still produces a
    $3,000/MWh hour followed by another with the same probability as any
    other - which is not what a dispatch decision consumes.
    """
    from nodal.models.jump_diffusion import MeanRevertingJumpDiffusion
    from nodal.models.regime import RegimeSwitchingAR

    index, prices = _caiso()
    jd = MeanRevertingJumpDiffusion().fit(prices, index)
    summary = jd.summary()

    regime = RegimeSwitchingAR().fit(prices, index)
    prob = regime.regime_probability(prices, index)

    fig, axes, t = styled(mode, figsize=(7.6, 5.2), nrows=2, height_ratios=[1.3, 1])
    ax, ax2 = axes
    hours = np.arange(len(prices))
    ax.plot(hours, prices, color=t["ink2"], linewidth=0.7)
    # Linear, because the series no longer needs a log axis. It did when the
    # synthetic source added $900 one-period outliers to the price; now that
    # spikes are shocks to the mean-reverting state the range is about four
    # times the median, and a symlog axis with a $100 threshold put almost
    # the whole series in its linear region while implying otherwise.
    ax.set_xlabel("hour of 2025, CAISO NP15 day-ahead")
    ax.set_ylabel("USD/MWh")
    title(
        ax,
        f"Half-life {summary['half_life_hours']:.1f} h, "
        f"{summary['jumps_per_day']:.2f} jumps/day, "
        f"{100 * summary['upward_share']:.0f}% of them upward",
        t,
    )

    # The stressed regime fires in well under one percent of hours, so plotting
    # it over three months produces a few hairlines and communicates nothing.
    # Zoom on the largest spike instead: the question is whether the filter
    # switches *at* the event and decays afterwards, and that is only visible
    # at this scale.
    # The largest spike with room on both sides. Taking the global maximum
    # put the window at hour 11 of 2,160 and drew half a panel against a
    # caption promising a spike in the middle of one.
    half = 120
    interior = slice(half, len(prices) - half)
    peak = half + int(np.argmax(prices[interior]))
    lo, hi = peak - half, peak + half
    window = slice(lo, hi)
    local = np.arange(lo, hi)

    ax2.plot(local, prices[window], color=t["ink2"], linewidth=1.1, label="price")
    ax2.set_ylabel("USD/MWh")
    ax2.set_xlabel("hour of the sample")

    twin = ax2.twinx()
    twin.fill_between(
        local, 0.0, prob[window], color=t["s2"], alpha=0.35, linewidth=0, label="P(stressed)"
    )
    twin.set_ylim(0, 1)
    twin.set_ylabel("P(stressed)", color=t["s2"])
    twin.tick_params(colors=t["s2"], labelsize=9, length=3)
    twin.grid(False)
    for side in twin.spines.values():
        side.set_visible(False)

    share = float((prob > 0.5).mean())
    title(
        ax2,
        f"Filtered regime probability around the largest spike - "
        f"stressed in {share:.1%} of all hours",
        t,
    )
    save(fig, "price-structure", mode)


FIGURES = {
    "rolling-origin": fig_folds,
    "value-concentration": fig_concentration,
    "scores-by-horizon": fig_horizon,
    "leaderboard": fig_leaderboard,
    "price-structure": fig_price_structure,
}


def main():
    for name, fn in FIGURES.items():
        for mode in ("light", "dark"):
            fn(mode)
        print(f"  {name}")
    print(f"{len(FIGURES)} figures written to {OUT}")


if __name__ == "__main__":
    main()
