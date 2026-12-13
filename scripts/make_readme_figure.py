"""Draw the README figure: one stop or two at the 2025 Hungarian Grand Prix.

Writes docs/hungary_2025_strategy_light.png and _dark.png (GitHub shows the one
that matches the reader's theme). Everything is computed from the simulator,
so re-running this script keeps the figure in sync with the model.

Run: uv run python scripts/make_readme_figure.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager

from tyre_strategy.strategy import (
    actual_strategies, all_strategies, fit_race_model, load_race, race_time,
)

OUT = Path(__file__).resolve().parents[1] / "docs"
YEAR, RACE = 2025, "Hungaroring"
WINNER = "NOR"

# Tokens. Curve colours are the validated categorical blue (light/dark);
# the sweet-spot window is a tint of the same blue.
THEMES = {
    "light": {
        "surface": "#ffffff", "ink": "#14171c", "ink2": "#5a6170",
        "grid": "#eceef1", "axis": "#c9ced6", "series": "#257de0", "window_alpha": 0.10,
    },
    # GitHub's dark page colour, so the image blends in
    "dark": {
        "surface": "#0d1117", "ink": "#eef0f3", "ink2": "#9aa3b2",
        "grid": "#1f252e", "axis": "#3a424e", "series": "#338ced", "window_alpha": 0.18,
    },
}

# Within this many seconds of the fastest plan counts as the sweet spot
SWEET_SPOT_SECONDS = 1.0


def pick_font(*candidates: str) -> str:
    installed = {f.name for f in font_manager.fontManager.ttflist}
    return next((name for name in candidates if name in installed), "DejaVu Sans")


def compute():
    raw, clean = load_race(YEAR, RACE)
    model = fit_race_model(raw, clean)
    best = all_strategies(model).iloc[0]

    # One tyre change: start on mediums (as every lead-lap finisher did), then hards
    n = model.total_laps
    laps = [
        p for p in range(5, n - 4)
        if p <= model.max_stint["MEDIUM"] and n - p <= model.max_stint["HARD"]
    ]
    delta = [race_time(model, [("MEDIUM", p), ("HARD", n - p)]) - best["Time"] for p in laps]

    winner = actual_strategies(raw).set_index("Driver").loc[WINNER, "Strategy"]
    winner_lap = int(winner.split(" - ")[0][1:])
    return model, best, laps, delta, winner_lap


def draw(theme: str, model, best, laps, delta, winner_lap) -> Path:
    c = THEMES[theme]
    body = pick_font("Avenir Next", "Avenir", "Helvetica Neue")
    plt.rcParams.update({"font.family": body, "font.size": 9})

    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=200)
    fig.patch.set_facecolor(c["surface"])
    ax.set_facecolor(c["surface"])
    top = max(delta)

    # Sweet spot: laps within SWEET_SPOT_SECONDS of the fastest plan
    sweet = [p for p, d in zip(laps, delta) if d <= SWEET_SPOT_SECONDS]
    lo, hi = sweet[0] - 0.5, sweet[-1] + 0.5
    ax.axvspan(lo, hi, color=c["series"], alpha=c["window_alpha"], linewidth=0, zorder=1)
    ax.text((lo + hi) / 2, top + 1.6, f"Sweet spot:\nlaps {sweet[0]}–{sweet[-1]}",
            ha="center", va="bottom", color=c["ink"], fontsize=10, fontweight="demibold",
            linespacing=1.05)
    ax.text((lo + hi) / 2, top + 1.3, "less than 1 second\nslower than the\nfastest plan",
            ha="center", va="top", color=c["ink2"], fontsize=8.5, linespacing=1.05)

    # Reference: the fastest plan (two tyre changes)
    first, second = (int(x) for x in best["PitLaps"])
    ax.axhline(0, color=c["ink2"], linewidth=0.9, linestyle=(0, (4, 3)), zorder=2)
    ax.text(laps[0], -0.45, f"Fastest plan: change tyres twice (laps {first} and {second})",
            ha="left", va="top", color=c["ink2"], fontsize=9)

    # The curve
    ax.plot(laps, delta, color=c["series"], linewidth=2.0, solid_capstyle="round", zorder=3)

    # Why the curve has this shape, in plain words
    ax.text(laps[0] + 5.0, top - 0.6,
            "Too early: the second set of tyres\nhas to last too long and slows\ndown near the end",
            ha="left", va="top", color=c["ink2"], fontsize=9, linespacing=1.05)
    ax.text(laps[-1], delta[-1] + 3.2,
            "Too late: the first\nset of tyres is\nalready worn out",
            ha="right", va="bottom", color=c["ink2"], fontsize=9, linespacing=1.05)

    # What the winner did
    j = laps.index(winner_lap)
    wx, wy = laps[j], delta[j]
    ax.scatter([wx], [wy], s=46, facecolor=c["surface"], edgecolor=c["series"],
               linewidth=2.0, zorder=4)
    ax.annotate(f"Norris changed tyres\nonce, on lap {wx}, and won",
                xy=(wx, wy), xytext=(wx - 4.2, wy + 5.0), ha="center", va="bottom",
                color=c["ink"], fontsize=9.5, linespacing=1.05,
                arrowprops={"arrowstyle": "-", "color": c["ink2"], "linewidth": 0.8,
                            "shrinkA": 2, "shrinkB": 5})

    # Axes: quiet
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(c["axis"])
    ax.tick_params(colors=c["ink2"], length=0, pad=6, labelsize=10)
    ax.grid(axis="y", color=c["grid"], linewidth=0.7, zorder=0)
    ax.set_xlim(laps[0] - 1, laps[-1] + 1)
    ax.set_ylim(-2.2, top + 5.2)
    ticks = list(range(0, int(top) + 1, 5))
    ax.set_yticks(ticks, ["0"] + [f"+{t} s" for t in ticks[1:]])
    ax.set_xlabel(f"Lap of the tyre change (the race has {model.total_laps} laps)",
                  color=c["ink2"], labelpad=8, fontsize=9.5)
    ax.set_ylabel("Time lost over the race", color=c["ink2"], labelpad=8, fontsize=9.5)

    # Header
    fig.text(0.025, 0.968, f"Hungarian Grand Prix {YEAR}",
             color=c["ink2"], fontsize=10.5, fontweight="medium", va="top")
    fig.text(0.025, 0.915, "When to change tyres mattered more than how often",
             color=c["ink"], fontsize=15, fontweight="demibold", va="top")
    fig.text(0.025, 0.845,
             "Time a driver loses over the race by changing tyres once, depending on the lap.\n"
             "0 is the fastest plan. Simulated from the tyre wear measured in this race.",
             color=c["ink2"], fontsize=9.5, va="top", linespacing=1.1)
    fig.text(0.025, 0.018, "Data: OpenF1",
             color=c["ink2"], fontsize=7.5, va="bottom")

    fig.subplots_adjust(left=0.105, right=0.975, top=0.735, bottom=0.17)
    OUT.mkdir(exist_ok=True)
    path = OUT / f"hungary_{YEAR}_strategy_{theme}.png"
    fig.savefig(path, facecolor=c["surface"])
    plt.close(fig)
    return path


def main() -> None:
    data = compute()
    for theme in THEMES:
        print(draw(theme, *data))


if __name__ == "__main__":
    main()
