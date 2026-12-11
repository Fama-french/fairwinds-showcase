"""Regenerate the report's charts:  python figures/make_figures.py   (needs matplotlib)

Every number below is a measured result from the project's backtests and real-results checks (sources noted
per chart in the report). Nothing is simulated.
"""

from pathlib import Path

import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
BG, PANEL, TEXT, MUTED, GRID = "#050505", "#0E1013", "#F5F7FA", "#8C96A3", "#262A31"
BLUE, AMBER = "#338ced", "#d28e05"          # validated: dark surface, CVD-safe pair

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 12, "text.color": TEXT, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": TEXT, "axes.edgecolor": GRID, "figure.facecolor": PANEL,
    "axes.facecolor": PANEL, "savefig.facecolor": PANEL,
})


def finish(ax, title, note):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_title(title, loc="left", fontsize=15, fontweight="bold", pad=14)
    ax.figure.text(0.01, 0.01, note, color=MUTED, fontsize=9.5, ha="left", va="bottom")


def freshness():
    labels = ["Price seen yesterday", "1 week old", "2 weeks old", "1 month old", "No recent price"]
    vals = [82, 51, 41, 36, 16]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    y = range(len(labels))[::-1]
    ax.barh(list(y), vals, color=BLUE, height=0.62)
    for yi, v in zip(y, vals):
        inside = abs(v - 53.4) < 8          # keep the label clear of the dashed reference line
        ax.text(v - 1.2 if inside else v + 1, yi, f"{v}%", va="center", ha="right" if inside else "left",
                color=TEXT, fontsize=12, fontweight="bold")
    ax.axvline(53.4, color=AMBER, lw=2, ls=(0, (4, 3)))
    ax.text(55, 1.5, "ReLU network with week-old prices: 53.4%\n(\"reuse the last price\": 53.3%)", color=AMBER,
            fontsize=10, va="center")
    ax.set_yticks(list(y), labels)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Real price within ±10% of the prediction, trips 1–3 months ahead")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    finish(ax, "Freshness of the last price seen sets the ceiling, not the model",
           "Test: Jul–Nov 2026 (never seen in training), 3.96 M public fares. Source: price-engine/docs/price-model-results.md")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "price-freshness.png", dpi=180)


def scoreboard():
    rows = [  # (label, measured %, target % or None)
        ("Real Nov-2026 routes we predicted (4 months ahead)", 96.6, 95),
        ("Predicted routes that really flew", 95.7, 95),
        ("Real non-stops we list (Google Flights check)", 100, 95),
        ("Fastest real door-to-door trip in our top 5", 97.2, 95),
        ("Cheapest real price inside our price range", 81.5, 80),
        ("Departure times shown as sure: within 30 min", 88.2, 80),
        ("Any departure time within 30 min, 3 months ahead", 69.2, 80),
        ("Typical fare within 20% of one day's real price", 48.5, None),
    ]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    y = list(range(len(rows)))[::-1]
    ax.barh(y, [r[1] for r in rows], color=BLUE, height=0.6)
    for yi, (_, v, t) in zip(y, rows):
        ax.text(v + 1, yi, f"{v:g}%", va="center", color=TEXT, fontsize=11.5, fontweight="bold")
        if t:
            ax.plot([t, t], [yi - 0.38, yi + 0.38], color=AMBER, lw=3, solid_capstyle="butt")
    ax.plot([], [], color=AMBER, lw=3, label="target")
    ax.legend(loc="lower right", frameon=False, labelcolor=TEXT, fontsize=10, bbox_to_anchor=(1.0, -0.02))
    ax.set_yticks(y, [r[0] for r in rows], fontsize=10.5)
    ax.set_xlim(0, 112)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    finish(ax, "What the engine gets right, and what it doesn't",
           "Out-of-sample checks, Nov 2026: Nov schedules (~4,300 routes, 101 airports); "
           "Google Flights via SerpApi on 36–39 test trips.")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "scoreboard.png", dpi=180)


def searches():
    labels = ["Check every scenario live", "Predict first, check top 5\n(round trip)", "This demo: top 5 in one\nmulti-airport search (1 date, one way)"]
    vals = [864, 10, 1]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    y = [2, 1, 0]
    ax.barh(y, vals, color=[MUTED, BLUE, BLUE], height=0.6)
    notes = ["864 searches · $8.64 per user search", "10 searches · $0.10", "1 search · $0.01"]
    for yi, v, n in zip(y, vals, notes):
        ax.text(v + 10, yi, n, va="center", color=TEXT, fontsize=11.5, fontweight="bold")
    ax.set_yticks(y, labels, fontsize=11)
    ax.set_xlim(0, 1320)
    ax.set_xlabel("Live price searches for one flexible trip (New Haven → Chicago, 4 weekends)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    finish(ax, "Predict first, check last: 86× fewer paid searches",
           "19 airports × 73 routings × 12 date windows = 876 scenarios over 36 airport pairs. "
           "Price per search: SerpApi, $150 / 15,000.")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "searches.png", dpi=180)


if __name__ == "__main__":
    freshness()
    scoreboard()
    searches()
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
