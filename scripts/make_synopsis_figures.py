"""Generate the synopsis-specific figures (architecture, results)."""
from __future__ import annotations

import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = pathlib.Path("docs/charts")
OUT.mkdir(parents=True, exist_ok=True)

PRIMARY = "#2E7D32"
DARK = "#1B5E20"
ACCENT = "#E8A33D"
TEAL = "#00897B"
GREY = "#B0BEC5"
TEXT = "#1F2A24"
MUTED = "#6B7A6F"
GRID = "#DCE4DC"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.edgecolor": GRID, "text.color": TEXT,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "svg.fonttype": "path",
})


def finish(fig, name: str) -> None:
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  docs/charts/{name}.png")


# ==========================================================================
# Figure: system architecture
# ==========================================================================
def fig_architecture() -> None:
    fig, ax = plt.subplots(figsize=(12.5, 9.2))
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 11.6)
    ax.axis("off")

    def box(x, y, w, h, text, colour, textcolour="white", size=9.3, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                                    facecolor=colour, edgecolor="none"))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=size, color=textcolour,
                fontweight="bold" if bold else "normal", linespacing=1.35)

    def arrow(x, y1, y2):
        ax.add_patch(FancyArrowPatch((x, y1), (x, y2), arrowstyle="-|>",
                                     mutation_scale=13, color=MUTED, linewidth=1.3))

    # Column headings
    ax.text(3.1, 11.15, "ENGINE 1 — FIELD AGRONOMY", ha="center", fontsize=11.5,
            fontweight="bold", color=DARK)
    ax.text(9.4, 11.15, "ENGINE 2 — GREENHOUSE CONTROL", ha="center", fontsize=11.5,
            fontweight="bold", color=TEAL)

    left = [
        ("6 source datasets\n(soil, weather, NDVI, water, yield, pest)", PRIMARY, 10.05),
        ("Schema validation · dtype coercion\nrange & domain checks", "#43A047", 8.95),
        ("Cleaning: group-median / KNN / MICE imputation\nIQR + z-score outlier treatment", "#66BB6A", 7.85),
        ("Star-schema merge on field_id\n+ cross-source consistency check", "#81C784", 6.75),
        ("Target derivation\nrisk · crop · yield attainment", "#A5D6A7", 5.65),
        ("Feature engineering\n10 raw → 31 model features", "#C8E6C9", 4.55),
    ]
    for text, colour, y in left:
        box(0.45, y, 5.3, 0.86, text, colour,
            "white" if colour in (PRIMARY, "#43A047") else TEXT)

    right = [
        ("4 real public feeds\n(Open-Meteo · Energy-Charts · Yahoo)", TEAL, 10.05),
        ("Hourly merge on UTC index\n+ provenance registration", "#26A69A", 8.95),
        ("Physics simulator\nenergy · vapour · CO₂ balance + growth", "#4DB6AC", 7.85),
        ("Economics\ntariffs · revenue · carbon", "#80CBC4", 6.75),
        ("Optimiser\n16-variable margin maximisation", "#B2DFDB", 5.65),
        ("Control schedule\nheating · lighting · CO₂ · screen", "#E0F2F1", 4.55),
    ]
    for text, colour, y in right:
        box(6.75, y, 5.3, 0.86, text, colour,
            "white" if colour in (TEAL, "#26A69A") else TEXT)

    for _, _, y in left[:-1]:
        arrow(3.1, y, y - 0.24)
    for _, _, y in right[:-1]:
        arrow(9.4, y, y - 0.24)

    # Model heads
    box(0.45, 3.15, 1.62, 0.9, "Risk\nclassifier", DARK, bold=True)
    box(2.24, 3.15, 1.73, 0.9, "Crop\nrecommender", DARK, bold=True)
    box(4.14, 3.15, 1.61, 0.9, "Yield\nregressor", DARK, bold=True)
    for x in (1.26, 3.1, 4.94):
        arrow(x, 4.55, 4.11)

    # Shared platform
    box(0.45, 1.75, 11.6, 0.95,
        "SHARED STREAMLIT PLATFORM   ·   domain switcher   ·   live diagnostic   ·   simulation studio   ·   data explorer   ·   audit & reports",
        "#37474F", size=8.0, bold=True)
    for x in (1.26, 3.1, 4.94):
        arrow(x, 3.15, 2.74)
    arrow(9.4, 4.49, 2.74)

    ax.text(6.25, 1.25,
            "Shared core:  provenance registry (measured / modelled / derived)   ·   logging   ·   shared band-penalty rule engine   ·   evaluation harness",
            ha="center", fontsize=8.8, color=MUTED)

    plaintext = (
        "Engine 1 predicts (3 supervised heads).  Engine 2 simulates then optimises (deterministic physics). "
        "Only Engine 1 uses machine learning in the inference path."
    )
    ax.text(6.25, 0.75, plaintext, ha="center", fontsize=8.8, color=MUTED, style="italic")

    ax.set_title("System architecture — two engines on one shared platform",
                 fontsize=14, fontweight="bold", pad=14)
    finish(fig, "06_architecture")


# ==========================================================================
# Figure: field engine performance
# ==========================================================================
def fig_field_performance() -> None:
    rows = [
        ("Crop — ROC-AUC (OvR)", 0.958, PRIMARY),
        ("Risk — ROC-AUC (OvR)", 0.888, PRIMARY),
        ("Yield — R²", 0.847, TEAL),
        ("Crop — accuracy", 0.731, PRIMARY),
        ("Risk — accuracy", 0.730, PRIMARY),
        ("Risk — macro-F1", 0.730, PRIMARY),
        ("Crop — macro-F1", 0.692, PRIMARY),
    ]
    labels = [r[0] for r in rows]
    values = [r[1] for r in rows]
    colours = [r[2] for r in rows]

    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    bars = ax.barh(labels, values, color=colours, height=0.6, zorder=3)
    for bar, value in zip(bars, values):
        ax.text(value + 0.012, bar.get_y() + bar.get_height() / 2, f"{value:.3f}",
                va="center", fontsize=11.5, fontweight="bold", zorder=6,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.4))

    ax.axvline(0.879, color=DARK, linestyle="--", linewidth=1.6, zorder=4)
    ax.text(0.885, 6.05, "crop label ceiling 0.879", color=DARK, fontsize=9.5,
            fontweight="bold", va="center", ha="left", zorder=6,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.4))

    ax.set_xlim(0, 1.06)
    ax.set_xlabel("Score (held-out test set, n = 840)")
    ax.set_title("Engine 1 — measured performance of the three model heads",
                 fontsize=13, fontweight="bold", pad=14)
    ax.xaxis.grid(True, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    finish(fig, "07_field_performance")


# ==========================================================================
# Figure: greenhouse optimisation results
# ==========================================================================
def fig_greenhouse_results() -> None:
    days = ["2024-12-12\n(107–873 €/MWh)", "2025-03-19\n(−1–226 €/MWh)",
            "2025-07-15\n(7–120 €/MWh)", "2025-10-08\n(86–195 €/MWh)"]
    baseline = [-0.775, -0.048, 0.231, -0.055]
    optimised = [-0.276, 0.105, 0.273, 0.051]
    gains = ["+64 %", "+318 %", "+18 %", "+192 %"]

    fig, ax = plt.subplots(figsize=(11, 5.2))
    x = range(len(days))
    width = 0.36

    ax.bar([i - width / 2 for i in x], baseline, width, label="Conventional policy",
           color=GREY, zorder=3)
    ax.bar([i + width / 2 for i in x], optimised, width, label="Optimised dispatch",
           color=ACCENT, zorder=3)
    ax.axhline(0, color="#546E7A", linewidth=1.2, zorder=4)

    for i, (b, o, g) in enumerate(zip(baseline, optimised, gains)):
        top = max(b, o)
        ax.text(i, top + 0.035, g, ha="center", fontsize=11.5, fontweight="bold",
                color=DARK)

    ax.set_xticks(list(x))
    ax.set_xticklabels(days, fontsize=9)
    ax.set_ylabel("Gross margin (EUR / m² / day)")
    ax.set_title("Engine 2 — margin before and after optimisation, four real price days",
                 fontsize=13, fontweight="bold", pad=14)
    ax.legend(frameon=False, loc="lower right", fontsize=10)
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.text(0.5, -0.05,
             "Gains scale with intraday price volatility. The absolute gain on the +318 % day is EUR 0.153/m²/day.",
             ha="center", fontsize=8.6, color=MUTED, style="italic")
    finish(fig, "08_greenhouse_results")


if __name__ == "__main__":
    print("Generating synopsis figures...")
    fig_architecture()
    fig_field_performance()
    fig_greenhouse_results()
    print("done")
