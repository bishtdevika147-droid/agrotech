"""Generate slide-ready comparative charts for the AgroTech engines.

Writes PNG (200 dpi) and SVG into docs/charts/. SVG is used to build the
self-contained comparison page.
"""
from __future__ import annotations

import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT = pathlib.Path("docs/charts")
OUT.mkdir(parents=True, exist_ok=True)

PRIMARY = "#2E7D32"
PRIMARY_DARK = "#1B5E20"
ACCENT = "#E8A33D"
MUTED = "#8A9A90"
GRID = "#DCE4DC"
TEXT = "#1F2A24"
GREY = "#B0BEC5"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT,
    "text.color": TEXT,
    "xtick.color": TEXT,
    "ytick.color": TEXT,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "svg.fonttype": "path",   # text becomes outlines: renders identically anywhere
})


def finish(fig, name: str) -> None:
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote docs/charts/{name}.png / .svg")


# ==========================================================================
# Fig 1 -- the label-noise experiment (the strongest result)
# ==========================================================================
def fig_label_noise() -> None:
    fig, ax = plt.subplots(figsize=(11, 5.6))

    labels = ["AgroTech\nshipped label (12% noise)",
              "AgroTech\nnoise-free label",
              "Kaggle benchmark\n(22 crops, noiseless)"]
    values = [74.17, 86.19, 99.55]
    colors = [ACCENT, PRIMARY, GREY]

    bars = ax.barh(labels, values, color=colors, height=0.5, zorder=3)
    for bar, value in zip(bars, values):
        # White backing so the dashed ceiling line cannot strike through a value.
        ax.text(value + 1.0, bar.get_y() + bar.get_height() / 2,
                f"{value:.1f}%", va="center", fontsize=13, fontweight="bold", zorder=6,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.6))

    # Ceiling line, labelled inside the axes at the top so it cannot collide
    # with the title.
    ax.axvline(87.9, color=PRIMARY_DARK, linestyle="--", linewidth=1.8, zorder=4)
    ax.text(89.0, 2.46, "label ceiling 87.9%", color=PRIMARY_DARK,
            fontsize=10, fontweight="bold", va="center", ha="left", zorder=6,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))

    # Uplift bracket, placed in the clear gap between the two AgroTech bars.
    ax.annotate("", xy=(86.19, 0.5), xytext=(74.17, 0.5),
                arrowprops=dict(arrowstyle="<|-|>", color=PRIMARY_DARK,
                                lw=1.8, shrinkA=0, shrinkB=0))
    ax.text(79.6, 0.5, "+12.0 pp", ha="center", va="bottom",
            fontsize=10.5, color=PRIMARY_DARK, fontweight="bold", zorder=6,
            bbox=dict(facecolor="white", edgecolor="none", pad=2.5))
    ax.text(79.6, 0.36, "from label definition alone", ha="center", va="top",
            fontsize=9, color=PRIMARY_DARK, style="italic", zorder=6,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))

    ax.set_xlim(0, 112)
    ax.set_ylim(-0.62, 2.72)
    ax.set_xlabel("Held-out accuracy (%)", fontsize=12)
    ax.set_title("The 99% crop-recommendation figure measures the dataset, not the model\n"
                 "Same XGBoost, same 31 features, same split — only the labels differ",
                 fontsize=13, fontweight="bold", pad=14)
    ax.xaxis.grid(True, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    finish(fig, "01_label_noise_experiment")


# ==========================================================================
# Fig 2 -- capability coverage matrix
# ==========================================================================
def fig_capability_matrix() -> None:
    systems = ["GreenLight", "GL-Plus", "MPC", "This work"]
    rows = [
        ("Dynamic greenhouse climate", [1, 1, 1, 1]),
        ("Supplemental lighting (LED/HPS)", [1, 1, 0.5, 1]),
        ("Thermal screen", [1, 1, 0.5, 1]),
        ("CO₂ enrichment", [1, 1, 1, 1]),
        ("Humidity & condensation", [1, 1, 0.5, 1]),
        ("Crop growth model", [1, 1, 0.5, 0.5]),
        ("Dehumidification / fogging", [1, 1, 1, 0]),
        ("Cultivar-specific parameters", [1, 1, 0, 0]),
        ("Validated against measured data", [1, 1, 1, 0]),
        ("Real day-ahead energy prices", [0, 0, 0, 1]),
        ("Grid carbon awareness", [0, 0, 0, 1]),
        ("Multi-zone economic optimisation", [0.5, 0.5, 0, 1]),
        ("Deployable interactive interface", [0, 0, 0, 1]),
        ("Open source", [1, 1, 0, 1]),
    ]

    fig, ax = plt.subplots(figsize=(12.5, 8.6))
    n_rows, n_cols = len(rows), len(systems)

    for r, (label, values) in enumerate(rows):
        y = n_rows - r - 1
        for c, value in enumerate(values):
            if value == 1:
                colour, symbol = PRIMARY, "✓"
            elif value == 0.5:
                colour, symbol = "#A5C9A5", "~"
            else:
                colour, symbol = "#F2F2F2", "–"
            ax.add_patch(Rectangle((c + 0.08, y + 0.12), 0.84, 0.76,
                                   facecolor=colour, edgecolor="white", linewidth=1.4))
            ax.text(c + 0.5, y + 0.5, symbol, ha="center", va="center",
                    fontsize=13, fontweight="bold",
                    color="white" if value == 1 else "#6B7A6F")

    for c, name in enumerate(systems):
        ax.text(c + 0.5, n_rows + 0.30, name, ha="center", va="bottom",
                fontsize=10.5, fontweight="bold",
                color=PRIMARY_DARK if c == 3 else TEXT)

    for r, (label, _) in enumerate(rows):
        emphasised = r >= 9
        ax.text(-0.18, n_rows - r - 0.5, label, ha="right", va="center",
                fontsize=10.5,
                fontweight="bold" if emphasised else "normal",
                color=PRIMARY_DARK if emphasised else TEXT)

    # Divider between what the comparators own and what this work adds.
    ax.plot([0, n_cols], [n_rows - 9, n_rows - 9], color=PRIMARY_DARK,
            linewidth=1.6, linestyle="--", clip_on=False)

    ax.set_xlim(-4.6, n_cols)
    ax.set_ylim(-0.2, n_rows + 1.0)
    ax.axis("off")
    ax.set_title("Capability coverage — where this work is unique, and where it is behind",
                 fontsize=13.5, fontweight="bold", pad=16)
    fig.text(0.5, -0.015,
             "✓ present    ~ partial    – absent.    "
             "Above the dashed line: the comparators own this ground.   "
             "Below: capabilities none of them offer.",
             ha="center", fontsize=9, color=MUTED)
    fig.text(0.5, -0.045,
             "GL-Plus = GreenLightPlus.  GreenLight and GreenLightPlus are stronger physical models; this work adds the economic layer.",
             ha="center", fontsize=8.5, color=MUTED, style="italic")
    finish(fig, "02_capability_matrix")


# ==========================================================================
# Fig 3 -- measurement rigour
# ==========================================================================
def fig_rigour() -> None:
    controls = ["Label ceiling\nreported", "Macro-F1\nreported", "One-vs-rest\nAUC reported",
                "Per-class\nprecision/recall", "Leakage tests\nin test suite",
                "Cross-process\nreproducibility test"]
    kaggle = [0, 0, 0, 0, 0, 0]
    agro = [1, 1, 1, 1, 1, 1]

    fig, ax = plt.subplots(figsize=(11, 4.6))
    x = range(len(controls))
    width = 0.36

    ax.bar([i - width / 2 for i in x], kaggle, width, label="Kaggle notebooks (typical)",
           color=GREY, zorder=3)
    ax.bar([i + width / 2 for i in x], agro, width, label="AgroTech engines",
           color=PRIMARY, zorder=3)

    for i, (k, a) in enumerate(zip(kaggle, agro)):
        ax.text(i + width / 2, a + 0.06, "✓", ha="center", fontsize=13,
                fontweight="bold", color=PRIMARY)
        ax.text(i - width / 2, k + 0.06, "–", ha="center", fontsize=12, color=MUTED)

    ax.set_xticks(list(x))
    ax.set_xticklabels(controls, fontsize=9.5)
    ax.set_ylim(0, 1.5)
    ax.set_yticks([])
    ax.legend(frameon=False, loc="upper left", fontsize=10)
    ax.set_title("Measurement rigour — 6 of 6 controls versus 0 of 6",
                 fontsize=13, fontweight="bold", pad=14)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    finish(fig, "03_measurement_rigour")


# ==========================================================================
# Fig 4 -- energy cost reduction
# ==========================================================================
def fig_savings() -> None:
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    rows = [
        ("MPC vs relay control\n(MDPI Energies, 2021)", 30, 30, GREY),
        ("Data-driven robust MPC\n(arXiv:1912.12666)", 12, 12, GREY),
        ("AgroTech — energy cost\n(real NL prices, 4 days)", 10, 82, ACCENT),
    ]
    for i, (label, low, high, colour) in enumerate(rows):
        y = len(rows) - i - 1
        if low == high:
            ax.barh(y, high, left=0, height=0.42, color=colour, zorder=3)
            ax.text(high + 1.2, y, f"{high}%", va="center", fontsize=12, fontweight="bold")
        else:
            ax.barh(y, high - low, left=low, height=0.42, color=colour, zorder=3)
            ax.barh(y, low, left=0, height=0.42, color=colour, alpha=0.35, zorder=3)
            ax.text(high + 1.2, y, f"{low}–{high}%", va="center", fontsize=12, fontweight="bold")

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=10)
    ax.set_xlim(0, 95)
    ax.set_xlabel("Reduction in energy cost (%)", fontsize=11.5)
    ax.set_title("Energy cost reduction — a like-for-like comparison\n"
                 "The literature's 12–30% sits inside this work's 10–82% band",
                 fontsize=13, fontweight="bold", pad=14)
    ax.xaxis.grid(True, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.text(0.5, -0.04,
             "Caveat: the 82% upper bound occurs on high-volatility days; the absolute saving is EUR 0.15/m2/day, not a large sum.",
             ha="center", fontsize=8.5, color=MUTED, style="italic")
    finish(fig, "04_energy_savings")


# ==========================================================================
# Fig 5 -- honest: validation and scope
# ==========================================================================
def fig_validation_gap() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3),
                                   gridspec_kw={"width_ratios": [1.15, 1]})

    systems = ["DSSAT", "APSIM", "GreenLight", "Kaggle set", "AgroTech"]
    years_validated = [40, 25, 12, 0, 0]
    colours = [GREY, GREY, GREY, "#D9D9D9", ACCENT]
    bars = ax1.barh(systems, years_validated, color=colours, height=0.5, zorder=3)
    for bar, value in zip(bars, years_validated):
        text = f"{value}+ yrs" if value else "0 — not validated"
        ax1.text(value + 0.7, bar.get_y() + bar.get_height() / 2, text,
                 va="center", fontsize=10.5,
                 fontweight="bold" if value == 0 else "normal",
                 color=ACCENT if value == 0 else TEXT)
    ax1.set_xlim(0, 52)
    ax1.set_xlabel("Years of accumulated validation evidence", fontsize=10.5)
    ax1.set_title("The gap this work must be honest about", fontsize=12,
                  fontweight="bold", pad=12)
    ax1.xaxis.grid(True, color=GRID, zorder=0)
    ax1.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax1.spines[side].set_visible(False)
    ax1.tick_params(axis="y", length=0)

    crops = ["DSSAT", "APSIM", "Kaggle set", "AgroTech"]
    counts = [30, 25, 22, 10]
    colours2 = [GREY, GREY, "#D9D9D9", ACCENT]
    bars2 = ax2.bar(crops, counts, color=colours2, width=0.55, zorder=3)
    for bar, value in zip(bars2, counts):
        ax2.text(bar.get_x() + bar.get_width() / 2, value + 0.6, str(value),
                 ha="center", fontsize=11, fontweight="bold")
    ax2.set_ylim(0, 35)
    ax2.set_ylabel("Crops modelled", fontsize=10.5)
    ax2.set_title("Scope", fontsize=12, fontweight="bold", pad=12)
    ax2.yaxis.grid(True, color=GRID, zorder=0)
    ax2.set_axisbelow(True)
    for side in ("top", "right"):
        ax2.spines[side].set_visible(False)
    ax2.tick_params(axis="x", labelsize=9.5)

    fig.suptitle("Where the established systems are simply ahead",
                 fontsize=13.5, fontweight="bold", y=1.02)
    fig.text(0.5, -0.06,
             "Stating this first is what makes the other four charts credible.",
             ha="center", fontsize=9, color=MUTED, style="italic")
    finish(fig, "05_validation_gap")


if __name__ == "__main__":
    print("Generating comparative charts...")
    fig_label_noise()
    fig_capability_matrix()
    fig_rigour()
    fig_savings()
    fig_validation_gap()
    print("done")
