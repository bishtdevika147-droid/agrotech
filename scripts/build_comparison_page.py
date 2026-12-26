"""Assemble the comparison charts into one self-contained HTML page."""
from __future__ import annotations

import pathlib
import re

CHARTS = pathlib.Path("docs/charts")
OUT = pathlib.Path("docs/comparison_charts.html")

SECTIONS = [
    {
        "file": "01_label_noise_experiment",
        "kicker": "Study A · the strongest result",
        "title": "The 99 % headline measures the dataset, not the model",
        "body": """The widely cited ~99.5 % crop-recommendation accuracy is not a fair comparison
        point. Running the <em>same</em> XGBoost on the <em>same</em> 31 features with only the
        label definition changed moves accuracy by <strong>+12.0 percentage points</strong> — from
        74.2 % to 86.2 %. The shipped label deliberately deviates 12 % of rows to the
        second- or third-best crop, which caps achievable accuracy at <strong>87.9 %</strong>.
        The Kaggle benchmark's classes are near-linearly separable because each crop's features
        are drawn from a tight distribution around its own optimum. The number reflects dataset
        construction, not algorithm quality.""",
    },
    {
        "file": "02_capability_matrix",
        "kicker": "Study B · capability coverage",
        "title": "Unique in the economic layer, behind in the physical layer",
        "body": """GreenLight and GreenLightPlus model the greenhouse better than this work does —
        dehumidification, cultivar parameters, sub-hourly dynamics, and validation against
        measured heat requirements. What this work adds sits below the divider: real day-ahead
        prices, grid-carbon awareness, multi-zone economic optimisation and a deployable
        interface. Those are capabilities none of the comparators offer, and they answer a
        different question.""",
    },
    {
        "file": "03_measurement_rigour",
        "kicker": "Study A · measurement honesty",
        "title": "Six of six evaluation controls versus none",
        "body": """The published benchmark reports held-out accuracy. This work additionally
        reports the label ceiling, macro-F1, one-vs-rest AUC, per-class precision and recall,
        a leakage test suite, and a cross-process reproducibility test. On reported accuracy the
        benchmark wins; on the ability to <em>audit</em> the claim, it loses outright.""",
    },
    {
        "file": "04_energy_savings",
        "kicker": "Study C · energy cost",
        "title": "Comparable, not superior — and the percentage needs a caveat",
        "body": """The MPC literature reports 12–30 % energy savings against rule-based control.
        This work spans 10–82 % on real Dutch prices. The upper bound arrives on
        high-volatility days, where a percentage of a near-negative baseline is arithmetically
        dramatic and economically small: the absolute saving on the best day is roughly
        <strong>€0.15/m²/day</strong>. The honest claim is <em>comparable</em>, measured on real
        market data rather than a simulation.""",
    },
    {
        "file": "05_validation_gap",
        "kicker": "State this first",
        "title": "Where the established systems are simply ahead",
        "body": """Every system above has years of accumulated validation evidence and a far wider
        crop catalogue; this work has neither. It has never been validated against a real
        greenhouse. Volunteering this before anyone asks is what makes the other four charts
        credible rather than promotional.""",
    },
]


def inline_svg(name: str) -> str:
    """Read an SVG and strip the XML prolog so it can be embedded inline."""
    text = (CHARTS / f"{name}.svg").read_text(encoding="utf-8")
    text = re.sub(r"<\?xml[^>]*\?>", "", text)
    text = re.sub(r"<!DOCTYPE[^>]*>", "", text)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    # Let the SVG scale to its container.
    text = text.replace("<svg ", '<svg style="width:100%;height:auto" ', 1)
    return text.strip()


cards = []
for index, section in enumerate(SECTIONS, start=1):
    svg = inline_svg(section["file"])
    cards.append(f"""
      <section class="card">
        <div class="kicker">{section["kicker"]}</div>
        <h2>{index}. {section["title"]}</h2>
        <div class="figure">{svg}</div>
        <p class="body">{section["body"]}</p>
      </section>""")

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AgroTech — Comparative Study</title>
<style>
  :root {{
    --primary: #2E7D32;
    --primary-dark: #1B5E20;
    --accent: #E8A33D;
    --text: #1F2A24;
    --muted: #6B7A6F;
    --line: #E4EAE4;
    --bg: #F5F7F3;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    line-height: 1.62;
    -webkit-font-smoothing: antialiased;
  }}
  .wrap {{ max-width: 1080px; margin: 0 auto; padding: 48px 24px 80px; }}

  header.hero {{
    background: linear-gradient(120deg, #1B5E20 0%, #2E7D32 48%, #00897B 100%);
    border-radius: 20px;
    padding: 40px 44px;
    color: #fff;
    box-shadow: 0 16px 40px rgba(27,94,32,0.24);
    margin-bottom: 40px;
  }}
  header.hero h1 {{
    margin: 0 0 10px;
    font-size: 2rem;
    font-weight: 700;
    letter-spacing: -0.02em;
  }}
  header.hero p {{ margin: 0; opacity: 0.93; font-size: 1rem; max-width: 62ch; }}
  .pills {{ margin-top: 20px; }}
  .pill {{
    display: inline-block;
    margin: 0 8px 8px 0;
    padding: 6px 14px;
    border-radius: 999px;
    background: rgba(255,255,255,0.17);
    font-size: 0.76rem;
    font-weight: 600;
    letter-spacing: 0.02em;
  }}

  .card {{
    background: #fff;
    border: 1px solid var(--line);
    border-radius: 18px;
    padding: 30px 34px 26px;
    margin-bottom: 26px;
    box-shadow: 0 3px 14px rgba(31,42,36,0.05);
  }}
  .kicker {{
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 8px;
  }}
  .card h2 {{
    margin: 0 0 20px;
    font-size: 1.28rem;
    font-weight: 700;
    color: var(--primary-dark);
    letter-spacing: -0.01em;
  }}
  .figure {{
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 14px;
    background: #fff;
    margin-bottom: 18px;
    overflow-x: auto;
  }}
  .figure svg {{ display: block; }}
  p.body {{ margin: 0; font-size: 0.95rem; color: #33403A; }}

  .note {{
    background: #FFFBF2;
    border-left: 5px solid var(--accent);
    border-radius: 12px;
    padding: 20px 24px;
    margin: 32px 0;
    font-size: 0.93rem;
  }}
  .note strong {{ color: #8A5A10; }}

  footer {{
    margin-top: 44px;
    padding-top: 22px;
    border-top: 1px solid var(--line);
    font-size: 0.82rem;
    color: var(--muted);
  }}
  footer a {{ color: var(--primary); text-decoration: none; }}
  footer a:hover {{ text-decoration: underline; }}
  footer ul {{ padding-left: 18px; margin: 10px 0 0; }}
  footer li {{ margin-bottom: 5px; }}

  @media (max-width: 680px) {{
    .wrap {{ padding: 24px 14px 56px; }}
    header.hero {{ padding: 26px 22px; border-radius: 14px; }}
    header.hero h1 {{ font-size: 1.45rem; }}
    .card {{ padding: 22px 18px; }}
  }}
  @media print {{
    body {{ background: #fff; }}
    .card {{ break-inside: avoid; box-shadow: none; }}
    header.hero {{ box-shadow: none; }}
  }}
</style>
</head>
<body>
<div class="wrap">

  <header class="hero">
    <h1>Comparative Study — AgroTech vs established systems</h1>
    <p>A fair comparison of the two AgroTech engines against DSSAT, APSIM, GreenLight,
    GreenLightPlus, greenhouse MPC research and the public crop-recommendation benchmark.
    Strengths first; the axes where this work loses are stated, not omitted.</p>
    <div class="pills">
      <span class="pill">1 controlled experiment</span>
      <span class="pill">14 capability axes</span>
      <span class="pill">6 evaluation controls</span>
      <span class="pill">Real market data</span>
    </div>
  </header>

  <div class="note">
    <strong>How to read this.</strong> The purpose is not to claim superiority — three of the
    systems compared here have decades of field validation that this work cannot match. The
    purpose is to show exactly where this work stands, with evidence, so the claims survive
    scrutiny. Every published figure is attributed in the sources below.
  </div>
{''.join(cards)}

  <footer>
    <strong>Sources</strong>
    <ul>
      <li>GreenLight — an open source greenhouse model with supplemental lighting, <em>Biosystems Engineering</em> (2020) —
        <a href="https://www.sciencedirect.com/science/article/pii/S1537511020300738">sciencedirect.com</a></li>
      <li>GreenLight documentation (Vanthoor 2011; Katzin 2021) —
        <a href="https://greenlight.readthedocs.io/en/latest/user/quick_start.html">greenlight.readthedocs.io</a></li>
      <li>GreenLightPlus — GreenLight coupled to EnergyPlus —
        <a href="https://github.com/greenpeer/GreenLightPlus">github.com/greenpeer/GreenLightPlus</a></li>
      <li>MPC versus relay control in a high-energy greenhouse, <em>Energies</em> 14(11):3353 —
        <a href="https://www.mdpi.com/1996-1073/14/11/3353">mdpi.com</a></li>
      <li>Data-driven robust MPC for greenhouse temperature, arXiv:1912.12666 —
        <a href="https://arxiv.org/pdf/1912.12666">arxiv.org</a></li>
      <li>Reinforcement learning versus MPC on greenhouse climate, arXiv:2303.06110 —
        <a href="https://arxiv.org/abs/2303.06110">arxiv.org</a></li>
      <li>Crop Recommendation Dataset, Kaggle —
        <a href="https://www.kaggle.com/datasets/mayurborkar/crop-recommendation-dataset">kaggle.com</a></li>
    </ul>
    <p style="margin-top:14px">Generated from <code>docs/COMPARATIVE_STUDY.md</code>.
    Figures produced by <code>scripts/make_comparison_charts.py</code>.</p>
  </footer>

</div>
</body>
</html>
"""

OUT.write_text(html, encoding="utf-8")
print(f"wrote {OUT}  ({OUT.stat().st_size / 1024:.0f} KB)")
