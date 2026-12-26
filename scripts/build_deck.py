"""Build a self-contained HTML slide deck summarising the project."""
from __future__ import annotations

import pathlib
import re

CHARTS = pathlib.Path("docs/charts")
OUT = pathlib.Path("docs/presentation.html")


def inline_svg(name: str) -> str:
    path = CHARTS / f"{name}.svg"
    if not path.exists():
        return f'<div class="missing">[missing figure: {name}]</div>'
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"<\?xml[^>]*\?>", "", text)
    text = re.sub(r"<!DOCTYPE[^>]*>", "", text)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    return text.replace("<svg ", '<svg class="fig" ', 1).strip()


SLIDES = [
    {
        "kind": "title",
        "title": "AgroTech",
        "subtitle": "A Two-Engine Agricultural Decision Platform",
        "line": "Precision Agriculture Diagnostics  ·  Greenhouse Climate & Energy Arbitrage",
        "meta": "Synopsis presentation  ·  B.Tech CSE (AI & ML)  ·  3rd Year",
    },
    {
        "kind": "split",
        "title": "Two problems that share one shape",
        "left": {
            "head": "Open field",
            "body": "Ten measurements — N, P, K, pH, moisture, temperature, humidity, rainfall, NDVI, "
                    "water-table depth — must become three decisions: how stressed is this field, "
                    "what should be planted, and what yield is realistic.",
            "foot": "Guidance is published per parameter. The interactions are what matter.",
        },
        "right": {
            "head": "Protected cultivation",
            "body": "A glasshouse operator must decide, every hour, whether to run the lights and "
                    "the boiler now at the current electricity price, or wait three hours for the "
                    "tariff to fall — knowing the crop is losing growth meanwhile.",
            "foot": "A biological constraint on an economic objective. Currently solved by intuition.",
        },
        "note": "Both reduce to: turn heterogeneous data into a defensible decision, fast enough to act on.",
    },
    {
        "kind": "figure",
        "title": "What was built",
        "kicker": "Architecture",
        "figure": "06_architecture",
        "caption": "Two domain engines over a shared core: provenance registry, logging, shared rule "
                   "engine, evaluation harness. Engine 1 predicts. Engine 2 simulates then optimises.",
    },
    {
        "kind": "stats",
        "title": "Engine 1 — the field diagnosis",
        "kicker": "10 inputs → 3 supervised predictions",
        "cols": [
            {"label": "Risk classifier", "value": "3-class", "sub": "Low · Moderate · High, with 3 calibrated probabilities"},
            {"label": "Crop recommender", "value": "10-class", "sub": "Best crop plus a ranked top-5 with confidence"},
            {"label": "Yield regressor", "value": "R²  0.847", "sub": "Attainment → tonnes/ha with attainable ceiling"},
        ],
        "note": "31 model features: 10 raw + 21 engineered interactions. One deterministic feature "
                "function serves both training and inference — train/serve skew is structurally "
                "impossible, not merely tested for.",
    },
    {
        "kind": "figure",
        "title": "Engine 1 — measured performance",
        "kicker": "Held-out test set, n = 840",
        "figure": "07_field_performance",
        "caption": "Risk accuracy 0.730 with ROC-AUC 0.888. Crop accuracy 0.731 against a label "
                   "ceiling of 0.879 — the ceiling is the number that makes the accuracy readable.",
    },
    {
        "kind": "steps",
        "title": "Engine 2 — the core idea",
        "kicker": "Energy price dictates the optimal biological setpoint",
        "steps": [
            ("Real market data", "Hourly day-ahead price, grid carbon intensity and exterior weather — four live public feeds."),
            ("Physics model", "Energy, vapour and CO₂ balance plus crop growth, advanced hourly per zone with a stable semi-analytic integrator."),
            ("Economics", "Revenue from growth, minus electricity at the hourly price, gas, CO₂ and carbon."),
            ("Optimiser", "16 decision variables over 4 six-hour blocks, maximising gross margin. Converges in 0.4 s."),
        ],
        "note": "The biological constraint is enforced economically: damaging the crop reduces growth, "
                "so the optimiser is punished for it rather than handed a rule it can game.",
    },
    {
        "kind": "figure",
        "title": "Engine 2 — measured results",
        "kicker": "Four real price days, Netherlands day-ahead market",
        "figure": "08_greenhouse_results",
        "caption": "Gains scale with intraday price volatility: +18% on a flat July day, +192% and "
                   "+318% on the volatile ones. Absolute gain on the +318% day is €0.153/m²/day.",
    },
    {
        "kind": "statement",
        "title": "It can also say no",
        "big": "−0.775  →  −0.276",
        "sub": "2024-12-12  ·  peak price €873/MWh",
        "body": "The optimised margin stays negative even after optimisation — and that is the correct "
                "answer. At €873/MWh, winter tomato production genuinely is not economic.",
        "foot": "A yield maximiser would tell you to grow more. This tells you what it costs.",
    },
    {
        "kind": "table",
        "title": "Datasets — all labelled by origin",
        "kicker": "Measured · Modelled · Derived",
        "headers": ["Feed", "Source", "Rows", "Licence"],
        "rows": [
            ["Exterior weather + solar", "Open-Meteo Archive", "17,544 × 2", "CC BY 4.0"],
            ["Day-ahead electricity price", "Energy-Charts / Fraunhofer ISE", "17,544 × 2", "CC BY 4.0"],
            ["Generation mix → carbon", "Energy-Charts public_power", "17,544 × 2", "CC BY 4.0"],
            ["Crop futures", "Yahoo Finance chart API", "1,258 × 5", "Vendor"],
        ],
        "note": "Four real feeds, licence-tracked. Interior climate, actuator loads and nutrient state "
                "are modelled by the physics engine and labelled as such — never presented as "
                "instrumentation. Six field datasets are synthetic, generated from documented "
                "agronomic ranges.",
    },
    {
        "kind": "figure",
        "title": "Is the 99% crop-recommendation figure real?",
        "kicker": "A controlled experiment",
        "figure": "01_label_noise_experiment",
        "caption": "Same XGBoost, same 31 features, same split — only the label definition changed. "
                   "+12.0 percentage points. The benchmark measures its dataset, not its model.",
    },
    {
        "kind": "figure",
        "title": "Measurement rigour",
        "kicker": "What gets reported alongside the accuracy",
        "figure": "03_measurement_rigour",
        "caption": "Label ceiling, macro-F1, one-vs-rest AUC, per-class precision and recall, leakage "
                   "tests, cross-process reproducibility. Six of six, against none.",
    },
    {
        "kind": "figure",
        "title": "Positioning against established systems",
        "kicker": "A fair comparison, not a victory table",
        "figure": "02_capability_matrix",
        "caption": "GreenLight and GreenLightPlus model the greenhouse better than this work does. "
                   "What this adds is the economic layer — real prices, grid carbon, multi-zone "
                   "margin optimisation, a deployable interface.",
    },
    {
        "kind": "figure",
        "title": "Where this work is behind",
        "kicker": "Stated first, deliberately",
        "figure": "05_validation_gap",
        "caption": "Zero years of accumulated validation against DSSAT's forty; ten crops against "
                   "thirty. Volunteering this is what makes the previous slides credible.",
    },
    {
        "kind": "list",
        "title": "Engineering depth",
        "kicker": "121 automated tests across both engines",
        "items": [
            ("Boiler acted as a heat sink", "House fell 20 → 5 °C in three hours. Now a three-branch controller with a regression test."),
            ("Evaporative cooling missing", "~3 K over-prediction on bright days. Latent term restored to the energy balance."),
            ("No condensation limit", "Indoor VPD pinned at exactly 0.00 for whole days. Condensate now removes vapour above saturation."),
            ("VPD penalty cut assimilation to zero", "Blocked 386 of 761 g/m² of July's light potential. Replaced with a floored response."),
            ("Duplicated cost path", "Electricity cost ignored the load profile. One implementation remains."),
        ],
        "note": "Five physics defects found during my own review of the model, each caught by a named "
                "test so it cannot return.",
    },
    {
        "kind": "split2",
        "title": "Limitations and what comes next",
        "left": {
            "head": "Not done",
            "items": [
                "Greenhouse model is not validated against measured grower data",
                "Six field datasets are synthetic, not observed",
                "No fertigation model — EC and pH held at band centre",
                "Days optimise independently, so heat cannot cross midnight",
            ],
        },
        "right": {
            "head": "Next, in order of value",
            "items": [
                "Validate against one season of grower telemetry",
                "Add dehumidification and cultivar-specific parameters",
                "Extend to a multi-day horizon with price and weather forecasts",
                "Make EC and pH live control variables",
            ],
        },
    },
    {
        "kind": "close",
        "title": "In one sentence",
        "body": "Two engines on one platform: one predicts field outcomes from ten agronomic "
                "measurements, the other decides when a greenhouse should heat and light — using "
                "real electricity prices, and saying plainly which of its numbers are measured and "
                "which are modelled.",
        "pills": [
            "121 tests", "4 live data feeds", "0.888 ROC-AUC", "0.4 s optimisation",
            "+18–318% margin", "6 crops calibrated", "8 figures", "1 honest ceiling",
        ],
    },
]


def render_slide(index: int, slide: dict) -> str:
    kind = slide["kind"]
    number = f'<div class="num">{index:02d}</div>'
    head = ""
    if kind != "title":
        kicker = f'<div class="kicker">{slide["kicker"]}</div>' if slide.get("kicker") else ""
        head = f'<header>{kicker}<h2>{slide["title"]}</h2></header>'

    if kind == "title":
        body = f"""
        <div class="title-wrap">
          <h1>{slide['title']}</h1>
          <div class="rule"></div>
          <p class="subtitle">{slide['subtitle']}</p>
          <p class="line">{slide['line']}</p>
          <p class="meta">{slide['meta']}</p>
        </div>"""

    elif kind == "split":
        body = f"""
        <div class="cols2">
          <div class="panel">
            <h3>{slide['left']['head']}</h3>
            <p>{slide['left']['body']}</p>
            <p class="foot">{slide['left']['foot']}</p>
          </div>
          <div class="panel">
            <h3>{slide['right']['head']}</h3>
            <p>{slide['right']['body']}</p>
            <p class="foot">{slide['right']['foot']}</p>
          </div>
        </div>
        <p class="note">{slide['note']}</p>"""

    elif kind == "figure":
        body = f"""
        <div class="figbox">{inline_svg(slide['figure'])}</div>
        <p class="caption">{slide['caption']}</p>"""

    elif kind == "stats":
        cards = "".join(
            f'<div class="stat"><div class="stat-label">{c["label"]}</div>'
            f'<div class="stat-value">{c["value"]}</div>'
            f'<div class="stat-sub">{c["sub"]}</div></div>'
            for c in slide["cols"]
        )
        body = f'<div class="statgrid">{cards}</div><p class="note">{slide["note"]}</p>'

    elif kind == "steps":
        items = "".join(
            f'<div class="step"><div class="step-n">{i:02d}</div>'
            f'<div><div class="step-t">{t}</div><div class="step-b">{b}</div></div></div>'
            for i, (t, b) in enumerate(slide["steps"], start=1)
        )
        body = f'<div class="steps">{items}</div><p class="note">{slide["note"]}</p>'

    elif kind == "statement":
        body = f"""
        <div class="statement">
          <div class="big">{slide['big']}</div>
          <div class="sub">{slide['sub']}</div>
          <p class="stmt-body">{slide['body']}</p>
          <p class="foot">{slide['foot']}</p>
        </div>"""

    elif kind == "table":
        head_cells = "".join(f"<th>{h}</th>" for h in slide["headers"])
        rows = "".join(
            "<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in slide["rows"]
        )
        body = f"""
        <table class="grid"><thead><tr>{head_cells}</tr></thead><tbody>{rows}</tbody></table>
        <p class="note">{slide['note']}</p>"""

    elif kind == "list":
        items = "".join(
            f'<div class="li"><div class="li-t">{t}</div><div class="li-b">{b}</div></div>'
            for t, b in slide["items"]
        )
        body = f'<div class="list">{items}</div><p class="note">{slide["note"]}</p>'

    elif kind == "split2":
        left = "".join(f"<li>{i}</li>" for i in slide["left"]["items"])
        right = "".join(f"<li>{i}</li>" for i in slide["right"]["items"])
        body = f"""
        <div class="cols2">
          <div class="panel warn"><h3>{slide['left']['head']}</h3><ul>{left}</ul></div>
          <div class="panel good"><h3>{slide['right']['head']}</h3><ul>{right}</ul></div>
        </div>"""

    elif kind == "close":
        pills = "".join(f'<span class="pill">{p}</span>' for p in slide["pills"])
        body = f"""
        <div class="close-wrap">
          <p class="close-body">{slide['body']}</p>
          <div class="pills">{pills}</div>
        </div>"""

    else:
        body = ""

    return f'<section class="slide{" active" if index == 1 else ""}" data-i="{index}">{number}{head}{body}</section>'


slides_html = "\n".join(render_slide(i, s) for i, s in enumerate(SLIDES, start=1))
total = len(SLIDES)

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AgroTech — Project Presentation</title>
<style>
  :root {{
    --primary: #2E7D32; --dark: #1B5E20; --accent: #E8A33D;
    --teal: #00897B; --text: #1F2A24; --muted: #6B7A6F;
    --line: #E4EAE4; --bg: #F5F7F3;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ height: 100%; }}
  body {{
    background: var(--bg); color: var(--text); overflow: hidden;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}

  .slide {{
    position: absolute; inset: 0; display: none; flex-direction: column;
    padding: 4.2vh 6vw 8vh; background: #fff; overflow: hidden;
  }}
  .slide.active {{ display: flex; animation: fade .32s ease; }}
  @keyframes fade {{ from {{ opacity: 0; transform: translateY(8px); }} to {{ opacity: 1; transform: none; }} }}

  .num {{
    position: absolute; top: 3.2vh; right: 4vw; font-size: .72rem;
    font-weight: 700; letter-spacing: .14em; color: #C7D3C9;
  }}
  header {{ margin-bottom: 3vh; flex: 0 0 auto; }}
  .kicker {{
    font-size: .72rem; font-weight: 700; letter-spacing: .12em;
    text-transform: uppercase; color: var(--accent); margin-bottom: .7vh;
  }}
  h2 {{
    font-size: clamp(1.4rem, 2.5vw, 2.05rem); font-weight: 700;
    color: var(--dark); letter-spacing: -.02em; line-height: 1.18;
  }}

  /* Title */
  .title-wrap {{ margin: auto 0; }}
  h1 {{
    font-size: clamp(3rem, 7vw, 6rem); font-weight: 800; letter-spacing: -.035em;
    color: var(--dark); line-height: 1;
  }}
  .rule {{ width: 84px; height: 6px; background: var(--accent); border-radius: 3px; margin: 3vh 0; }}
  .subtitle {{ font-size: clamp(1.1rem, 2vw, 1.6rem); color: var(--primary); font-weight: 600; }}
  .line {{ font-size: clamp(.9rem, 1.3vw, 1.05rem); color: var(--muted); margin-top: 1.2vh; }}
  .meta {{ font-size: .82rem; color: #9AA79E; margin-top: 5vh; letter-spacing: .04em; }}

  /* Figures */
  .figbox {{ flex: 1 1 auto; display: flex; align-items: center; justify-content: center; min-height: 0; }}
  .figbox svg {{ max-width: 100%; max-height: 100%; height: auto; width: auto; }}
  .caption {{
    flex: 0 0 auto; margin-top: 1.6vh; font-size: .82rem;
    color: var(--muted); text-align: center; line-height: 1.5;
  }}

  /* Two columns */
  .cols2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 2.2vw; flex: 1 1 auto; align-content: start; }}
  .panel {{
    background: var(--bg); border: 1px solid var(--line); border-left: 5px solid var(--primary);
    border-radius: 12px; padding: 2.6vh 1.7vw;
  }}
  .panel.warn {{ border-left-color: var(--accent); }}
  .panel.good {{ border-left-color: var(--teal); }}
  .panel h3 {{ font-size: 1.02rem; color: var(--dark); margin-bottom: 1.1vh; }}
  .panel p {{ font-size: .94rem; line-height: 1.6; }}
  .panel .foot {{ margin-top: 1.2vh; font-size: .82rem; color: var(--muted); font-style: italic; }}
  .panel ul {{ list-style: none; }}
  .panel li {{ font-size: .9rem; line-height: 1.5; padding-left: 1.1em; position: relative; margin-bottom: .85vh; }}
  .panel li::before {{ content: "—"; position: absolute; left: 0; color: var(--accent); }}

  .note {{
    flex: 0 0 auto; margin-top: 2.4vh; font-size: .84rem; color: var(--muted);
    border-top: 1px solid var(--line); padding-top: 1.4vh; line-height: 1.55;
  }}

  /* Stats */
  .statgrid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.6vw; }}
  .stat {{
    background: var(--bg); border: 1px solid var(--line); border-top: 4px solid var(--primary);
    border-radius: 12px; padding: 2.4vh 1.4vw;
  }}
  .stat-label {{ font-size: .74rem; font-weight: 700; letter-spacing: .09em; text-transform: uppercase; color: var(--muted); }}
  .stat-value {{ font-size: clamp(1.5rem, 2.8vw, 2.3rem); font-weight: 800; color: var(--dark); margin: 1vh 0 .6vh; letter-spacing: -.02em; }}
  .stat-sub {{ font-size: .83rem; color: var(--muted); line-height: 1.45; }}

  /* Steps */
  .steps {{ display: grid; gap: 1.3vh; align-content: start; }}
  .step {{ display: grid; grid-template-columns: 52px 1fr; gap: 1.2vw; align-items: start; }}
  .step-n {{
    font-size: .82rem; font-weight: 800; color: #fff; background: var(--primary);
    border-radius: 9px; text-align: center; padding: .55vh 0; letter-spacing: .05em;
  }}
  .step-t {{ font-size: .98rem; font-weight: 700; color: var(--dark); margin-bottom: .3vh; }}
  .step-b {{ font-size: .88rem; color: var(--muted); line-height: 1.5; }}

  /* Statement */
  .statement {{ margin: auto 0; text-align: center; }}
  .big {{
    font-size: clamp(2.2rem, 5.5vw, 4.2rem); font-weight: 800;
    color: var(--accent); letter-spacing: -.03em; line-height: 1.05;
  }}
  .sub {{ font-size: .95rem; color: var(--muted); margin-top: 1.4vh; letter-spacing: .04em; }}
  .stmt-body {{ font-size: clamp(1rem, 1.6vw, 1.25rem); margin: 3vh auto 0; max-width: 30em; line-height: 1.6; }}
  .foot {{ margin-top: 2.4vh; font-size: .9rem; color: var(--teal); font-weight: 600; }}

  /* Table */
  table.grid {{ width: 100%; border-collapse: collapse; font-size: .9rem; }}
  table.grid th {{
    background: var(--dark); color: #fff; text-align: left; padding: 1.1vh 1vw;
    font-size: .78rem; letter-spacing: .05em; text-transform: uppercase;
  }}
  table.grid td {{ padding: 1.15vh 1vw; border-bottom: 1px solid var(--line); }}
  table.grid tbody tr:nth-child(even) {{ background: var(--bg); }}

  /* List */
  .list {{ display: grid; gap: 1.2vh; align-content: start; }}
  .li {{ border-left: 4px solid var(--accent); padding-left: 1.1vw; }}
  .li-t {{ font-size: .95rem; font-weight: 700; color: var(--dark); }}
  .li-b {{ font-size: .85rem; color: var(--muted); line-height: 1.5; }}

  /* Close */
  .close-wrap {{ margin: auto 0; }}
  .close-body {{ font-size: clamp(1.05rem, 1.9vw, 1.5rem); line-height: 1.6; max-width: 34em; color: var(--text); }}
  .pills {{ margin-top: 4vh; display: flex; flex-wrap: wrap; gap: .8vw; }}
  .pill {{
    background: var(--bg); border: 1px solid var(--line); border-radius: 999px;
    padding: .8vh 1.1vw; font-size: .78rem; font-weight: 600; color: var(--primary);
  }}

  .missing {{ color: #D64545; font-size: .9rem; }}

  /* Chrome */
  .progress {{ position: fixed; left: 0; bottom: 0; height: 4px; background: var(--accent); transition: width .3s ease; z-index: 50; }}
  .counter {{
    position: fixed; bottom: 2.2vh; right: 4vw; font-size: .72rem;
    font-weight: 700; color: #9AA79E; letter-spacing: .1em; z-index: 50;
  }}
  .hint {{
    position: fixed; bottom: 2.2vh; left: 4vw; font-size: .7rem;
    color: #B4BFB7; letter-spacing: .04em; z-index: 50; transition: opacity .6s ease;
  }}
  .hint.gone {{ opacity: 0; }}
  .nav {{
    position: fixed; bottom: 1.6vh; left: 50%; transform: translateX(-50%);
    display: flex; gap: 8px; z-index: 50;
  }}
  .nav button {{
    border: 1px solid var(--line); background: #fff; color: var(--muted);
    width: 34px; height: 30px; border-radius: 8px; cursor: pointer; font-size: .9rem;
  }}
  .nav button:hover {{ border-color: var(--primary); color: var(--primary); }}
</style>
</head>
<body>
{slides_html}
<div class="progress" id="progress"></div>
<div class="counter"><span id="cur">1</span> / {total}</div>
<div class="hint" id="hint">← → to navigate  ·  F for fullscreen</div>
<div class="nav"><button id="prev" aria-label="previous">↑</button><button id="next" aria-label="next">↓</button></div>
<script>
  var slides = Array.prototype.slice.call(document.querySelectorAll('.slide'));
  var i = 0;
  var progress = document.getElementById('progress');
  var cur = document.getElementById('cur');
  var hint = document.getElementById('hint');

  function show(n) {{
    i = Math.max(0, Math.min(slides.length - 1, n));
    slides.forEach(function (s, k) {{ s.classList.toggle('active', k === i); }});
    progress.style.width = ((i + 1) / slides.length * 100) + '%';
    cur.textContent = i + 1;
  }}
  function next() {{ show(i + 1); }}
  function prev() {{ show(i - 1); }}

  document.addEventListener('keydown', function (e) {{
    if (['ArrowRight', 'ArrowDown', 'PageDown', ' '].indexOf(e.key) > -1) {{ e.preventDefault(); next(); }}
    else if (['ArrowLeft', 'ArrowUp', 'PageUp'].indexOf(e.key) > -1) {{ e.preventDefault(); prev(); }}
    else if (e.key === 'Home') {{ show(0); }}
    else if (e.key === 'End') {{ show(slides.length - 1); }}
    else if (e.key === 'f' || e.key === 'F') {{
      if (!document.fullscreenElement) {{ document.documentElement.requestFullscreen(); }}
      else {{ document.exitFullscreen(); }}
    }}
    hint.classList.add('gone');
  }});

  document.getElementById('next').addEventListener('click', next);
  document.getElementById('prev').addEventListener('click', prev);
  document.addEventListener('click', function (e) {{
    if (e.target.closest('.nav')) return;
    next();
  }});

  setTimeout(function () {{ hint.classList.add('gone'); }}, 5000);
  show(0);
</script>
</body>
</html>
"""

if __name__ == "__main__":
    OUT.write_text(html, encoding="utf-8")
    print(f"wrote {OUT}  ({OUT.stat().st_size / 1024:.0f} KB, {total} slides)")
