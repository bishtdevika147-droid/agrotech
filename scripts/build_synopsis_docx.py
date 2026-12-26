"""Build the synopsis report as a Word document.

Run:  python scripts/build_synopsis_docx.py
Out:  docs/AgroTech_Synopsis.docx
"""
from __future__ import annotations

import pathlib

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

CHARTS = pathlib.Path("docs/charts")
OUT = pathlib.Path("docs/AgroTech_Synopsis.docx")

GREEN = RGBColor(0x1B, 0x5E, 0x20)
GREEN_MID = RGBColor(0x2E, 0x7D, 0x32)
AMBER = RGBColor(0xB2, 0x6A, 0x00)
MUTED = RGBColor(0x6B, 0x7A, 0x6F)
BODY = RGBColor(0x1F, 0x2A, 0x24)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
HEADER_FILL = "1B5E20"
ZEBRA_FILL = "F2F6F2"

doc = Document()

# --------------------------------------------------------------------------
# Page setup
# --------------------------------------------------------------------------
section = doc.sections[0]
section.page_height = Cm(29.7)
section.page_width = Cm(21.0)
section.top_margin = Cm(2.2)
section.bottom_margin = Cm(2.0)
section.left_margin = Cm(2.2)
section.right_margin = Cm(2.0)

styles = doc.styles
normal = styles["Normal"]
normal.font.name = "Calibri"
normal.font.size = Pt(11)
normal.font.color.rgb = BODY
normal.paragraph_format.space_after = Pt(6)
normal.paragraph_format.line_spacing = 1.25

for name, size, colour, before, after in (
    ("Heading 1", 17, GREEN, 18, 8),
    ("Heading 2", 13, GREEN_MID, 13, 5),
    ("Heading 3", 11.5, GREEN_MID, 10, 4),
):
    style = styles[name]
    style.font.name = "Calibri"
    style.font.size = Pt(size)
    style.font.bold = True
    style.font.color.rgb = colour
    style.paragraph_format.space_before = Pt(before)
    style.paragraph_format.space_after = Pt(after)
    style.paragraph_format.keep_with_next = True


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def shade(cell, hex_fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tc_pr.append(shd)


def h1(text: str, page_break: bool = True) -> None:
    if page_break:
        doc.add_page_break()
    doc.add_heading(text, level=1)


def h2(text: str) -> None:
    doc.add_heading(text, level=2)


def h3(text: str) -> None:
    doc.add_heading(text, level=3)


def p(text: str, italic: bool = False, size: float | None = None,
      colour: RGBColor | None = None, space_after: float = 6,
      cite: str = "") -> None:
    paragraph = doc.add_paragraph()
    run = paragraph.add_run(text)
    run.italic = italic
    if size:
        run.font.size = Pt(size)
    if colour:
        run.font.color.rgb = colour
    if cite:
        marker = paragraph.add_run(f"  [{cite}]")
        marker.font.size = Pt(9)
        marker.font.color.rgb = GREEN_MID
        marker.bold = True
    paragraph.paragraph_format.space_after = Pt(space_after)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return paragraph


def bullets(items, style: str = "List Bullet") -> None:
    for item in items:
        paragraph = doc.add_paragraph(item, style=style)
        paragraph.paragraph_format.space_after = Pt(3)
        paragraph.paragraph_format.left_indent = Cm(0.7)


def numbered(items) -> None:
    bullets(items, style="List Number")


def table(caption: str, headers, rows, widths=None, font_size: float = 9,
          zebra: bool = True) -> None:
    if caption:
        cap = doc.add_paragraph()
        run = cap.add_run(caption)
        run.bold = True
        run.font.size = Pt(9)
        run.font.color.rgb = GREEN
        cap.paragraph_format.space_before = Pt(9)
        cap.paragraph_format.space_after = Pt(3)
        cap.paragraph_format.keep_with_next = True
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    header_cells = t.rows[0].cells
    for i, header in enumerate(headers):
        header_cells[i].text = ""
        paragraph = header_cells[i].paragraphs[0]
        run = paragraph.add_run(header)
        run.bold = True
        run.font.size = Pt(font_size)
        run.font.color.rgb = WHITE
        paragraph.paragraph_format.space_after = Pt(2)
        shade(header_cells[i], HEADER_FILL)

    for r, row in enumerate(rows):
        cells = t.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = ""
            paragraph = cells[i].paragraphs[0]
            run = paragraph.add_run(str(value))
            run.font.size = Pt(font_size)
            paragraph.paragraph_format.space_after = Pt(2)
            if zebra and r % 2 == 1:
                shade(cells[i], ZEBRA_FILL)

    if widths:
        for row in t.rows:
            for i, width in enumerate(widths):
                row.cells[i].width = Cm(width)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def figure(name: str, caption: str, width_in: float = 6.5) -> None:
    path = CHARTS / f"{name}.png"
    if not path.exists():
        p(f"[missing figure: {name}]", italic=True, colour=MUTED)
        return
    doc.add_picture(str(path), width=Inches(width_in))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = cap.add_run(caption)
    run.italic = True
    run.font.size = Pt(8.5)
    run.font.color.rgb = MUTED
    cap.paragraph_format.space_after = Pt(12)


def callout(title: str, body: str) -> None:
    t = doc.add_table(rows=1, cols=1)
    t.style = "Table Grid"
    cell = t.rows[0].cells[0]
    cell.text = ""
    paragraph = cell.paragraphs[0]
    run = paragraph.add_run(title)
    run.bold = True
    run.font.size = Pt(9.5)
    run.font.color.rgb = AMBER
    second = cell.add_paragraph()
    run2 = second.add_run(body)
    run2.font.size = Pt(9.5)
    shade(cell, "FFFBF2")
    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def add_page_number_footer() -> None:
    footer = doc.sections[0].footer
    paragraph = footer.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run("AgroTech Synopsis  ·  page ")
    run.font.size = Pt(8)
    run.font.color.rgb = MUTED
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    field_run = paragraph.add_run()
    field_run.font.size = Pt(8)
    field_run._r.append(fld_begin)
    field_run._r.append(instr)
    field_run._r.append(fld_end)


add_page_number_footer()

# ==========================================================================
# TITLE PAGE
# ==========================================================================
for _ in range(3):
    doc.add_paragraph()

title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = title.add_run("AGROTECH")
run.font.size = Pt(34)
run.bold = True
run.font.color.rgb = GREEN

subtitle = doc.add_paragraph()
subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = subtitle.add_run("A Two-Engine Agricultural Decision Platform")
run.font.size = Pt(18)
run.font.color.rgb = GREEN_MID

line = doc.add_paragraph()
line.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = line.add_run("Precision Agriculture Diagnostics  ·  Greenhouse Climate & Energy Arbitrage")
run.font.size = Pt(11.5)
run.italic = True
run.font.color.rgb = MUTED

doc.add_paragraph()
doc.add_paragraph()

banner = doc.add_paragraph()
banner.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = banner.add_run("SYNOPSIS REPORT")
run.font.size = Pt(15)
run.bold = True
run.font.color.rgb = BODY

doc.add_paragraph()
for _ in range(2):
    doc.add_paragraph()

meta = doc.add_table(rows=0, cols=2)
meta.alignment = WD_TABLE_ALIGNMENT.CENTER
for label, value in (
    ("Submitted by", "[Student Name]"),
    ("Roll number", "[Roll Number]"),
    ("Programme", "B.Tech Computer Science & Engineering (AI & ML)"),
    ("Year / Semester", "3rd Year"),
    ("Supervisor", "[Supervisor Name]"),
    ("Institution", "[Institution Name]"),
    ("Department", "Computer Science & Engineering"),
    ("Date", "[Date]"),
):
    cells = meta.add_row().cells
    cells[0].text = ""
    run = cells[0].paragraphs[0].add_run(label)
    run.bold = True
    run.font.size = Pt(10.5)
    cells[1].text = ""
    run = cells[1].paragraphs[0].add_run(value)
    run.font.size = Pt(10.5)
    cells[0].width = Cm(4.5)
    cells[1].width = Cm(8.5)

doc.add_paragraph()
doc.add_paragraph()

callout(
    "Abstract",
    "This report documents AgroTech, a two-engine decision platform for agriculture. The first "
    "engine ingests six data sources into a validated star-schema field register and trains three "
    "supervised models that diagnose field risk (accuracy 0.730, ROC-AUC 0.888), recommend a crop "
    "(accuracy 0.731 against a 0.879 label ceiling) and predict yield attainment (R\u00b2 0.847). The "
    "second engine couples four live public data feeds to a physics-based greenhouse model and "
    "solves a sixteen-variable optimisation that maximises gross margin under real hourly "
    "electricity prices, improving margin by 18\u2013318% across sampled days. Both engines are served "
    "from one interactive dashboard. Every dataset is labelled measured, modelled or derived, and "
    "the validation suite comprises 121 automated tests.",
)

# ==========================================================================
# CONTENTS
# ==========================================================================
h1("Contents")
contents = [
    ("1.", "Introduction", "1.1 Background · 1.2 Motivation · 1.3 Scope · 1.4 Objectives"),
    ("2.", "Problem Statement", "2.1 Open-field problem · 2.2 Protected cultivation · 2.3 Shortfalls · 2.4 Formal statement"),
    ("3.", "Literature Review", "3.1 Decision support · 3.2 Greenhouse modelling · 3.3 Energy-aware control · 3.4 Evaluation practice · 3.5 Gap"),
    ("4.", "Datasets", "4.1 Provenance policy · 4.2 Field datasets · 4.3 Real greenhouse feeds · 4.4 Derived & modelled · 4.5 Data-quality findings"),
    ("5.", "Tools and Technologies", "Language, libraries, versions and their role"),
    ("6.", "Methodology and System Design", "6.1 Architecture · 6.2 Field pipeline · 6.3 Greenhouse pipeline · 6.4 Features · 6.5 Model selection · 6.6 Optimisation"),
    ("7.", "Working of the Project", "7.1 Field flow · 7.2 Greenhouse flow · 7.3 Dashboard · 7.4 Deployment"),
    ("8.", "Parameter Details", "8.1 Field parameters · 8.2 Greenhouse parameters · 8.3 Engineered features · 8.4 Targets"),
    ("9.", "Results", "9.1 Field performance · 9.2 Calibration · 9.3 Optimisation · 9.4 Verification"),
    ("10.", "Comparative Study", "10.1 Comparison set · 10.2 Label-noise experiment · 10.3 Capability · 10.4 Savings · 10.5 Verdict"),
    ("11.", "Expected Outcomes and Benefits", "Technical · economic · environmental · limitations"),
    ("12.", "Conclusion and Future Work", "Summary and next steps"),
    ("", "References", "Verified sources with citation status"),
]
for number, name, detail in contents:
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.space_after = Pt(5)
    run = paragraph.add_run(f"{number}  {name}")
    run.bold = True
    run.font.size = Pt(11)
    run.font.color.rgb = GREEN
    sub = paragraph.add_run(f"\n{detail}")
    sub.font.size = Pt(8.5)
    sub.font.color.rgb = MUTED

# ==========================================================================
# 1. INTRODUCTION
# ==========================================================================
h1("1.  Introduction")

h2("1.1  Background")
p("Agriculture is simultaneously the largest consumer of fresh water on earth, a significant "
  "source of greenhouse-gas emissions, and the sector most exposed to climate volatility. Two "
  "structural changes are reshaping how it is managed. The first is instrumentation: soil probes, "
  "agro-met stations, satellite constellations and building-management systems now generate "
  "continuous measurements where a farm once produced a single laboratory report per season. The "
  "second is market volatility: electricity prices in European day-ahead markets now swing from "
  "negative values during renewable oversupply to several hundred euros per megawatt-hour within "
  "a single day, and greenhouse horticulture is an energy-intensive business.")
p("These changes create an opportunity that traditional farm management does not address. When "
  "measurements are continuous and prices are volatile, the binding constraint is no longer the "
  "availability of data but the ability to convert it into a decision quickly enough to act on. "
  "That conversion — from heterogeneous raw feeds to a defensible, timely recommendation — is the "
  "engineering problem this project addresses.")

h2("1.2  Motivation")
p("The motivation is best expressed through two concrete situations.")
p("An agronomist standing in a field with ten measurements — nitrogen, phosphorus, potassium, pH, "
  "soil moisture, air temperature, humidity, rainfall, satellite NDVI and water-table depth — must "
  "decide three things: how stressed this field is, what to plant, and what yield to expect. "
  "Published guidance covers each parameter individually, but the interactions matter more than "
  "the individual values, and no printed table expresses them jointly.")
p("A greenhouse operator facing the same hour must decide something with a direct financial "
  "consequence: run the supplementary lights and the boiler now, at the current price, or wait "
  "three hours for the tariff to fall? The crop needs light to grow; the electricity is expensive "
  "now and cheap later. This is a genuine optimisation problem with a biological constraint and an "
  "economic objective, and it is currently solved by intuition and fixed setpoints.")

h2("1.3  Scope of the Work")
p("The project delivers a single platform with two engines and a shared core.")
bullets([
    "Engine 1 (Field Agronomy) — ingests six datasets, validates and cleans them, merges them into "
    "a star-schema register, engineers 21 derived features, and trains three supervised models.",
    "Engine 2 (Greenhouse Control) — ingests four real public data feeds, drives a physics-based "
    "greenhouse model, and solves a sixteen-variable optimisation that maximises gross margin.",
    "Shared core — a data-provenance registry that labels every table as measured, modelled or "
    "derived; a common rule engine used by both domains; and one Streamlit platform with a domain "
    "switcher.",
])
p("Out of scope: live sensor acquisition (no MQTT or OPC-UA connector), multi-day lookahead "
  "forecasting, fertigation control, and validation of the greenhouse model against measured "
  "grower data. These are discussed as future work rather than presented as complete.")

h2("1.4  Objectives")
numbered([
    "Design and implement a multi-source ingestion layer with automated schema validation, "
    "missing-value imputation and outlier detection.",
    "Engineer a feature set that captures agronomic interactions rather than individual parameters, "
    "and prove that training and serving share one implementation.",
    "Train and rigorously evaluate three supervised models, reporting a label ceiling so that the "
    "accuracy figures are interpretable.",
    "Build a physics-based greenhouse model driven entirely by real exogenous data.",
    "Formulate and solve an economic optimisation that reconciles crop growth against hourly "
    "energy cost.",
    "Deliver both engines through one interactive dashboard with exportable audit artefacts.",
    "Establish evaluation honesty — provenance labelling, leakage tests and reproducibility — as a "
    "first-class requirement rather than an afterthought.",
])

h2("1.5  Organisation of the Report")
p("Section 2 states the problem. Section 3 reviews the literature and identifies the gap. Section "
  "4 catalogues every dataset with its source and licence. Section 5 lists the toolchain. Sections "
  "6 and 7 describe the design and the runtime behaviour. Section 8 tabulates every parameter. "
  "Section 9 reports measured results. Section 10 compares the work against established systems. "
  "Section 11 states the expected outcomes and the honest limitations, and Section 12 concludes.")

# ==========================================================================
# 2. PROBLEM STATEMENT
# ==========================================================================
h1("2.  Problem Statement")

h2("2.1  The Open-Field Problem")
p("A field diagnosis must combine ten measurements whose optimal ranges differ per crop and whose "
  "effects interact. Nitrogen is only useful within a pH band; moisture only matters relative to "
  "the crop's water demand; NDVI is meaningless without knowing the growth stage. Published "
  "agronomic guidance is parameter-by-parameter, so a practitioner must integrate it mentally, "
  "inconsistently, and without any expression of confidence.")

h2("2.2  The Protected-Cultivation Problem")
p("A commercial glasshouse is a coupled thermodynamic and economic system. The energy balance "
  "determines indoor temperature; temperature and transpiration determine vapour pressure deficit; "
  "ventilation removes both heat and moisture but also vents the CO\u2082 that was paid for. Every "
  "control action trades one resource against another, and the electricity that drives the lights "
  "and the boiler is priced hourly on a market that can be negative or extreme within the same day.")
p("Current practice separates the two halves of this problem. Physical greenhouse models optimise "
  "a climate objective. Energy-market research optimises cost against building thermal models with "
  "no biological state. Neither answers the operator's actual question, which is financial.")

h2("2.3  Why Current Approaches Fall Short")
bullets([
    "Rule-based climate computers hold fixed setpoints and are structurally blind to price.",
    "Physical greenhouse models (GreenLight-class) are excellent at climate and silent on economics; "
    "they consume no market data.",
    "Demand-response research optimises electricity cost against a building, with no crop model and "
    "therefore no notion of a biological cost to curtailing growth.",
    "Published crop-recommendation accuracy figures are not comparable across studies because "
    "dataset construction dominates the result, and ceilings, baselines and leakage checks are "
    "rarely reported.",
    "Most published agricultural ML work treats ingestion, validation and provenance as "
    "preprocessing rather than engineering, which is precisely where the reviews say the real "
    "constraint lies.",
])

h2("2.4  Formal Statement")
callout(
    "Problem statement",
    "Given (i) ten agronomic measurements, or (ii) a day of real weather, electricity price and grid "
    "carbon data for a multi-zone glasshouse, produce a decision that is (a) quantitative, (b) "
    "accompanied by a calibrated confidence, (c) explainable in terms of the inputs that drove it, "
    "and (d) reproducible from the recorded inputs — while keeping every dataset's provenance "
    "explicit so that no simulated quantity is presented as a measurement.",
)

# ==========================================================================
# 3. LITERATURE REVIEW
# ==========================================================================
h1("3.  Literature Review")
p("The review covers four bodies of work. A full version with twenty-one catalogued references "
  "appears in the project's literature review document; this section summarises it and "
  "concentrates on the gap.", italic=True, size=9.5, colour=MUTED)

h2("3.1  Data-Driven Decision Support in Open-Field Agriculture")
p("The dominant formulation is supervised classification: a vector of soil and agronomic "
  "measurements mapped to a crop label. The most widely used public benchmark is the Kaggle Crop "
  "Recommendation Dataset, roughly 2,200 records over 22 crops with seven features (N, P, K, "
  "temperature, humidity, pH, rainfall). Community implementations routinely report held-out "
  "accuracies above 99%.", cite="10, 11")
p("Recent reviews of precision agriculture converge on multi-source data fusion as the principal "
  "direction of travel, combining soil survey, meteorological telemetry and satellite vegetation "
  "indices. They consistently identify data availability, alignment and quality — not model choice "
  "— as the binding constraint. That finding directly motivates the ingestion and validation "
  "engineering in this project.", cite="12, 13, 14")

h2("3.2  Modelling of Protected Cultivation")
p("The reference model is GreenLight, an open-source dynamic greenhouse model published in "
  "Biosystems Engineering (2020), descended from Vanthoor's model-based greenhouse design method "
  "(2011) and extended by Katzin (2021) for LED and HPS lighting. It solves the coupled energy and "
  "vapour balances and has been evaluated against measured heat requirements. GreenLightPlus "
  "couples it to EnergyPlus for building-scale energy simulation.", cite="1, 2, 3, 4, 5, 6")
p("For crop growth, two traditions coexist. Process-based models — DSSAT, APSIM, FAO AquaCrop — "
  "represent physiology in detail and carry decades of field validation. Light-use-efficiency "
  "models convert absorbed photosynthetically active radiation into biomass through a single "
  "efficiency coefficient modulated by stress factors; they are far less mechanistic but far "
  "cheaper to calibrate and to evaluate inside a control loop.")

h2("3.3  Energy-Aware Greenhouse Control")
p("Model Predictive Control is the most studied advanced strategy. A representative comparison "
  "against relay control in a high-energy greenhouse reports approximately 30% electrical power "
  "saving over a 20-hour horizon; a data-driven robust MPC formulation reports 12% less total "
  "energy than rule-based control. A parallel literature on demand response and thermal storage "
  "establishes that shifting electrical load in response to price signals is a major source of "
  "cost and emissions reduction.", cite="7, 8, 9, 15")

h2("3.4  Evaluation Practice — A Critical Observation")
p("The crop-recommendation literature reports accuracies above 99% on a public benchmark. This "
  "project reports 73.1% for the equivalent task and argues that the two numbers are not "
  "comparable. The argument is testable and was tested: holding the model, features and split "
  "constant and changing only the label definition moves accuracy from 74.2% to 86.2% — a swing of "
  "12.0 percentage points attributable solely to label construction. The shipped label deliberately "
  "deviates 12% of rows from the agronomic optimum, which caps achievable accuracy at 87.9%.",
  cite="10")
p("Standard practice in the machine-learning literature is to report class balance, baselines and "
  "ceilings. That practice is frequently absent from the agricultural ML literature, which makes "
  "the observation worth stating explicitly.")

h2("3.5  Gap Analysis")
p("Three findings emerge. First, integration rather than modelling is the binding constraint in "
  "precision agriculture, yet it is usually treated as preprocessing. Second, greenhouse models "
  "are physically mature but economically naive, while demand-response models are economically "
  "sophisticated but biologically blind. Third, reported accuracy in crop recommendation is not "
  "comparable across studies and is rarely accompanied by a ceiling or a leakage check.")
callout(
    "Identified gap",
    "No openly documented system was found that (a) ingests real market and weather data, (b) "
    "couples a crop-growth model to an economic objective, and (c) reports its own evaluation "
    "honestly with a stated ceiling and leakage controls. This project addresses all three.",
)

# ==========================================================================
# 4. DATASETS
# ==========================================================================
h1("4.  Datasets")

h2("4.1  Provenance Policy")
p("Every table in the platform carries an explicit origin:")
table(
    "Table 4.1 — Data provenance categories",
    ["Origin", "Meaning", "Examples"],
    [
        ["Measured", "Streamed from an external public source; licence and retrieval time recorded.",
         "Open-Meteo weather; Energy-Charts prices; Yahoo futures"],
        ["Modelled", "Produced by the physics simulator; not instrumented.",
         "Interior climate; actuator loads; biomass"],
        ["Derived", "Computed from other columns; no independent source.", "Grid carbon; hourly merge; growth features"],
    ],
    widths=[2.6, 7.4, 6.0],
)
p("The distinction is rendered in the dashboard and embedded in every exported report. This is a "
  "deliberate design commitment: presenting simulated output as measurement is the most common "
  "way a project like this loses credibility.", italic=True, size=9.5, colour=MUTED)

h2("4.2  Engine 1 — Six Datasets (Synthetic, Documented)")
p("These six sources are generated by seeded generators in the ingestion module, derived from one "
  "canonical field register so that they align on field_id exactly as real exports would. They are "
  "not observed data and are not presented as such.")
table(
    "Table 4.2 — Engine 1: six synthetic source datasets",
    ["#", "Dataset", "Rows", "Grain", "Merge key", "What it supplies"],
    [
        ["1", "soil_metrics", "4,200", "field", "field_id", "5 of the 10 model inputs (N, P, K, pH, moisture) + soil type, irrigation"],
        ["2", "weather_telemetry", "4,200", "field", "field_id", "3 inputs (temperature, humidity, rainfall) + solar, wind"],
        ["3", "satellite_ndvi", "4,200", "field", "field_id", "NDVI input + cloud cover, acquisition count"],
        ["4", "water_table", "4,200", "field", "field_id", "Water-table depth input + recharge rate"],
        ["5", "crop_yield", "180", "region × season × crop", "region, season, crop", "Regional productivity feature; crop-specific yield ceiling for the target"],
        ["6", "pest_incidence", "180", "region × season × crop", "region, season, crop", "Regional pest pressure feature; pest term in the risk label"],
    ],
    widths=[0.9, 3.3, 1.5, 3.0, 3.0, 4.3],
)
p("They merge into a 4,200 × 65 master table yielding 31 model features (10 raw + 21 engineered) "
  "and three targets. Real substitutes exist — Kaggle Crop Recommendation, SoilGrids, NASA POWER, "
  "Copernicus Sentinel-2, FAOSTAT — but none publishes a per-field join key, so the synthetic "
  "generators are used rather than a fabricated merge.")

h3("4.3  Engine 2 — Four Real Public Feeds")
p("These are live downloads from key-free public APIs, cached to disk and registered with licence "
  "and retrieval timestamp.", cite="18, 19")
table(
    "Table 4.3 — Engine 2: four real public data feeds",
    ["#", "Feed", "Source and endpoint", "Rows", "Licence"],
    [
        ["1", "Exterior weather & solar",
         "Open-Meteo Archive — archive-api.open-meteo.com/v1/archive",
         "17,544 × 2 sites", "CC BY 4.0"],
        ["2", "Day-ahead electricity price",
         "Energy-Charts / Fraunhofer ISE — api.energy-charts.info/price",
         "17,544 × 2 zones", "CC BY 4.0"],
        ["3", "Generation mix",
         "Energy-Charts public_power — api.energy-charts.info/public_power",
         "17,544 × 2 countries", "CC BY 4.0"],
        ["4", "Crop futures",
         "Yahoo Finance chart API — query1.finance.yahoo.com/v8/finance/chart",
         "1,258 daily × 5 contracts", "Vendor terms"],
    ],
    widths=[0.9, 3.6, 6.6, 2.9, 2.0],
)
p("Full URLs: https://open-meteo.com/en/docs/historical-weather-api  ·  "
  "https://api.energy-charts.info/  ·  https://finance.yahoo.com/commodities", size=8.5, colour=MUTED)

h3("4.4  Derived and Modelled Datasets")
table(
    "Table 4.4 — Derived and modelled datasets",
    ["Dataset", "Origin", "Produced by", "Used for"],
    [
        ["grid_carbon", "Derived", "Generation mix × IPCC AR5 lifecycle factors", "Carbon cost and carbon-aware dispatch"],
        ["hourly_merged", "Derived", "Join of all feeds on the UTC hour index", "The multi-source table shown in the dashboard"],
        ["greenhouse_hourly", "Modelled", "Physics simulator", "Interior climate, loads, growth; stress-class target"],
    ],
    widths=[3.2, 2.0, 5.4, 5.4],
)

h2("4.5  Data-Quality Findings")
p("Three defects in the public APIs were found by probing, and each would have corrupted the "
  "results silently. They are documented in code so they cannot be reintroduced.", cite="18, 19")
numbered([
    "The Energy-Charts co2eq endpoint ignores its zone parameter: the Netherlands, Spain, Germany "
    "and France all return an identical series. Using it would have given every site the same "
    "carbon profile. Carbon intensity is therefore derived from each zone's own generation mix.",
    "The generation endpoint keys on a lowercase ISO-2 country code, not a bidding zone, and "
    "silently falls back to Germany when given the wrong parameter. Verified by cross-checking "
    "against published national figures.",
    "Thirty-four percent of reported Dutch generation is an unclassified residual bucket dominated "
    "by distributed solar. Assigning it a fossil emission factor overstates Dutch carbon intensity "
    "by roughly 30%, so it is excluded and reported as a classification-coverage metric instead.",
])

# ==========================================================================
# 5. TOOLS AND TECHNOLOGIES
# ==========================================================================
h1("5.  Tools and Technologies")
table(
    "Table 5.1 — Toolchain, versions and role in the project",
    ["Category", "Tool / Library", "Version", "Role in the project"],
    [
        ["Language", "Python", "3.14.5", "All engines, pipelines, tests and scripts"],
        ["Data", "pandas", "3.0.3", "Ingestion, merging, aggregation, time-series resampling"],
        ["Data", "NumPy", "2.4.6", "Vectorised physics, array state, numerical utilities"],
        ["ML", "scikit-learn", "1.9.1", "Pipelines, scaling, imputers, metrics, CV, calibration"],
        ["ML", "XGBoost", "3.4.1", "Gradient-boosted classifiers and regressors"],
        ["Optimisation", "SciPy", "—", "Differential evolution for the control schedule"],
        ["Visualisation", "Plotly", "7.1.0", "All interactive dashboard charts"],
        ["Visualisation", "Matplotlib", "3.11.2", "Static report figures (not a runtime dependency)"],
        ["UI", "Streamlit", "1.57.0", "The two-engine dashboard"],
        ["Reporting", "ReportLab", "—", "PDF audit reports with embedded charts"],
        ["Documents", "python-docx", "1.2.0", "This synopsis"],
        ["Persistence", "joblib", "—", "Serialised model bundles"],
        ["Testing", "pytest", "8.x", "121 automated tests across both engines"],
        ["Data sources", "Open-Meteo · Energy-Charts · Yahoo Finance", "—", "Real weather, prices, generation, futures"],
    ],
    widths=[2.6, 4.3, 1.8, 8.0],
)
p("Design note: the runtime dependency set is deliberately small. Matplotlib and python-docx are "
  "used only to produce static report artefacts and are not imported by the application — which "
  "keeps the deployed surface small.", italic=True, size=9.5, colour=MUTED)

# ==========================================================================
# 6. METHODOLOGY AND SYSTEM DESIGN
# ==========================================================================
h1("6.  Methodology and System Design")

h2("6.1  Architecture")
p("The platform is organised as two domain engines over a shared core. The core holds the "
  "provenance registry, logging, a shared band-penalty rule engine used by both domains, and the "
  "evaluation harness. Neither engine imports the other; both are dispatched from a single shell "
  "with a domain switcher.")
figure("06_architecture", "Figure 6.1 — System architecture. Engine 1 predicts; Engine 2 simulates then optimises.")

h2("6.2  Engine 1 — Pipeline Stages")
table(
    "Table 6.1 — Engine 1 pipeline stages",
    ["Stage", "Operation", "Implementation"],
    [
        ["Ingest", "Load six CSVs, generating them from seeded profiles if absent", "load_raw_datasets()"],
        ["Validate", "Required columns, dtypes, numeric ranges, category domains, duplicate keys", "validate_schema()"],
        ["Coerce", "Apply declared dtypes; report values that fail coercion", "coerce_dtypes()"],
        ["Impute", "Group-median by region (default), or KNN / MICE", "impute_missing()"],
        ["Outliers", "IQR and z-score flags, then winsorisation to the fences", "treat_outliers()"],
        ["Merge", "Four field sources on field_id; two benchmarks on (region, season, crop)", "merge_field_sources()"],
        ["Consistency", "Verify secondary sources agree with the register on region and season", "check_field_consistency()"],
        ["Targets", "Rule-engine stress, crop recommendation, yield attainment", "derive_crop_and_risk(), derive_yield_target()"],
        ["Features", "21 engineered interaction features", "engineer_features()"],
        ["Train", "4 candidates per head, 5-fold CV, select by macro-F1 / R²", "train_all_models()"],
    ],
    widths=[2.0, 8.6, 6.1],
)

h2("6.3  Engine 2 — Pipeline Stages")
table(
    "Table 6.2 — Engine 2 pipeline stages",
    ["Stage", "Operation", "Implementation"],
    [
        ["Ingest", "Four real feeds with retries, disk cache and licence registration", "build_source_bundle()"],
        ["Merge", "Join all feeds on a canonical hourly UTC index", "build_hourly_frame()"],
        ["Simulate", "Energy, vapour and CO₂ balances plus crop growth, hourly per zone", "simulate()"],
        ["Price", "All-in tariff from wholesale price plus levies and markup", "electricity_price_eur_kwh()"],
        ["Optimise", "16-variable differential evolution on gross margin", "optimise_day()"],
        ["Aggregate", "Zone-day summaries with energy, exhaust and growth", "summarise_daily()"],
    ],
    widths=[2.0, 8.6, 6.1],
)

h2("6.4  Feature Engineering")
p("The ten raw inputs are expanded to thirty-one features so that interactions are explicit rather "
  "than left for the model to discover. Critically, engineer_features() is a single deterministic "
  "function called both during training and during inference, which makes train/serve skew "
  "structurally impossible rather than merely tested for.")
table(
    "Table 6.3 — Engineered feature families",
    ["Family", "Features", "Rationale"],
    [
        ["Nutrient balance", "npk_total, np_ratio, nk_ratio, nutrient_vigour", "Total load and imbalance, not just individual values"],
        ["Soil chemistry", "ph_offset, ph_acidic, ph_alkaline", "Distance from neutrality; nutrient lock-out"],
        ["Water status", "moisture_deficit, moisture_excess, water_stress, recharge_balance, canopy_moisture", "Deficit and excess have different consequences"],
        ["Climate stress", "heat_index, aridity_index, gdd_proxy, vpd_proxy, climate_suitability, disease_pressure_index", "Coupled heat/humidity effects"],
        ["Regional context", "pest_pressure, regional_productivity_index", "Aggregated across all crops, so no target leakage"],
        ["Data quality", "satellite_confidence", "Penalises low-confidence NDVI composites"],
    ],
    widths=[3.0, 7.4, 6.3],
)

h2("6.5  Model Selection Protocol")
p("For each head, four candidates are wrapped in a standardisation-plus-estimator pipeline and "
  "compared by stratified five-fold cross-validation. The winner is refitted on the training "
  "split and scored once on held-out data. Selection uses macro-F1 for classification, which "
  "prevents a majority-class victory from being mistaken for quality, and R² for regression. "
  "Boosting rounds are scaled down for the ten-class problem because one tree per class per round "
  "cannot be parallelised.")

h2("6.6  Optimisation Formulation")
callout(
    "Objective",
    "maximise  margin = revenue(growth) − electricity(load × hourly price) − gas(heat demand) "
    "− purchased CO₂ − carbon cost\n"
    "over 4 six-hour blocks × 4 controls (heating setpoint, lighting fraction, CO₂ fraction, screen "
    "fraction) = 16 decision variables, subject to control bounds and the crop's biological envelope.",
)
p("The biological constraint is enforced economically rather than as a hard inequality: pushing "
  "temperature, VPD or CO₂ outside the viable band reduces modelled growth, so the optimiser is "
  "penalised for damaging the crop instead of being handed a rule it can game. The simulator "
  "vectorises over zones, so the optimiser expands that axis into a population of candidate "
  "schedules and scores an entire generation in one pass — which is why a sixteen-variable search "
  "converges in 0.4 seconds.")

# ==========================================================================
# 7. WORKING OF THE PROJECT
# ==========================================================================
h1("7.  Working of the Project")

h2("7.1  Engine 1 — End-to-End Behaviour")
p("On first run the six sources are generated and validated, producing a validation report that "
  "records range violations, category-domain violations and duplicate keys per source. Cleaning "
  "then imputes missing cells and winsorises outliers, recording counts for the audit. The four "
  "field-level sources are merged on field_id and the two benchmarks on (region, season, crop), "
  "after a consistency check confirms that each secondary source agrees with the register on "
  "region and season.")
p("Targets are derived from a documented agronomic rule engine, deliberately corrupted with "
  "realistic noise so the models face genuine irreducible error: Gaussian noise on the stress "
  "score, 12% of crop labels deviated to the second- or third-best crop, and a crop-specific "
  "perturbation on yield attainment. The three models then train, benchmark and persist to a "
  "single bundle alongside their metrics and comparison tables.")
p("At inference, ten parameters plus a region and season produce a risk class with three "
  "calibrated probabilities, a ranked crop recommendation, and an expected yield with its "
  "attainable ceiling. Average interactive latency is roughly 40 ms; batch scoring runs at about "
  "50 microseconds per field.")

h2("7.2  Engine 2 — End-to-End Behaviour")
p("The four real feeds are downloaded, cached and registered. They are merged onto a canonical "
  "hourly index for the chosen site. The physics simulator then advances indoor temperature, "
  "absolute humidity and CO₂ concentration hour by hour using semi-analytic exponential updates of "
  "the linear balances — an explicit Euler step is unstable at full ventilation, where the loss "
  "coefficient reaches roughly 84 W/m²K against a 300 kJ/m²K thermal capacity.")
p("For a selected planning day the optimiser searches the sixteen-variable control space for the "
  "schedule that maximises gross margin, using the real hourly price and grid carbon series. It "
  "returns the optimised schedule, the conventional baseline evaluated under identical "
  "conditions, the full cost decomposition, and the per-block decision table.")

h2("7.3  Dashboard Interaction")
table(
    "Table 7.1 — Dashboard structure across both engines",
    ["Engine", "Tab", "Function"],
    [
        ["Field", "Live Diagnostic", "10-parameter diagnosis updating in real time; gauge, radar, attribution, action plan; PDF/CSV export"],
        ["Field", "Simulation Studio", "Scenario presets, two-parameter response surfaces, Monte Carlo over sampled fields"],
        ["Field", "Data Explorer", "Source overview, validation report, cleaning audit, correlations, regional benchmarks"],
        ["Field", "Model Insights", "Benchmarks, confusion matrices, ROC curves, feature importance, retrain"],
        ["Field", "Audit & Reports", "Run history with full parameter snapshots and PDF/CSV/JSON export"],
        ["Greenhouse", "Control Room", "Optimise one zone-day; price and carbon context; dispatch and temperature trajectories"],
        ["Greenhouse", "Arbitrage Explorer", "Sweep many days; margin gain versus price volatility; cumulative advantage"],
        ["Greenhouse", "Data & Provenance", "Every feed with licence, merged frame, generation mix"],
        ["Greenhouse", "Model Validation", "Calibration against published yields, seasonal profile, physics invariants"],
    ],
    widths=[2.2, 3.6, 10.9],
)

h2("7.4  Deployment")
p("The application runs as a single Streamlit process with no external service dependencies "
  "beyond the one-off data download, which is cached to disk. It has been verified to serve over "
  "HTTP with a healthy endpoint and to render both engines headlessly with zero exceptions. "
  "Everything except the initial download works offline.")

# ==========================================================================
# 8. PARAMETER DETAILS
# ==========================================================================
h1("8.  Parameter Details")

h2("8.1  Engine 1 — Ten Agronomic Inputs")
table(
    "Table 8.1 — Engine 1: ten agronomic input parameters",
    ["#", "Parameter", "Unit", "Range", "Ideal band", "Weight"],
    [
        ["1", "Soil nitrogen (N)", "kg/ha", "0 – 180", "40 – 120", "0.10"],
        ["2", "Soil phosphorus (P)", "kg/ha", "0 – 140", "20 – 70", "0.07"],
        ["3", "Soil potassium (K)", "kg/ha", "0 – 200", "30 – 110", "0.07"],
        ["4", "Soil pH", "pH", "3.5 – 10.0", "6.0 – 7.5", "0.12"],
        ["5", "Soil moisture", "% VWC", "5 – 95", "30 – 65", "0.14"],
        ["6", "Air temperature", "°C", "0 – 50", "18 – 32", "0.13"],
        ["7", "Relative humidity", "%", "5 – 100", "50 – 80", "0.08"],
        ["8", "Cumulative rainfall", "mm", "0 – 400", "80 – 250", "0.12"],
        ["9", "Satellite NDVI", "index", "0.0 – 1.0", "0.45 – 0.85", "0.11"],
        ["10", "Water-table depth", "m", "0 – 25", "1.5 – 8.0", "0.06"],
    ],
    widths=[0.9, 4.4, 1.8, 3.0, 3.2, 1.7],
)
p("The weights sum to exactly 1.00 and drive the rule engine's parameter-level stress attribution.", size=9.5, italic=True, colour=MUTED)

h2("8.2  Engine 2 — Ten Greenhouse Inputs")
table(
    "Table 8.2 — Engine 2: ten greenhouse input parameters",
    ["#", "Parameter", "Unit", "Range", "Ideal band", "Role"],
    [
        ["1", "Vapour pressure deficit", "kPa", "0.15 – 3.20", "0.75 – 1.30", "Transpiration and disease pressure"],
        ["2", "Daily light integral", "mol/m²/d", "2 – 38", "14 – 24", "Primary yield lever"],
        ["3", "Indoor CO₂", "ppm", "280 – 1,800", "750 – 1,250", "Photosynthetic rate"],
        ["4", "Root-zone EC", "mS/cm", "0.4 – 6.5", "2.2 – 3.6", "Osmotic stress"],
        ["5", "Nutrient solution pH", "pH", "4.2 – 8.2", "5.50 – 6.20", "Micronutrient availability"],
        ["6", "Target harvest window", "days", "5 – 150", "25 – 75", "Forces light and heat input"],
        ["7", "Grid tariff rate", "€/MWh", "−80 – 650", "−20 – 90", "The economic driver"],
        ["8", "Exterior solar radiation", "W/m²", "0 – 1,000", "150 – 750", "Free gain and heat load"],
        ["9", "Thermal curtain deployment", "%", "0 – 100", "30 – 80", "Heat retention versus light loss"],
        ["10", "Crop strain density", "plants/m²", "0.5 – 35", "2.0 – 12.0", "Canopy interception"],
    ],
    widths=[0.9, 4.2, 1.8, 2.6, 2.6, 4.6],
)

h2("8.3  Engineered Features")
p("Engine 1 expands ten inputs to thirty-one features (see Table 6.4). Engine 2 derives dynamic "
  "quantities rather than a static feature block: indoor temperature, absolute humidity, VPD, CO₂ "
  "concentration, PAR, DLI, transpiration, condensate, heat demand, LED load, electricity "
  "consumption, gas consumption and biomass. These are state variables of the simulation, not "
  "engineered predictors.")

h2("8.4  Prediction Targets")
table(
    "Table 8.3 — Prediction and derivation targets",
    ["Engine", "Target", "Type", "Values", "Origin of label"],
    [
        ["Field", "risk_level", "3-class", "Low / Moderate / High", "Rule-engine stress score + regional pest term + noise"],
        ["Field", "recommended_crop", "10-class", "10 crops", "Crop-profile similarity + 12% label noise"],
        ["Field", "yield_attainment", "regression", "0.05 – 1.25", "Regional productivity × stress × pest × noise"],
        ["Greenhouse", "climate_stress_class", "3-class", "Optimal / Watch / Intervention", "Weighted band penalty over VPD, DLI, CO₂, EC, pH"],
        ["Greenhouse", "margin_eur_m2", "derived", "EUR/m²/day", "Revenue − electricity − gas − CO₂ − carbon"],
    ],
    widths=[2.2, 4.2, 2.4, 3.6, 4.3],
)

# ==========================================================================
# 9. RESULTS
# ==========================================================================
h1("9.  Results")

h2("9.1  Engine 1 — Model Performance")
p("All figures are on a held-out test set of 840 rows from a 4,200-row master table, after "
  "stratified five-fold cross-validated model selection.")
figure("07_field_performance", "Figure 9.1 — Measured performance of the three model heads against the crop label ceiling.")
table(
    "Table 9.1 — Engine 1: measured performance of the three model heads",
    ["Head", "Selected model", "Headline metric", "Supporting metrics"],
    [
        ["Risk classifier", "XGBoost", "Accuracy 0.730", "Macro-F1 0.730 · ROC-AUC 0.888 · Cohen's κ 0.580"],
        ["Crop recommender", "XGBoost", "Accuracy 0.731", "Macro-F1 0.692 · ROC-AUC 0.958 · ceiling 0.879"],
        ["Yield regressor", "Gradient Boosting", "R² 0.847", "MAE 0.046 of attainable yield · RMSE 0.057"],
    ],
    widths=[3.2, 3.6, 3.4, 6.5],
)
p("The risk classes are balanced at 45 / 35 / 20 (1,913 / 1,408 / 879 records), and the crop "
  "recommender's accuracy sits deliberately below its 0.879 label ceiling — which is the signature "
  "of a model that is neither leaking nor overfitting, and of labels that carry genuine ambiguity.")

h2("9.2  Engine 2 — Model Calibration")
p("The light-use coefficient is each crop's only free parameter, fitted so that modelled annual "
  "production matches the midpoint of its published Dutch/Spanish commercial range.")
table(
    "Table 9.2 — Engine 2: modelled yield against published commercial benchmarks",
    ["Crop", "Modelled (kg/m²/yr)", "Published benchmark", "Status"],
    [
        ["Tomato", "62.6", "55 – 70", "Within range"],
        ["Cucumber", "70.1", "60 – 80", "Within range"],
        ["Sweet pepper", "30.2", "25 – 35", "Within range"],
        ["Lettuce", "37.4", "30 – 45", "Within range"],
        ["Strawberry", "11.5", "8 – 15", "Within range"],
        ["Basil", "10.1", "5 – 15", "Within range"],
    ],
    widths=[3.4, 4.2, 4.2, 4.9],
)
p("Seasonal growth now tracks available light monotonically — January 83, April 216, July 235, "
  "October 136 g/m²/day — which is a direct consequence of correcting a defect found during review "
  "(see §9.4).")

h2("9.3  Engine 2 — Optimisation Results")
figure("08_greenhouse_results", "Figure 9.2 — Gross margin before and after optimisation on four real price days.")
table(
    "Table 9.3 — Engine 2 optimisation results on four real price days",
    ["Day", "Price range (€/MWh)", "Baseline margin", "Optimised", "Gain", "Growth change"],
    [
        ["2024-12-12", "107 – 873", "−0.775", "−0.276", "+64%", "69 → 3 g/m² (curtails)"],
        ["2025-03-19", "−1 – 226", "−0.048", "+0.105", "+318%", "189 → 214 g/m²"],
        ["2025-07-15", "7 – 120", "+0.231", "+0.273", "+18%", "226 → 254 g/m²"],
        ["2025-10-08", "86 – 195", "−0.055", "+0.051", "+192%", "118 → 103 g/m²"],
    ],
    widths=[2.6, 3.4, 3.0, 2.4, 1.8, 4.2],
)
p("The pattern is coherent rather than coincidental: gains scale with intraday price volatility. "
  "Flat July prices give the optimiser little to work with (+18%); the volatile days convert a "
  "loss into a profit (+192% and +318%). December remains negative even after optimisation, and "
  "that is correct — at €873/MWh, winter tomato production is genuinely uneconomic.")

h2("9.4  Verification and Testing")
p("The suite comprises 121 automated tests — 88 for Engine 1, 33 for Engine 2. Engine 2's tests "
  "include a named regression test for each physics defect found during review:")
table(
    "Table 9.4 — Physics defects found in review and their regression tests",
    ["Defect found in review", "Symptom", "Now guarded by"],
    [
        ["Boiler acted as a heat sink when the setpoint was low", "House fell 20 → 5 °C in 3 hours",
         "Idle-boiler regression test; cost-comparison test"],
        ["Evaporative cooling missing from the energy balance", "~3 K over-prediction on bright days",
         "Water-balance consistency test"],
        ["No condensation limit in the vapour balance", "Indoor VPD pinned at 0.00 for whole days",
         "Saturation-cap test"],
        ["VPD penalty cut assimilation to zero outside the band", "Blocked 386 of 761 g/m² of July potential",
         "Floored-response test; summer-outgrows-winter test"],
        ["Duplicated cost path with a convexity error", "Electricity cost ignored the load profile",
         "Shared band-penalty equivalence test"],
    ],
    widths=[6.2, 5.2, 5.3],
)
p("Additional guarantees: a leakage test asserts that no target- or crop-specific column enters "
  "the feature block; a cross-process test rebuilds the source data in two separate subprocesses "
  "and compares digests, which is what catches seed bugs that in-process tests cannot.")

# ==========================================================================
# 10. COMPARATIVE STUDY
# ==========================================================================
h1("10.  Comparative Study")
p("This section compares the work against the established systems. It is written as a fair "
  "comparison rather than a claim of superiority: three of the systems below have decades of field "
  "validation that this work cannot match, and saying otherwise would be the fastest way to lose "
  "credibility.", italic=True, size=9.5, colour=MUTED)

h2("10.1  Comparison Set")
table(
    "Table 10.1 — Systems included in the comparison",
    ["System", "Domain", "Validation basis", "Access"],
    [
        ["DSSAT", "Crop simulation, 30+ crops", "Field experiments, 40+ years", "Free registration"],
        ["APSIM", "Crop simulation, rotations", "Extensive; published meta-analysis of 76 studies", "Open source"],
        ["FAO AquaCrop", "Water productivity", "Extensive FAO field trials", "Free"],
        ["GreenLight", "Greenhouse climate + energy", "Measured heat requirements under LED/HPS", "Open source"],
        ["GreenLightPlus", "Greenhouse + building energy", "Inherits GreenLight validation", "Open source"],
        ["MPC literature", "Greenhouse climate control", "Simulation versus rule-based control", "Papers"],
        ["Kaggle crop set", "Crop classification", "Held-out accuracy, typically 99%+", "Public"],
    ],
    widths=[3.2, 4.4, 6.4, 2.7],
)

h2("10.2  Study A — Is the 99% Real?")
p("The crop-recommendation benchmark reports roughly 99.55% accuracy; this work reports 73.1%. "
  "The gap is dominated by dataset construction, and this was verified experimentally: same model, "
  "same 31 features, same split, only the label definition changed.", cite="10")
figure("01_label_noise_experiment", "Figure 10.1 — Removing deliberate label noise raises accuracy by 12.0 points without changing the model.")
figure("03_measurement_rigour", "Figure 10.2 — Evaluation controls reported: six of six in this work, none in the typical benchmark implementation.")
p("The conclusion is that headline accuracy on a synthetic, near-separable benchmark is not a "
  "meaningful basis for comparing systems. This work is not more accurate; it is more honestly "
  "measured, and it reports the ceiling that makes its accuracy interpretable.")

h2("10.3  Study B — Capability Coverage")
figure("02_capability_matrix", "Figure 10.3 — Capability coverage. Above the divider the comparators own the ground; below it, this work is alone.")
p("GreenLight and GreenLightPlus model the greenhouse better than this work does — "
  "dehumidification, cultivar parameters, sub-hourly dynamics and validation against measured data. "
  "What this work adds sits below the divider: real day-ahead prices, grid-carbon awareness, "
  "multi-zone economic optimisation and a deployable interface. Those capabilities answer a "
  "different question, and none of the comparators offer them.")

h2("10.4  Study C — Energy Cost Reduction")
figure("04_energy_savings", "Figure 10.4 — Energy cost reduction against the published MPC literature, with the absolute-value caveat stated.")
p("The MPC literature reports 12–30% savings against rule-based control. This work spans 10–82% on "
  "real Dutch prices. The upper bound arrives on high-volatility days, where a percentage of a "
  "near-zero baseline is arithmetically dramatic and economically modest: the absolute saving on "
  "the best day is roughly €0.15/m²/day. The honest claim is comparable, measured on real market "
  "data rather than a simulation.", cite="7, 8, 9")

h2("10.5  Consolidated Verdict")
figure("05_validation_gap", "Figure 10.5 — Validation evidence and crop coverage. This is the gap the project must state first.")
table(
    "Table 10.2 — Consolidated comparative verdict",
    ["Axis", "Winner", "Comment"],
    [
        ["Crop-model physical fidelity", "DSSAT / APSIM", "Decisively; decades of field validation"],
        ["Greenhouse physical fidelity", "GreenLight", "Decisively; validated against measured data"],
        ["Crop-classification accuracy", "Kaggle benchmark", "On the number only; not comparable"],
        ["Measurement honesty", "This work", "Ceiling, macro-F1, AUC, leakage and reproducibility tests"],
        ["Energy-cost savings", "Comparable", "10–82% on real prices versus 12–30% on simulation"],
        ["Real market-data integration", "This work", "Unique; no comparator ingests market data"],
        ["Multi-zone economic optimisation", "This work", "Unique; 12 zones configured"],
        ["Deployable interface", "This work", "Research scripts elsewhere"],
        ["Validation against field measurements", "All comparators", "This work has none — stated first"],
    ],
    widths=[5.4, 4.0, 7.3],
)

# ==========================================================================
# 11. EXPECTED OUTCOMES AND BENEFITS
# ==========================================================================
h1("11.  Expected Outcomes and Benefits")

h2("11.1  Technical Outcomes")
bullets([
    "A reusable multi-source ingestion layer with declarative schema contracts, three imputation "
    "strategies and three outlier detectors, transferable to any tabular domain.",
    "A single feature-engineering function shared by training and serving, eliminating a class of "
    "production bug that is normally found only after deployment.",
    "A dynamic greenhouse model with a stable semi-analytic integrator, suitable for evaluation "
    "thousands of times inside an optimiser.",
    "A sixteen-variable economic optimiser that converges in under one second, fast enough to be "
    "interactive.",
    "121 automated tests including leakage, reproducibility and physics-regression guarantees.",
])

h2("11.2  Economic Outcomes")
p("For the greenhouse engine, the quantified outcome is a margin improvement of 18–318% depending "
  "on price volatility, or in absolute terms up to roughly €0.15/m²/day on the sampled days. "
  "Extrapolated across a hectare this is a material annual figure for a commercial operation, "
  "though the extrapolation assumes the physics model is correct — which it has not been "
  "independently validated to be. For the field engine, the outcome is decision support: a "
  "risk class with calibrated confidence, a ranked crop recommendation and an expected yield with "
  "its attainable ceiling, delivered in tens of milliseconds.")

h2("11.3  Environmental Outcomes")
p("The carbon-aware dispatch mode makes grid carbon intensity a first-class cost, so load shifts "
  "away from dirty hours even when they are cheap. Because it shares one optimiser with the cost "
  "mode, the operator can see the trade-off explicitly — how much margin is forgone to reduce "
  "emissions — rather than being told a single answer.")

h2("11.4  Educational Outcomes")
bullets([
    "Demonstrates end-to-end engineering, from ingestion and validation through modelling, "
    "optimisation, interface and reporting.",
    "Demonstrates research integrity in practice: provenance labelling, label ceilings, leakage "
    "tests and a controlled experiment that refutes a claim about its own performance.",
    "Demonstrates that a model's weaknesses can be documented without invalidating its strengths.",
])

h2("11.5  Limitations and Threats to Validity")
p("These are stated plainly because they are the questions a reviewer will ask.")
numbered([
    "The greenhouse model is not validated against measured greenhouse data. This is the single "
    "largest gap and the highest-value next step.",
    "The six field datasets are synthetic. The pipeline logic is real; the values are not observed.",
    "No fertigation model: root-zone EC and pH are held at band centre, so those two response "
    "functions are currently inert.",
    "Each day is optimised independently from a cold start, so heat cannot be carried across "
    "midnight; a multi-day lookahead would earn more than reported.",
    "The humidity controller has no deadband, producing a small hourly limit cycle that a "
    "production climate computer would suppress with hysteresis.",
    "Two feeds are fetched but not consumed — the EUR/USD rate and several weather columns — which "
    "is documented rather than hidden.",
    "The +318% figure is a percentage of a near-negative baseline and should be quoted alongside "
    "its absolute value.",
])

# ==========================================================================
# 12. CONCLUSION
# ==========================================================================
h1("12.  Conclusion and Future Work")
p("AgroTech delivers two working engines on one platform. Engine 1 converts ten agronomic "
  "measurements into a risk diagnosis, a crop recommendation and a yield estimate with measured "
  "performance of 0.730 accuracy and 0.888 ROC-AUC for risk, 0.731 against an 0.879 ceiling for "
  "crop recommendation, and R² 0.847 for yield. Engine 2 couples four real public data feeds to a "
  "physics-based greenhouse model and solves an economic optimisation that improves gross margin "
  "by 18–318% across sampled days, converging in 0.4 seconds.")
p("The distinguishing contribution is not any single model. It is the combination of a real "
  "economic objective driven by live market data, with an evaluation discipline that states its "
  "own ceiling, proves its own leakage controls, and reports a controlled experiment showing that "
  "the prevailing 99% benchmark is measuring its dataset rather than its model.")
p("Future work, in order of value:")
numbered([
    "Validate the greenhouse model against a single season of measured grower data — indoor "
    "temperature, gas consumption and lighting hours. This converts every modelled claim into a "
    "measured one.",
    "Add dehumidification (fogging or heat-recovery ventilation) and cultivar-specific parameters, "
    "closing the gap to GreenLight.",
    "Extend the optimisation to a multi-day horizon with a price and weather forecast.",
    "Add a fertigation model so that EC and pH become live control variables.",
    "Reproduce the public crop-recommendation dataset inside this pipeline and publish both numbers "
    "side by side.",
])

# ==========================================================================
# REFERENCES
# ==========================================================================
h1("References")
p("Every source below was confirmed to exist, with its title, venue and URL verified from live "
  "search. Author lists, volume and page numbers were not verified and must be completed from the "
  "original paper before submission. A fabricated citation is an integrity offence and is "
  "trivially detected.", italic=True, size=9, colour=AMBER)

references = [
    "GreenLight — An open source model for greenhouses with supplemental lighting. Biosystems "
    "Engineering, 2020. https://www.sciencedirect.com/science/article/pii/S1537511020300738",
    "GreenLight documentation, based on Vanthoor (2011) and Katzin (2021). "
    "https://greenlight.readthedocs.io/en/latest/user/quick_start.html",
    "Vanthoor, B.H.E. A model-based greenhouse design method. PhD thesis, Wageningen University, 2011.",
    "Katzin, D. Energy Saving by LED Lighting in Greenhouses: A Process-Based Modelling Approach, 2021.",
    "GreenLightPlus — GreenLight coupled to EnergyPlus. https://github.com/greenpeer/GreenLightPlus",
    "A methodology for model-based greenhouse design: Part 1. Biosystems Engineering, 2011. "
    "https://www.sciencedirect.com/science/article/pii/S1537511011000948",
    "Model Predictive Control versus Traditional Relay Control in a High-Energy Greenhouse. "
    "Energies 14(11):3353, 2021. https://www.mdpi.com/1996-1073/14/11/3353",
    "Efficient Greenhouse Temperature Control with Data-Driven Robust Model Predictive Control. "
    "arXiv:1912.12666. https://arxiv.org/pdf/1912.12666",
    "Reinforcement Learning versus Model Predictive Control on Greenhouse Climate Control. "
    "arXiv:2303.06110. https://arxiv.org/abs/2303.06110",
    "Crop Recommendation Dataset. Kaggle. "
    "https://www.kaggle.com/datasets/mayurborkar/crop-recommendation-dataset",
    "Crop Recommendation dataset. IEEE DataPort. "
    "https://ieee-dataport.org/documents/crop-recommendation-dataset",
    "Crop yield prediction using machine learning: an extensive review. Smart Agricultural "
    "Technology, 2024. https://www.sciencedirect.com/science/article/pii/S2772375524003228",
    "Crop yield prediction in agriculture: a comprehensive review of machine learning approaches. "
    "Heliyon, 2024. https://www.sciencedirect.com/science/article/pii/S2405844024168673",
    "Precision agriculture for improving crop yield predictions: a review. Frontiers in Agronomy, "
    "2025. https://www.frontiersin.org/journals/agronomy/articles/10.3389/fagro.2025.1566201/pdf",
    "Recent developments of thermal energy storage applications in greenhouse horticulture, 2025. "
    "https://www.sciencedirect.com/science/article/pii/S0378778825010722",
    "Thermal energy storage-coupled heat pump systems: review. Renewable and Sustainable Energy "
    "Reviews, 2025. https://www.sciencedirect.com/science/article/pii/S1364032125008998",
    "Heat pumps with thermal storage and demand response. arXiv:2502.03124. "
    "https://arxiv.org/pdf/2502.03124",
    "Zippenfenig, P. Open-Meteo.com Weather API, 2023. https://open-meteo.com",
    "Fraunhofer ISE. Energy-Charts API. https://api.energy-charts.info",
]
for index, reference in enumerate(references, start=1):
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.left_indent = Cm(0.9)
    paragraph.paragraph_format.first_line_indent = Cm(-0.9)
    paragraph.paragraph_format.space_after = Pt(4)
    run = paragraph.add_run(f"[{index}]  ")
    run.bold = True
    run.font.size = Pt(9)
    run2 = paragraph.add_run(reference)
    run2.font.size = Pt(9)

doc.add_paragraph()
p("Datasets are generated or downloaded as described in Section 4. Source code, cached data "
  "snapshots, the comparative study (with SVG figures) and the literature review accompany this "
  "synopsis.", size=9, italic=True, colour=MUTED)

try:
    doc.save(OUT)
    size_kb = OUT.stat().st_size / 1024
    print(f"wrote {OUT}  ({size_kb:.0f} KB)")
except PermissionError:
    fallback = OUT.with_name(f"{OUT.stem}_new{OUT.suffix}")
    doc.save(fallback)
    size_kb = fallback.stat().st_size / 1024
    print(f"WARNING: {OUT.name} is open in Word and could not be overwritten.")
    print(f"wrote {fallback}  ({size_kb:.0f} KB) instead.")
    print("Close Word, then re-run this script to replace the original.")
