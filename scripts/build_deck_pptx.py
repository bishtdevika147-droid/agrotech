"""Build the PowerPoint version of the presentation, with speaker notes.

Run:  python scripts/build_deck_pptx.py
Out:  docs/AgroTech_Presentation.pptx
"""
from __future__ import annotations

import pathlib
import sys

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Emu, Inches, Pt

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from scripts.build_deck import SLIDES  # noqa: E402

CHARTS = pathlib.Path("docs/charts")
OUT = pathlib.Path("docs/AgroTech_Presentation.pptx")

GREEN = RGBColor(0x1B, 0x5E, 0x20)
GREEN_MID = RGBColor(0x2E, 0x7D, 0x32)
AMBER = RGBColor(0xE8, 0xA3, 0x3D)
AMBER_DARK = RGBColor(0xB2, 0x6A, 0x00)
TEAL = RGBColor(0x00, 0x89, 0x7B)
TEXT = RGBColor(0x1F, 0x2A, 0x24)
MUTED = RGBColor(0x6B, 0x7A, 0x6F)
LIGHT = RGBColor(0xF2, 0xF6, 0xF2)
LINE = RGBColor(0xE4, 0xEA, 0xE4)

SW, SH = 13.333, 7.5
MARGIN = 0.68
CW = SW - 2 * MARGIN

NOTES = {
    1: "Open with the frame, not the agenda. Two engines on one platform — one predicts field "
       "outcomes, one decides greenhouse control from real electricity prices. Everything else "
       "follows from that sentence.",
    2: "Set up why this is one project and not two. Both reduce to the same shape: heterogeneous "
       "data into a defensible decision. The greenhouse side adds a biological constraint on an "
       "economic objective — flag that, because it is the differentiator.",
    3: "Walk the diagram top to bottom, left then right. Emphasise: Engine 1 predicts, Engine 2 "
       "simulates then optimises. Only one of them is machine learning in the inference path. "
       "Say that before you are asked.",
    4: "Three cards, three answers. Then the point on the note line: 31 features from 10 inputs, "
       "and one deterministic function shared by training and inference — so train/serve skew is "
       "structurally impossible, not merely tested for.",
    5: "This is where you pre-empt the hardest question. Accuracy is 0.730, which sounds low — "
       "until you notice the ceiling is 0.879. The labels deliberately contain 12% deviation, so "
       "100% is unreachable by construction. Do not wait to be asked.",
    6: "Four steps. The key sentence is the note: the biological constraint is enforced "
       "economically, not as a hard rule. Damaging the crop reduces growth, so the optimiser is "
       "punished for it. Then give the parameters — 16 variables, 4 blocks, 0.4 seconds.",
    7: "Do not read the numbers. Point at the shape: gains scale with price volatility. Flat "
       "July gives +18%, volatile days give +192% and +318%. Then volunteer the caveat — the "
       "+318% day is only EUR 0.15 per square metre in absolute terms.",
    8: "The most persuasive 30 seconds in the deck. Pause on the number. The optimised margin "
       "stays negative because at EUR 873/MWh winter production genuinely is not economic. A "
       "yield maximiser would tell you to grow more. This tells you what it costs.",
    9: "Four real feeds, licences tracked, 17,544 hourly records each. Then the provenance point "
       "— interior climate is modelled and labelled as modelled, never presented as "
       "instrumentation. That was a design requirement.",
    10: "The honesty play. Same model, same features, same split — only the labels changed. "
        "Twelve points of accuracy from label construction alone. Conclusion: the benchmark "
        "measures its dataset, not its model. We are not more accurate; we are more honestly "
        "measured.",
    11: "Six evaluation controls against none. Label ceiling, macro-F1, AUC, per-class metrics, "
        "leakage tests, cross-process reproducibility. This is the least glamorous slide and one "
        "of the strongest.",
    12: "Be scrupulous here. GreenLight and GreenLightPlus model the greenhouse better than mine "
        "does — dehumidification, cultivar parameters, sub-hourly dynamics, and validation. What "
        "mine adds is below the divider: real prices, grid carbon, multi-zone margin "
        "optimisation, a deployable interface.",
    13: "Volunteer this before anyone asks. Zero years of accumulated validation against "
        "DSSAT's forty. Ten crops against thirty. Saying it first is what makes slides 5, 10 and "
        "11 credible rather than promotional.",
    14: "The engineering credentials slide. Five physics defects I found in my own model during "
        "review — the boiler acting as a heat sink, no condensation limit, and the VPD penalty "
        "cutting assimilation to zero, which blocked half the summer light. Each now has a named "
        "regression test. 121 tests total.",
    15: "Two columns: not done, and next. Read the left column slowly. Then pick the top item "
        "from the right and say that is what you would do next, and why it matters more than any "
        "UI work.",
    16: "Close on the sentence and stop. Do not summarise again. If there is time, read two or "
        "three of the evidence chips as quietly stated facts rather than boasts.",
}


def textbox(slide, text, left, top, width, height, size=13, bold=False,
            colour=TEXT, align=PP_ALIGN.LEFT, italic=False, spacing=1.15,
            anchor=MSO_ANCHOR.TOP, font="Calibri"):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = anchor
    paragraph = frame.paragraphs[0]
    paragraph.alignment = align
    paragraph.line_spacing = spacing
    run = paragraph.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = colour
    run.font.name = font
    return box


def bullet_box(slide, items, left, top, width, height, size=12.5, colour=TEXT,
               marker="—", marker_colour=AMBER, spacing=1.2):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    frame = box.text_frame
    frame.word_wrap = True
    for index, item in enumerate(items):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.line_spacing = spacing
        paragraph.space_after = Pt(6)
        run = paragraph.add_run()
        run.text = f"{marker}  "
        run.font.size = Pt(size)
        run.font.bold = True
        run.font.color.rgb = marker_colour
        run.font.name = "Calibri"
        run2 = paragraph.add_run()
        run2.text = item
        run2.font.size = Pt(size)
        run2.font.color.rgb = colour
        run2.font.name = "Calibri"
    return box


def panel(slide, left, top, width, height, accent):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = LIGHT
    shape.line.color.rgb = LINE
    shape.line.width = Pt(1)
    shape.shadow.inherit = False
    shape.adjustments[0] = 0.04
    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(left), Inches(top + 0.12), Inches(0.055), Inches(height - 0.24)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()
    bar.shadow.inherit = False
    return shape


def header(slide, slide_data):
    if slide_data.get("kicker"):
        textbox(slide, slide_data["kicker"].upper(), MARGIN, 0.42, CW, 0.3,
                size=10, bold=True, colour=AMBER_DARK)
    textbox(slide, slide_data["title"], MARGIN, 0.72, CW, 0.82,
            size=26, bold=True, colour=GREEN)
    rule = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(MARGIN), Inches(1.56), Inches(CW), Pt(1.6)
    )
    rule.fill.solid()
    rule.fill.fore_color.rgb = LINE
    rule.line.fill.background()
    rule.shadow.inherit = False


def note_line(slide, text):
    textbox(slide, text, MARGIN, 6.42, CW, 0.72, size=10.5, colour=MUTED, italic=True)


def fit_picture(slide, name, top, bottom, max_width):
    path = CHARTS / f"{name}.png"
    if not path.exists():
        textbox(slide, f"[missing figure: {name}]", MARGIN, top, CW, 0.5, colour=AMBER_DARK)
        return
    width_px, height_px = Image.open(path).size
    aspect = width_px / height_px
    max_height = bottom - top
    width = min(max_width, max_height * aspect)
    height = width / aspect
    left = (SW - width) / 2
    slide.shapes.add_picture(str(path), Inches(left), Inches(top), Inches(width), Inches(height))


def build():
    prs = Presentation()
    prs.slide_width = Inches(SW)
    prs.slide_height = Inches(SH)
    blank = prs.slide_layouts[6]

    for index, data in enumerate(SLIDES, start=1):
        slide = prs.slides.add_slide(blank)
        kind = data["kind"]

        if kind == "title":
            rule = slide.shapes.add_shape(
                MSO_SHAPE.RECTANGLE, Inches(MARGIN), Inches(3.15), Inches(1.15), Inches(0.1)
            )
            rule.fill.solid()
            rule.fill.fore_color.rgb = AMBER
            rule.line.fill.background()
            rule.shadow.inherit = False
            textbox(slide, data["title"], MARGIN, 2.0, CW, 1.1, size=54, bold=True, colour=GREEN)
            textbox(slide, data["subtitle"], MARGIN, 3.45, CW, 0.6, size=20, colour=GREEN_MID)
            textbox(slide, data["line"], MARGIN, 4.05, CW, 0.5, size=12.5, colour=MUTED)
            textbox(slide, data["meta"], MARGIN, 5.6, CW, 0.4, size=11, colour=MUTED)

        elif kind == "split" or kind == "split2":
            header(slide, data)
            gap = 0.35
            panel_w = (CW - gap) / 2
            panel(slide, MARGIN, 1.95, panel_w, 4.2, GREEN)
            panel(slide, MARGIN + panel_w + gap, 1.95, panel_w, 4.2, TEAL)

            if kind == "split":
                for offset, key in ((MARGIN, "left"), (MARGIN + panel_w + gap, "right")):
                    block = data[key]
                    textbox(slide, block["head"], offset + 0.28, 2.15, panel_w - 0.5, 0.4,
                            size=15, bold=True, colour=GREEN)
                    textbox(slide, block["body"], offset + 0.28, 2.62, panel_w - 0.5, 2.5,
                            size=12.5, spacing=1.25)
                    textbox(slide, block["foot"], offset + 0.28, 5.35, panel_w - 0.5, 0.7,
                            size=11, colour=MUTED, italic=True)
                note_line(slide, data["note"])
            else:
                for offset, key in ((MARGIN, "left"), (MARGIN + panel_w + gap, "right")):
                    block = data[key]
                    textbox(slide, block["head"], offset + 0.28, 2.15, panel_w - 0.5, 0.4,
                            size=15, bold=True,
                            colour=AMBER_DARK if key == "left" else TEAL)
                    bullet_box(slide, block["items"], offset + 0.28, 2.68, panel_w - 0.5, 3.3,
                               size=12, spacing=1.2)

        elif kind == "figure":
            header(slide, data)
            fit_picture(slide, data["figure"], top=1.85,
                        bottom=6.28 if data.get("caption") else 6.9, max_width=CW)
            if data.get("caption"):
                textbox(slide, data["caption"], MARGIN + 0.6, 6.35, CW - 1.2, 0.75,
                        size=11, colour=MUTED, align=PP_ALIGN.CENTER)

        elif kind == "stats":
            header(slide, data)
            gap = 0.32
            card_w = (CW - 2 * gap) / 3
            for position, card in enumerate(data["cols"]):
                left = MARGIN + position * (card_w + gap)
                panel(slide, left, 1.95, card_w, 3.2, GREEN)
                textbox(slide, card["label"].upper(), left + 0.26, 2.16, card_w - 0.5, 0.35,
                        size=9.5, bold=True, colour=MUTED)
                textbox(slide, card["value"], left + 0.26, 2.55, card_w - 0.5, 0.85,
                        size=25, bold=True, colour=GREEN)
                textbox(slide, card["sub"], left + 0.26, 3.45, card_w - 0.5, 1.5,
                        size=11.5, colour=MUTED, spacing=1.25)
            note_line(slide, data["note"])

        elif kind == "steps":
            header(slide, data)
            top = 1.95
            for number, (title, body) in enumerate(data["steps"], start=1):
                chip = slide.shapes.add_shape(
                    MSO_SHAPE.ROUNDED_RECTANGLE, Inches(MARGIN), Inches(top),
                    Inches(0.52), Inches(0.42)
                )
                chip.fill.solid()
                chip.fill.fore_color.rgb = GREEN
                chip.line.fill.background()
                chip.shadow.inherit = False
                frame = chip.text_frame
                frame.vertical_anchor = MSO_ANCHOR.MIDDLE
                paragraph = frame.paragraphs[0]
                paragraph.alignment = PP_ALIGN.CENTER
                run = paragraph.add_run()
                run.text = f"{number:02d}"
                run.font.size = Pt(11)
                run.font.bold = True
                run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                run.font.name = "Calibri"

                textbox(slide, title, MARGIN + 0.72, top - 0.05, CW - 0.8, 0.38,
                        size=14, bold=True, colour=GREEN)
                textbox(slide, body, MARGIN + 0.72, top + 0.34, CW - 0.8, 0.66,
                        size=11.5, colour=MUTED, spacing=1.2)
                top += 1.10
            note_line(slide, data["note"])

        elif kind == "statement":
            header(slide, data)
            textbox(slide, data["big"], MARGIN, 2.45, CW, 1.2, size=48, bold=True,
                    colour=AMBER, align=PP_ALIGN.CENTER)
            textbox(slide, data["sub"], MARGIN, 3.7, CW, 0.45, size=13, colour=MUTED,
                    align=PP_ALIGN.CENTER)
            textbox(slide, data["body"], MARGIN + 1.4, 4.25, CW - 2.8, 1.1,
                    size=14, align=PP_ALIGN.CENTER, spacing=1.25)
            textbox(slide, data["foot"], MARGIN, 5.5, CW, 0.5, size=12.5, bold=True,
                    colour=TEAL, align=PP_ALIGN.CENTER)

        elif kind == "table":
            header(slide, data)
            rows = len(data["rows"]) + 1
            cols = len(data["headers"])
            table_shape = slide.shapes.add_table(
                rows, cols, Inches(MARGIN), Inches(2.0), Inches(CW), Inches(0.5 * rows)
            )
            table = table_shape.table
            for c, heading in enumerate(data["headers"]):
                cell = table.cell(0, c)
                cell.text = ""
                cell.fill.solid()
                cell.fill.fore_color.rgb = GREEN
                paragraph = cell.text_frame.paragraphs[0]
                run = paragraph.add_run()
                run.text = heading
                run.font.size = Pt(10.5)
                run.font.bold = True
                run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                run.font.name = "Calibri"
            for r, row in enumerate(data["rows"], start=1):
                for c, value in enumerate(row):
                    cell = table.cell(r, c)
                    cell.text = ""
                    if r % 2 == 0:
                        cell.fill.solid()
                        cell.fill.fore_color.rgb = LIGHT
                    paragraph = cell.text_frame.paragraphs[0]
                    run = paragraph.add_run()
                    run.text = str(value)
                    run.font.size = Pt(10.5)
                    run.font.color.rgb = TEXT
                    run.font.name = "Calibri"
            table.columns[0].width = Inches(CW * 0.34)
            for c in range(1, cols):
                table.columns[c].width = Inches(CW * (0.66 / (cols - 1)))
            note_line(slide, data["note"])

        elif kind == "list":
            header(slide, data)
            top = 1.95
            for title, body in data["items"]:
                bar = slide.shapes.add_shape(
                    MSO_SHAPE.RECTANGLE, Inches(MARGIN), Inches(top + 0.05),
                    Inches(0.05), Inches(0.72)
                )
                bar.fill.solid()
                bar.fill.fore_color.rgb = AMBER
                bar.line.fill.background()
                bar.shadow.inherit = False
                textbox(slide, title, MARGIN + 0.25, top, CW - 0.35, 0.32,
                        size=13, bold=True, colour=GREEN)
                textbox(slide, body, MARGIN + 0.25, top + 0.31, CW - 0.35, 0.5,
                        size=11, colour=MUTED, spacing=1.15)
                top += 0.88
            note_line(slide, data["note"])

        elif kind == "close":
            textbox(slide, data["title"], MARGIN, 1.15, CW, 0.7, size=26, bold=True, colour=GREEN)
            textbox(slide, data["body"], MARGIN, 2.15, CW - 1.0, 2.2, size=17, spacing=1.3)
            left = MARGIN
            top = 4.7
            for pill in data["pills"]:
                width = 0.14 * len(pill) + 0.42
                if left + width > SW - MARGIN:
                    left = MARGIN
                    top += 0.6
                shape = slide.shapes.add_shape(
                    MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top),
                    Inches(width), Inches(0.46)
                )
                shape.fill.solid()
                shape.fill.fore_color.rgb = LIGHT
                shape.line.color.rgb = LINE
                shape.shadow.inherit = False
                frame = shape.text_frame
                frame.vertical_anchor = MSO_ANCHOR.MIDDLE
                paragraph = frame.paragraphs[0]
                paragraph.alignment = PP_ALIGN.CENTER
                run = paragraph.add_run()
                run.text = pill
                run.font.size = Pt(10.5)
                run.font.bold = True
                run.font.color.rgb = GREEN
                run.font.name = "Calibri"
                left += width + 0.16

        # Slide number + speaker notes
        textbox(slide, f"{index:02d}", SW - MARGIN - 0.6, 0.42, 0.6, 0.3,
                size=9.5, bold=True, colour=RGBColor(0xC7, 0xD3, 0xC9), align=PP_ALIGN.RIGHT)
        if index in NOTES:
            slide.notes_slide.notes_text_frame.text = NOTES[index]

    prs.save(OUT)
    print(f"wrote {OUT}  ({OUT.stat().st_size / 1024:.0f} KB, {len(SLIDES)} slides with notes)")


if __name__ == "__main__":
    build()
