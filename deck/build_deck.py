#!/usr/bin/env python3
"""Build the presentation deck for the traffic signal control project.

    python deck/build_deck.py

Writes deck/slides.pptx. Every number on a slide is copied from docs/, and the
source of each one is listed in deck/source-notes.txt.
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "deck" / "slides.pptx"
ASSETS = ROOT / "deck" / "assets"

W, H = 13.333, 7.5
M = 0.85  # left and right margin

INK = RGBColor(0x2A, 0x25, 0x21)
DIM = RGBColor(0x6F, 0x66, 0x5E)
TERRA = RGBColor(0x9C, 0x5B, 0x43)
SLATE = RGBColor(0x52, 0x6D, 0x7A)
OLIVE = RGBColor(0x61, 0x70, 0x42)
BG = RGBColor(0xF7, 0xF2, 0xEA)
HAIR = RGBColor(0xD9, 0xD0, 0xC3)
SERIF = "Cambria"
SANS = "Calibri"

# The team, copied from the Phase 1 proposal: Traffic_Signal_Control_Phase1.docx,
# page 1, "PROJECT TEAM" table. Full names and student IDs, in the proposal's order.
TEAM = [
    ("ابراهيم حمدى ابراهيم محمد", "931230009"),
    ("زينب احمد انور خليل", "931230127"),
    ("احمد رجب صابر عبدالجليل", "931230026"),
    ("افنان محمد امين سعد", "931250541"),
]
ARABIC = "Arial"  # has Arabic coverage in PowerPoint on Windows and macOS


def flat(shape):
    """Drop the theme style (and its shadow) so the shape reads as a printed panel."""
    from pptx.oxml.ns import qn

    style = shape._element.find(qn("p:style"))
    if style is not None:
        shape._element.remove(style)
    shape.shadow.inherit = False


def transparent_chart(chart):
    """Give the chart area and plot area no fill, so the slide background shows through."""
    from pptx.oxml.ns import qn

    space = chart._chartSpace
    for tag in ("c:spPr",):
        for element in space.findall(qn(tag)):
            space.remove(element)
    sp_pr = space.makeelement(qn("c:spPr"), {})
    sp_pr.append(sp_pr.makeelement(qn("a:noFill"), {}))
    line = sp_pr.makeelement(qn("a:ln"), {})
    line.append(line.makeelement(qn("a:noFill"), {}))
    sp_pr.append(line)
    space.find(qn("c:chart")).addnext(sp_pr)
    for area in space.iter(qn("c:plotArea")):
        for element in area.findall(qn("c:spPr")):
            area.remove(element)
        plot_pr = area.makeelement(qn("c:spPr"), {})
        plot_pr.append(plot_pr.makeelement(qn("a:noFill"), {}))
        line = plot_pr.makeelement(qn("a:ln"), {})
        line.append(line.makeelement(qn("a:noFill"), {}))
        plot_pr.append(line)
        area.append(plot_pr)


def blank(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = BG
    return slide


def txt(slide, x, y, w, h, text, size=16, font=SANS, color=INK, bold=False,
        italic=False, align=PP_ALIGN.LEFT, spacing=1.12, after=0, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = anchor
    frame.margin_left = 0
    frame.margin_right = 0
    frame.margin_top = 0
    frame.margin_bottom = 0
    lines = text.split("\n")
    for index, line in enumerate(lines):
        para = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        para.alignment = align
        para.line_spacing = spacing
        para.space_after = Pt(after)
        run = para.add_run()
        run.text = line
        run.font.size = Pt(size)
        run.font.name = font
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = color
    return box


def rtl(slide, x, y, w, h, lines, size=15, font=ARABIC, color=INK, bold=False,
        align=PP_ALIGN.RIGHT, spacing=1.2):
    """A right-to-left text block: one paragraph per line, marked rtl so Arabic reads right."""
    box = txt(slide, x, y, w, h, "\n".join(lines), size=size, font=font, color=color,
              bold=bold, align=align, spacing=spacing)
    from pptx.oxml.ns import qn

    for para in box.text_frame.paragraphs:
        p_pr = para._p.get_or_add_pPr()
        p_pr.set("rtl", "1")
        for run in para.runs:
            r_pr = run.font._rPr
            cs = r_pr.find(qn("a:cs"))
            if cs is None:
                cs = r_pr.makeelement(qn("a:cs"), {})
                r_pr.append(cs)
            cs.set("typeface", font)  # Arabic takes the complex-script face, not the latin one
    return box


def eyebrow(slide, text, y=0.52):
    txt(slide, M, y, 8.0, 0.24, text.upper(), size=10, color=TERRA, bold=True)


def title(slide, text, y=0.82, size=31, w=None):
    txt(slide, M, y, w or (W - 2 * M), 1.5, text, size=size, font=SERIF, color=INK, spacing=1.05)


def rule(slide, y, x=M, w=None, color=HAIR):
    line = slide.shapes.add_connector(1, Inches(x), Inches(y), Inches(x + (w or (W - 2 * M))), Inches(y))
    line.line.color.rgb = color
    line.line.width = Pt(0.75)


def footer(slide, number, total=15):
    rule(slide, H - 0.62, color=HAIR)
    txt(slide, M, H - 0.5, 8.0, 0.22, "Traffic signal control with four agents", size=9, color=DIM)
    txt(slide, W - M - 1.2, H - 0.5, 1.2, 0.22, f"{number} / {total}", size=9, color=DIM, align=PP_ALIGN.RIGHT)


def note(slide, text, y, size=12.5, color=DIM, italic=True):
    txt(slide, M, y, W - 2 * M, 0.5, text, size=size, color=color, italic=italic)


NOTES = [
    "Final report for the RL course project. The deck follows the report: what was built, what the "
    "measurements show, and what they do not.",
    "Three questions from the brief, answered in this order.",
    "One SUMO run per episode. The four junctions are the four agents.",
    "Everything an agent needs is in 17 numbers. The safety rules sit outside the policy, so no "
    "controller can break them.",
    "Say the honest part early: four agents, one shared policy, identical behaviour. The four-policy "
    "case is a separate study with its own network and rewards.",
    "Both methods pair the seeds, so every controller sees the same vehicles.",
    "Learned controllers are 29 to 37 s per vehicle below the fixed plan. DQN leads on three "
    "profiles; on heavy demand the gap is inside the seed noise.",
    "The policy asks to switch every time. A three-line minimum-cycle controller matches it to the "
    "last decimal, so the gain is the cycle length, not adaptation.",
    "The fourth attempt changes the action space instead of the reward: a third action skips the next "
    "green stage, and four entries say whether the left turn it would serve has anyone waiting. "
    "Skipping an empty left turn is worth 14.5 to 19.8 s per vehicle. PPO still never skips; DQN "
    "skips 7.4% of decisions and beats the minimum cycle on all four profiles.",
    "Divergence is not quality: DQN disagrees and wins, the queue-pressure rule disagrees and loses.",
    "At 150 m a rule that ignores what it pushes downstream is 2.6 times worse. Four policies trained "
    "on different rewards still agree.",
    "Attribution on real decisions: no entry moves the decision much, because the policy is "
    "saturated. The ordering still says what it reads.",
    "The replay page, one self-contained HTML file. Open it if there is time: play, scrub, and the "
    "four explained decisions.",
    "The limits, stated plainly.",
    "Three takeaways, then questions.",
]

def build():
    prs = Presentation()
    prs.slide_width = Inches(W)
    prs.slide_height = Inches(H)

    # 1 ---------------------------------------------------------------- cover
    s = blank(prs)
    rule(s, 1.05, color=INK)
    txt(s, M, 1.28, 9.6, 0.3, "REINFORCEMENT LEARNING PROJECT", size=11, color=TERRA, bold=True)
    txt(s, M, 1.72, 10.6, 2.4,
        "Traffic signal control\nwith four agents", size=54, font=SERIF, spacing=1.02)
    txt(s, M, 3.98, 9.4, 0.5,
        "Multi-agent reinforcement learning and explainable AI on a 2 x 2 SUMO grid",
        size=19, color=DIM, spacing=1.2)
    rule(s, 4.42, color=HAIR)
    txt(s, M, 4.86, 5.6, 1.4,
        "Faculty of Computers and Information, Helwan National University\n"
        "Reinforcement Learning course project",
        size=14, color=INK, spacing=1.35)
    txt(s, M, 5.78, 5.6, 0.4, "Final report, Phase 2 and Phase 3  ·  December 2026",
        size=12, color=DIM)
    txt(s, W - M - 3.0, 4.56, 3.0, 0.24, "TEAM", size=10, color=TERRA, bold=True,
        align=PP_ALIGN.RIGHT)
    for row, (name, student_id) in enumerate(TEAM):
        y = 4.88 + 0.44 * row
        rtl(s, 7.7, y, 4.8, 0.4, [name], size=14)
        txt(s, 6.2, y + 0.04, 1.3, 0.3, student_id, size=12, color=DIM, align=PP_ALIGN.RIGHT)
    txt(s, W - M - 5.4, 1.3, 5.4, 0.3, "SUMO 1.29  ·  PPO and DQN  ·  five seeds", size=11,
        color=DIM, align=PP_ALIGN.RIGHT)

    # 2 ------------------------------------------------------------- questions
    s = blank(prs)
    eyebrow(s, "The brief")
    title(s, "Three questions, one small network")
    items = [
        ("1", "Does a learned controller beat a fixed-time plan?",
         "Four connected junctions, the same vehicles for every controller, five seeds."),
        ("2", "Can four agents be given their own decisions?",
         "One agent per junction, its own observation, its own action, its own reward."),
        ("3", "Can we say what the learned policy responds to?",
         "Two attribution methods on decisions the policy actually took."),
    ]
    y = 2.35
    for num, head, body in items:
        txt(s, M, y, 0.5, 0.4, num, size=22, font=SERIF, color=TERRA)
        txt(s, M + 0.6, y - 0.02, 9.6, 0.4, head, size=21, font=SERIF)
        txt(s, M + 0.6, y + 0.42, 9.9, 0.6, body, size=15, color=DIM, spacing=1.2)
        y += 1.42
    footer(s, 2)

    # 3 ---------------------------------------------------------------- setup
    s = blank(prs)
    eyebrow(s, "The environment")
    title(s, "Four junctions, one SUMO grid")
    facts = [
        ("4", "signalised junctions, 400 m apart"),
        ("2", "lanes per direction, 50 km/h"),
        ("4", "green stages, then a 3 s yellow"),
        ("17", "values in each agent's observation"),
        ("6", "demand profiles on this grid, two changing mid-episode"),
    ]
    y = 2.42
    for big, small in facts:
        txt(s, M, y - 0.06, 0.9, 0.5, big, size=24, font=SERIF, color=TERRA)
        txt(s, M + 0.95, y, 5.2, 0.4, small, size=14.5, color=INK, spacing=1.1)
        y += 0.78
    note(s, "900 s per episode, measured over the last 600 s.", 6.55, size=12.5)
    # grid diagram
    gx, gy, step = 8.55, 2.55, 1.35
    for i in range(2):
        for j in range(2):
            cx, cy = gx + i * step, gy + j * step
            conn = s.shapes.add_connector(1, Inches(gx - 0.5), Inches(cy), Inches(gx + step + 0.5), Inches(cy))
            conn.line.color.rgb = HAIR
            conn.line.width = Pt(1.5)
            conn2 = s.shapes.add_connector(1, Inches(cx), Inches(gy - 0.5), Inches(cx), Inches(gy + step + 0.5))
            conn2.line.color.rgb = HAIR
            conn2.line.width = Pt(1.5)
    for i in range(2):
        for j in range(2):
            cx, cy = gx + i * step, gy + j * step
            dot = s.shapes.add_shape(9, Inches(cx - 0.11), Inches(cy - 0.11), Inches(0.22), Inches(0.22))
            dot.fill.solid()
            dot.fill.fore_color.rgb = TERRA
            dot.line.fill.background()
    for label, x, y2 in (("J00", gx - 0.42, gy - 0.34), ("J01", gx + step - 0.42, gy - 0.34),
                         ("J10", gx - 0.42, gy + step - 0.34), ("J11", gx + step - 0.42, gy + step - 0.34)):
        txt(s, x, y2, 0.6, 0.25, label, size=10, color=DIM, bold=True)
    txt(s, gx - 0.6, gy + step + 0.75, 3.4, 0.3, "one agent per junction", size=11, color=DIM, italic=True)
    footer(s, 3)

    # 4 ------------------------------------------------------- RL formulation
    s = blank(prs)
    eyebrow(s, "What one agent is")
    title(s, "Seventeen values in, three actions out")
    cols = [
        ("Observation", "17 values", [
            "queue length on each of its four approaches",
            "accumulated waiting time on each approach",
            "its current green stage, one-hot",
            "how long that green has run",
            "neighbour queues; 21 values with the four left-turn queues",
        ]),
        ("Action", "3 values", [
            "keep the green stage it is serving",
            "move to the next legal stage",
            "skip the next green stage (off by default)",
            "masked during the minimum green and the clearance",
            "one decision every 5 s",
        ]),
        ("Reward", "- (W + Q)", [
            "W: waiting time over the interval",
            "Q: queue length on the approaches",
            "both normalised, weights 1 and 1",
            "paid per junction, not network-wide",
            "no cost for switching in the main study",
        ]),
    ]
    x = M
    for head, big, lines in cols:
        txt(s, x, 2.35, 3.6, 0.3, head.upper(), size=10, color=TERRA, bold=True)
        txt(s, x, 2.62, 3.6, 0.5, big, size=26, font=SERIF)
        rule(s, 3.18, x=x, w=3.55, color=HAIR)
        yy = 3.32
        for line in lines:
            txt(s, x, yy, 3.6, 0.6, line, size=13, color=INK, spacing=1.12)
            yy += 0.56
        x += 3.95
    note(s, "Safety limits are enforced by the environment, so no controller can shorten a green, "
            "skip a clearance or serve two conflicting stages.", 6.42, size=12.5)
    footer(s, 4)

    # 5 ------------------------------------------------------------ four agents
    s = blank(prs)
    eyebrow(s, "Multi-agent framing")
    title(s, "Four agents, one shared policy")
    txt(s, M, 2.3, 5.5, 2.6,
        "Each agent owns one junction and nothing else: its own observation, its own action, its own "
        "reward, and no way to touch a neighbour's signal.", size=15.5, spacing=1.25)
    txt(s, M, 4.35, 5.5, 1.8,
        "They are coupled through the road, not through the code: what one junction discharges is the "
        "queue the next one sees.", size=15.5, spacing=1.25)
    box = s.shapes.add_shape(5, Inches(6.95), Inches(2.25), Inches(5.5), Inches(3.05))
    box.fill.solid()
    box.fill.fore_color.rgb = RGBColor(0xEF, 0xE7, 0xDA)
    box.line.fill.background()
    flat(box)
    txt(s, 7.2, 2.45, 5.0, 0.3, "WHAT THE DEFAULT RUN DELIVERS", size=10, color=TERRA, bold=True)
    txt(s, 7.2, 2.78, 5.0, 2.8,
        "One PPO policy is shared by all four agents. Identical observations give identical decisions: "
        "in the recorded episode the four junctions served different stages in 0 of 120 decision instants.",
        size=14, spacing=1.25)
    txt(s, 7.2, 4.22, 5.0, 1.0,
        "Four policies that are free to differ exist in the coupled-network study, which is a separate "
        "run with its own network and rewards.", size=12, color=DIM, spacing=1.2)
    footer(s, 5)

    # 6 ---------------------------------------------------------------- method
    s = blank(prs)
    eyebrow(s, "Method")
    title(s, "Two measurements, both paired")
    heads = [
        ("Method 1", "Paired multi-seed comparison",
         "Five seeds, four demand profiles, three controllers. Every controller gets the same vehicles "
         "for a given seed, so the seeds are paired rather than averaged.",
         "Waiting time per vehicle, mean queue, throughput, travel time."),
        ("Method 2", "Coordination ablation",
         "The same PPO recipe with the neighbouring-queue entries zeroed, so each junction sees only "
         "its own approaches. Then the two policies are compared decision by decision.",
         "240 decisions, two independent training runs."),
    ]
    x = M
    for tag, head, body, tail in heads:
        txt(s, x, 2.4, 5.4, 0.3, tag.upper(), size=10, color=TERRA, bold=True)
        txt(s, x, 2.68, 5.4, 0.5, head, size=21, font=SERIF)
        rule(s, 3.25, x=x, w=5.3, color=HAIR)
        txt(s, x, 3.42, 5.3, 1.6, body, size=14, color=INK, spacing=1.25)
        txt(s, x, 5.15, 5.3, 0.7, tail, size=12, color=DIM, spacing=1.2, italic=True)
        x += 5.85
    rule(s, 5.9, color=HAIR)
    txt(s, M, 6.05, 11.6, 0.3,
        "Seeds 1-5  ·  900 s episodes, measured over the last 600 s  ·  same vehicles for every controller",
        size=12, color=DIM)
    footer(s, 6)

    # 7 --------------------------------------------------------------- results
    s = blank(prs)
    eyebrow(s, "Result")
    title(s, "Every learned controller beats the fixed plan")
    data = CategoryChartData()
    data.categories = ["low", "moderate", "heavy", "asymmetric"]
    data.add_series("Fixed-time plan", (75.7, 78.5, 91.9, 86.7))
    data.add_series("PPO", (45.6, 46.5, 62.9, 57.0))
    data.add_series("DQN", (38.7, 41.5, 58.5, 50.1))
    frame = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(M), Inches(2.2),
                               Inches(7.5), Inches(3.9), data)
    chart = frame.chart
    transparent_chart(chart)
    chart.has_legend = True
    chart.legend.position = XL_LEGEND_POSITION.BOTTOM
    chart.legend.include_in_layout = False
    chart.legend.font.size = Pt(11)
    chart.legend.font.name = SANS
    chart.legend.font.color.rgb = INK
    chart.has_title = False
    plot = chart.plots[0]
    plot.gap_width = 70
    plot.overlap = -10
    for series, colour in zip(plot.series, (SLATE, TERRA, OLIVE)):
        series.format.fill.solid()
        series.format.fill.fore_color.rgb = colour
    value_axis = chart.value_axis
    value_axis.maximum_scale = 100
    value_axis.minimum_scale = 0
    value_axis.has_major_gridlines = True
    value_axis.major_gridlines.format.line.color.rgb = HAIR
    value_axis.major_gridlines.format.line.width = Pt(0.5)
    value_axis.tick_labels.font.size = Pt(10)
    value_axis.tick_labels.font.name = SANS
    value_axis.tick_labels.font.color.rgb = DIM
    value_axis.format.line.fill.background()
    category_axis = chart.category_axis
    category_axis.tick_labels.font.size = Pt(12)
    category_axis.tick_labels.font.name = SANS
    category_axis.tick_labels.font.color.rgb = INK
    category_axis.format.line.color.rgb = HAIR
    txt(s, M, 6.18, 7.4, 0.3, "Mean waiting time, seconds per vehicle", size=11, color=DIM)
    txt(s, 8.75, 2.3, 3.7, 3.6,
        "The learned controllers sit 29 to 37 s per vehicle below the fixed plan, while their own "
        "spread over five seeds is a few seconds.", size=14.5, spacing=1.25)
    txt(s, 8.75, 4.55, 3.7, 1.6,
        "DQN leads on three profiles at a matched training budget; on heavy demand the 4.4 s gap is "
        "inside the seed noise.", size=12, color=DIM, spacing=1.2)
    footer(s, 7)

    # 8 ---------------------------------------------------------- what it learned
    s = blank(prs)
    eyebrow(s, "What the policy actually does")
    title(s, "The gain is cycle length, not adaptation")
    txt(s, M, 2.3, 6.1, 2.2,
        "Across 500 decisions taken under moderate and heavy demand the policy asked to switch in "
        "every one: the probability stayed between 0.954 and 0.975, and the preferred action was "
        "switch 100% of the time.", size=15, spacing=1.28)
    txt(s, M, 4.05, 6.1, 1.6,
        "The safety rules mask that request during a minimum green and a clearance, so the behaviour "
        "is: switch at the earliest legal moment, every time. A 10 s green and a 3 s clearance give a "
        "13 s stage and a 52 s cycle, against 112 s for the fixed plan.",
        size=15, spacing=1.28)
    rows = [("Seed 42", "low", "44.49", "44.49"), ("Seed 42", "moderate", "47.95", "47.95"),
            ("Seed 43", "heavy", "56.62", "56.62"), ("Seed 43", "asymmetric", "68.63", "68.63")]
    tbl = s.shapes.add_table(5, 4, Inches(7.55), Inches(2.35), Inches(4.9), Inches(2.1)).table
    heads = ("Seed", "Profile", "PPO", "Three lines")
    for c, head in enumerate(heads):
        cell = tbl.cell(0, c)
        cell.text = head
        para = cell.text_frame.paragraphs[0]
        para.runs[0].font.size = Pt(11)
        para.runs[0].font.name = SANS
        para.runs[0].font.bold = True
        para.runs[0].font.color.rgb = TERRA
    for c in range(4):
        head_cell = tbl.cell(0, c)
        head_cell.fill.solid()
        head_cell.fill.fore_color.rgb = BG
    for r, row in enumerate(rows, start=1):
        for c, value in enumerate(row):
            cell = tbl.cell(r, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(0xFC, 0xF8, 0xF1) if r % 2 else BG
            cell.text = value
            para = cell.text_frame.paragraphs[0]
            para.runs[0].font.size = Pt(12)
            para.runs[0].font.name = SANS
            para.runs[0].font.color.rgb = INK
    txt(s, 7.55, 4.62, 4.9, 0.3, "Waiting time, s per vehicle: the learned policy and a three-line "
                                  "controller, identical in 8 of 8 episodes.", size=11, color=DIM,
        spacing=1.2)
    txt(s, 7.55, 5.35, 4.9, 1.0,
        "The comparison against the fixed plan is real, but it measures the cycle length, not a "
        "response to traffic.", size=12.5, color=INK, spacing=1.25, italic=True)
    footer(s, 8)

    # 9 ------------------------------------------------------- stage skipping
    s = blank(prs)
    eyebrow(s, "Fourth attempt")
    title(s, "An action space where judgement is worth something")
    txt(s, M, 2.3, 6.0, 2.4,
        "The main study leaves the controller nothing to decide: the shortest legal cycle is the best "
        "answer, so no policy can gain by reading the traffic. The fourth attempt changes the action "
        "space instead of the reward.", size=14.5, spacing=1.25)
    txt(s, M, 4.15, 6.0, 2.3,
        "A third action skips the next green stage: the junction runs its yellow, then opens the stage "
        "after the one it passed over, and the skipped stage is never green. Four more observation "
        "entries say how many vehicles are waiting to turn left on each approach, which is what makes "
        "the skip a judgement rather than a guess.", size=14.5, spacing=1.25)
    rows = [("share of decisions that skip", "0.0%", "7.4%"),
            ("decisions moved by the counterfactual probe", "0.0%", "29.5%"),
            ("waiting, moderate, s per vehicle", "46.54", "35.15"),
            ("beats the minimum cycle on", "0 of 4 profiles", "4 of 4 profiles")]
    tbl = s.shapes.add_table(len(rows) + 1, 3, Inches(7.05), Inches(2.35), Inches(5.4), Inches(2.4)).table
    heads = ("Five seeds", "PPO skip", "DQN skip")
    for c, head in enumerate(heads):
        cell = tbl.cell(0, c)
        cell.text = head
        para = cell.text_frame.paragraphs[0]
        para.runs[0].font.size = Pt(11)
        para.runs[0].font.name = SANS
        para.runs[0].font.bold = True
        para.runs[0].font.color.rgb = TERRA
        cell.fill.solid()
        cell.fill.fore_color.rgb = BG
    for r, row in enumerate(rows, start=1):
        for c, value in enumerate(row):
            cell = tbl.cell(r, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(0xFC, 0xF8, 0xF1) if r % 2 else BG
            cell.text = value
            para = cell.text_frame.paragraphs[0]
            para.runs[0].font.size = Pt(12)
            para.runs[0].font.name = SANS
            para.runs[0].font.color.rgb = INK
    txt(s, 7.05, 4.95, 5.4, 1.0,
        "Skipping a protected left turn nobody is waiting at is worth 14.5 to 19.8 s per vehicle "
        "against the shortest legal cycle, on every profile and every seed.",
        size=12.5, color=INK, spacing=1.25, italic=True)
    txt(s, 7.05, 6.05, 5.4, 0.9,
        "The two learned policies part company here: PPO never skips, DQN does and wins. The failure "
        "is in the learner, not in the environment.", size=12, color=DIM, spacing=1.2)
    footer(s, 9)

    # 9 --------------------------------------------------------------- divergence
    s = blank(prs)
    eyebrow(s, "Independence")
    title(s, "Independence is not quality")
    txt(s, M, 2.28, 5.7, 1.9,
        "How often did the four junctions serve different stages at the same decision instant, on the "
        "loose grid, over five seeds and 121 instants per episode?", size=15, spacing=1.28)
    data = CategoryChartData()
    data.categories = ["fixed-time", "minimum cycle", "queue pressure", "PPO", "DQN"]
    data.add_series("Share of instants with differing stages", (0.0, 0.0, 62.5, 0.0, 100.0))
    frame = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(M - 0.1), Inches(3.9),
                               Inches(6.6), Inches(2.6), data)
    chart = frame.chart
    transparent_chart(chart)
    chart.has_legend = False
    chart.has_title = False
    plot = chart.plots[0]
    plot.gap_width = 55
    series = plot.series[0]
    series.format.fill.solid()
    series.format.fill.fore_color.rgb = SLATE
    for index in (2, 4):
        point = series.points[index]
        point.format.fill.solid()
        point.format.fill.fore_color.rgb = TERRA
    value_axis = chart.value_axis
    value_axis.maximum_scale = 100
    value_axis.minimum_scale = 0
    value_axis.has_major_gridlines = True
    value_axis.major_gridlines.format.line.color.rgb = HAIR
    value_axis.major_gridlines.format.line.width = Pt(0.5)
    value_axis.tick_labels.font.size = Pt(10)
    value_axis.tick_labels.font.name = SANS
    value_axis.tick_labels.font.color.rgb = DIM
    value_axis.format.line.fill.background()
    chart.category_axis.tick_labels.font.size = Pt(11)
    chart.category_axis.tick_labels.font.name = SANS
    chart.category_axis.tick_labels.font.color.rgb = INK
    chart.category_axis.format.line.color.rgb = HAIR
    txt(s, M, 6.55, 6.6, 0.3, "Percent of decision instants where the four stages differed",
        size=11, color=DIM)
    txt(s, 7.75, 2.3, 4.7, 2.0,
        "DQN is the only controller whose agents disagreed, and it is the best controller on that "
        "grid at moderate demand: 41.47 s per vehicle against PPO's 46.54.", size=14, spacing=1.28)
    txt(s, 7.75, 4.35, 4.7, 2.2,
        "The queue-pressure rule also disagrees, in 62.5% of instants, and it is the worst of the "
        "five. What separates them is not how often the agents disagree but whether the disagreement "
        "does anything.", size=13, color=DIM, spacing=1.25)
    footer(s, 10)

    # 10 ------------------------------------------------------------ coupled network
    s = blank(prs)
    eyebrow(s, "Interaction")
    title(s, "When a queue can reach the next junction")
    txt(s, M, 2.25, 4.85, 1.9,
        "The main grid keeps junctions 400 m apart, so no agent can hurt another. The coupled study "
        "shortens the links to 150 m, spreads 1900 veh/h unevenly and charges each junction for the "
        "queue it pushes downstream.", size=14.5, spacing=1.25)
    cats = ["queue pressure", "fixed, 112 s", "fixed, 12 s", "minimum cycle", "PPO shared", "PPO per junction"]
    vals = (144.46, 85.86, 57.13, 55.47, 55.47, 55.47)
    data = CategoryChartData()
    data.categories = cats
    data.add_series("Waiting time, s per vehicle", vals)
    frame = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(6.05), Inches(2.1),
                               Inches(6.4), Inches(4.2), data)
    chart = frame.chart
    transparent_chart(chart)
    chart.has_legend = False
    chart.has_title = False
    plot = chart.plots[0]
    plot.gap_width = 45
    series = plot.series[0]
    series.format.fill.solid()
    series.format.fill.fore_color.rgb = SLATE
    point = series.points[0]
    point.format.fill.solid()
    point.format.fill.fore_color.rgb = TERRA
    value_axis = chart.value_axis
    value_axis.maximum_scale = 160
    value_axis.minimum_scale = 0
    value_axis.has_major_gridlines = True
    value_axis.major_gridlines.format.line.color.rgb = HAIR
    value_axis.major_gridlines.format.line.width = Pt(0.5)
    value_axis.tick_labels.font.size = Pt(10)
    value_axis.tick_labels.font.name = SANS
    value_axis.tick_labels.font.color.rgb = DIM
    value_axis.format.line.fill.background()
    chart.category_axis.tick_labels.font.size = Pt(11)
    chart.category_axis.tick_labels.font.name = SANS
    chart.category_axis.tick_labels.font.color.rgb = INK
    chart.category_axis.format.line.color.rgb = HAIR
    txt(s, M, 4.3, 4.85, 2.2,
        "A rule that looks only at its own approaches is 2.6 times worse here: 144.46 s per vehicle "
        "against 55.47, and its queue is nearly three times as long.", size=13.5, spacing=1.25)
    txt(s, M, 5.95, 4.85, 1.0,
        "Four policies trained on four different rewards still agree: 0.0% of instants differing.",
        size=12, color=DIM, spacing=1.2, italic=True)
    footer(s, 11)

    # 11 --------------------------------------------------------------- explainability
    s = blank(prs)
    eyebrow(s, "Explainability")
    title(s, "What the policy responds to")
    txt(s, M, 2.25, 4.7, 1.7,
        "Permutation importance on 250 real decisions: each observation entry is shuffled 20 times "
        "and the change in the probability of switching is recorded.", size=14, spacing=1.25)
    txt(s, M, 3.95, 4.7, 1.7,
        "No entry moves the decision by more than 0.0067. The policy is saturated: every sampled "
        "decision prefers switching, so no observation can change the action.",
        size=14, spacing=1.25)
    txt(s, M, 5.65, 4.7, 1.0,
        "The ordering still says what the network reads: the current stage first, the neighbouring "
        "queues last.", size=12, color=DIM, spacing=1.2, italic=True)
    entries = ["stage_0", "stage_1", "stage_2", "stage_3", "waiting_south", "queue_west",
               "queue_south", "queue_east"]
    values = (0.0067, 0.0060, 0.0050, 0.0048, 0.0013, 0.0011, 0.0009, 0.0009)
    data = CategoryChartData()
    data.categories = entries
    data.add_series("Mean change in P(switch)", values)
    frame = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(5.85), Inches(2.2),
                               Inches(6.6), Inches(3.9), data)
    chart = frame.chart
    transparent_chart(chart)
    chart.has_legend = False
    chart.has_title = False
    plot = chart.plots[0]
    plot.gap_width = 45
    series = plot.series[0]
    series.format.fill.solid()
    series.format.fill.fore_color.rgb = TERRA
    value_axis = chart.value_axis
    value_axis.maximum_scale = 0.008
    value_axis.minimum_scale = 0
    value_axis.has_major_gridlines = True
    value_axis.major_gridlines.format.line.color.rgb = HAIR
    value_axis.major_gridlines.format.line.width = Pt(0.5)
    value_axis.tick_labels.font.size = Pt(10)
    value_axis.tick_labels.font.name = SANS
    value_axis.tick_labels.font.color.rgb = DIM
    value_axis.tick_labels.number_format = "0.000"
    value_axis.tick_labels.number_format_is_linked = False
    value_axis.format.line.fill.background()
    chart.category_axis.tick_labels.font.size = Pt(11)
    chart.category_axis.tick_labels.font.name = SANS
    chart.category_axis.tick_labels.font.color.rgb = INK
    chart.category_axis.format.line.color.rgb = HAIR
    txt(s, 5.85, 6.2, 6.6, 0.4,
        "Eight largest entries of seventeen; mean change in the probability of switching",
        size=10.5, color=DIM)
    footer(s, 12)

    # 12 --------------------------------------------------------------- the page
    s = blank(prs)
    eyebrow(s, "The artefact")
    title(s, "One recorded episode you can drive")
    s.shapes.add_picture(str(ASSETS / "page-crop.png"), Inches(M), Inches(2.2), width=Inches(7.7))
    frame_line = s.shapes.add_shape(1, Inches(M), Inches(2.2), Inches(7.7), Inches(4.57))
    frame_line.fill.background()
    frame_line.line.color.rgb = HAIR
    frame_line.line.width = Pt(0.75)
    flat(frame_line)
    txt(s, 9.35, 2.25, 3.1, 3.4,
        "Three plates run the same recorded vehicles: the fixed plan, PPO and DQN. Play, pause and "
        "scrub; waiting time and queue per junction update live.", size=13.5, spacing=1.25)
    txt(s, 9.35, 4.55, 3.1, 2.0,
        "Below the plates, four decisions the PPO policy took, with the integrated-gradients "
        "attribution behind each one.", size=12, color=DIM, spacing=1.2)
    txt(s, 9.35, 6.15, 3.1, 0.6, "One self-contained HTML file, no libraries.",
        size=11, color=DIM, italic=True)
    footer(s, 13)

    # 13 ----------------------------------------------------------------- limits
    s = blank(prs)
    eyebrow(s, "Limits")
    title(s, "What this does not show")
    limits = [
        ("Three seeds, then five", "the per-seed pages use seeds 42, 43 and 44; the paired comparison "
                                   "uses five seeds, 1 to 5. The heavy-demand ranking between PPO and DQN "
                                   "is inside the seed noise."),
        ("One coupling strength", "the coupled study uses three seeds and a single spacing of 150 m. "
                                  "It shows interaction matters, not how it scales."),
        ("Saturated policies", "the learned policies ask to switch every time, so the explanation "
                               "pages describe a policy that is not reading its observations."),
        ("Simulation only", "no field data and no calibration against a real junction."),
    ]
    y = 2.35
    for head, body in limits:
        rule(s, y - 0.18, color=HAIR)
        txt(s, M, y, 3.5, 0.4, head, size=16, font=SERIF)
        txt(s, M + 3.7, y, 7.9, 0.8, body, size=13.5, color=DIM, spacing=1.2)
        y += 1.15
    footer(s, 14)

    # 14 ------------------------------------------------------------------ close
    s = blank(prs)
    eyebrow(s, "Take away")
    title(s, "What the measurements say", size=34)
    pts = [
        ("The pipeline works and reproduces", "two learning methods, six controllers, five seeds, "
                                               "every number regenerable from the repository."),
        ("The gain is the cycle, not adaptation", "the learned policies match a three-line "
                                                  "minimum-cycle controller to the last decimal."),
        ("Interaction matters when queues reach", "a myopic rule is 2.6 times worse at 150 m; four "
                                                  "different policies still agree."),
    ]
    y = 2.5
    for head, body in pts:
        rule(s, y - 0.12, color=HAIR)
        txt(s, M, y + 0.05, 4.6, 0.9, head, size=17, font=SERIF)
        txt(s, 5.6, y + 0.08, 6.9, 1.0, body, size=13.5, color=DIM, spacing=1.25)
        y += 1.45
    txt(s, M, 6.55, 6.0, 0.4, "Thank you  ·  questions", size=14, color=TERRA, bold=True)
    footer(s, 15)

    # INSERT-SLIDES
    for slide, note_text in zip(prs.slides, NOTES):
        slide.notes_slide.notes_text_frame.text = note_text
    return prs


if __name__ == "__main__":
    prs = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    print(f"wrote {OUT.relative_to(ROOT)} ({len(prs.slides)} slides)")
