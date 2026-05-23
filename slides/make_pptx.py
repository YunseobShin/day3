from __future__ import annotations

from pathlib import Path
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter
from pptx import Presentation
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE, MSO_CONNECTOR
from pptx.enum.text import MSO_ANCHOR, MSO_VERTICAL_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor


BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
ASSETS = BASE / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

CSV_PATH = ROOT / "data" / "raw" / "healthcare-dataset-stroke-data.csv"
METRICS_PATH = ROOT / "outputs" / "stroke_model_compare" / "model_metrics.csv"
SPLIT_PATH = ROOT / "outputs" / "stroke_model_compare" / "split_summary.csv"
PPTX_PATH = BASE / "stroke_prediction_aot_report.pptx"

W, H = 13.333, 7.5

BG = {
    "base": "0B0C10",
    "panel": "151820",
    "panel2": "1B1F27",
    "text": "F3EFE7",
    "muted": "B8B0A2",
    "accent": "C72F39",
    "gold": "D8B86B",
    "teal": "3FB4A2",
    "line": "353A44",
    "soft": "272B33",
}


def rgb(hex_color: str) -> RGBColor:
    return RGBColor.from_string(hex_color)


def set_font(run, name="Malgun Gothic", size=18, bold=False, color=BG["text"], italic=False):
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = rgb(color)


def add_textbox(slide, x, y, w, h, text=None, font_name="Malgun Gothic", font_size=18, color=BG["text"],
                bold=False, align=PP_ALIGN.LEFT, valign=MSO_VERTICAL_ANCHOR.TOP, margin=0.06, fill=None,
                line=None, rounded=False):
    shape_type = MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE if rounded else MSO_AUTO_SHAPE_TYPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill:
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb(fill)
    else:
        shp.fill.background()
    if line:
        shp.line.color.rgb = rgb(line)
        shp.line.width = Pt(1)
    else:
        shp.line.fill.background()
    tf = shp.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(margin)
    tf.margin_right = Inches(margin)
    tf.margin_top = Inches(margin)
    tf.margin_bottom = Inches(margin)
    tf.vertical_anchor = valign
    if text is not None:
        p = tf.paragraphs[0]
        p.alignment = align
        r = p.add_run()
        r.text = text
        set_font(r, font_name, font_size, bold, color)
    return shp


def add_rich_text(slide, x, y, w, h, runs, font_name="Malgun Gothic", font_size=18, color=BG["text"],
                  align=PP_ALIGN.LEFT, valign=MSO_VERTICAL_ANCHOR.TOP, margin=0.06, fill=None, line=None,
                  rounded=False):
    shape_type = MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE if rounded else MSO_AUTO_SHAPE_TYPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill:
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb(fill)
    else:
        shp.fill.background()
    if line:
        shp.line.color.rgb = rgb(line)
        shp.line.width = Pt(1)
    else:
        shp.line.fill.background()
    tf = shp.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(margin)
    tf.margin_right = Inches(margin)
    tf.margin_top = Inches(margin)
    tf.margin_bottom = Inches(margin)
    tf.vertical_anchor = valign
    p = tf.paragraphs[0]
    p.alignment = align
    for item in runs:
        r = p.add_run()
        r.text = item["text"]
        set_font(
            r,
            item.get("font_name", font_name),
            item.get("font_size", font_size),
            item.get("bold", False),
            item.get("color", color),
            item.get("italic", False),
        )
        if item.get("break"):
            r.add_break()
    return shp


def add_panel(slide, x, y, w, h, fill=BG["panel"], line=BG["line"], rounded=True):
    return add_textbox(slide, x, y, w, h, "", fill=fill, line=line, rounded=rounded)


def add_tag(slide, x, y, text):
    shp = add_textbox(
        slide, x, y, 2.2, 0.28, text=text, font_size=11, color=BG["gold"], bold=True,
        fill=BG["panel2"], line=BG["line"], rounded=True, margin=0.04
    )
    return shp


def add_header(slide, slide_no, tag, title, subtitle):
    add_tag(slide, 0.55, 0.35, tag)
    add_textbox(slide, 0.55, 0.72, 7.4, 0.65, text=title, font_name="Arial Black", font_size=29,
                color=BG["text"], bold=True)
    add_textbox(slide, 0.55, 1.35, 7.6, 0.48, text=subtitle, font_size=13.5, color=BG["muted"])
    add_textbox(slide, 11.8, 0.35, 0.95, 0.28, text=f"{slide_no:02d}/10", font_size=11, color=BG["gold"],
                bold=True, align=PP_ALIGN.RIGHT)


def add_bg(slide, path):
    slide.shapes.add_picture(str(path), 0, 0, width=Inches(W), height=Inches(H))


def lightened(hex_color: str, amount: float) -> str:
    rgb_vals = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
    out = []
    for c in rgb_vals:
        out.append(int(c + (255 - c) * amount))
    return "%02X%02X%02X" % tuple(out)


def make_background(path: Path, variant: str):
    width, height = 2400, 1350
    img = Image.new("RGBA", (width, height), tuple(int(BG["base"][i:i+2], 16) for i in (0, 2, 4)) + (255,))
    draw = ImageDraw.Draw(img, "RGBA")

    # Vertical gradient
    base_top = np.array([18, 17, 22], dtype=np.float32)
    base_bottom = np.array([6, 7, 9], dtype=np.float32)
    arr = np.zeros((height, width, 4), dtype=np.uint8)
    for y in range(height):
        t = y / (height - 1)
        c = (base_top * (1 - t) + base_bottom * t).astype(np.uint8)
        arr[y, :, :3] = c
        arr[y, :, 3] = 255
    img = Image.fromarray(arr, "RGBA")
    draw = ImageDraw.Draw(img, "RGBA")

    # Glow layers
    glow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow, "RGBA")
    gdraw.ellipse((1120, 60, 2020, 920), fill=(199, 47, 57, 90 if variant == "intro" else 60))
    gdraw.ellipse((120, 120, 760, 760), fill=(216, 184, 107, 60 if variant != "close" else 84))
    gdraw.ellipse((1680, 120, 2280, 760), fill=(63, 180, 162, 36))
    glow = glow.filter(ImageFilter.GaussianBlur(100))
    img = Image.alpha_composite(img, glow)
    draw = ImageDraw.Draw(img, "RGBA")

    # Concentric wall rings
    ring_alpha = 42 if variant == "intro" else 28
    ring_specs = [
        (-530, 80, 1740, 1740, 22),
        (-350, 260, 1400, 1400, 18),
        (-180, 430, 1060, 1060, 14),
    ]
    for left, top, size, _, width_px in ring_specs:
        draw.ellipse((left, top, left + size, top + size), outline=(255, 255, 255, ring_alpha), width=width_px)
        draw.ellipse((left + 20, top + 20, left + size - 20, top + size - 20), outline=(199, 47, 57, ring_alpha // 2), width=2)

    # Wall towers / outer fortifications
    def tower(x, y, w, h):
        draw.rounded_rectangle((x, y, x + w, y + h), radius=8, fill=(34, 35, 42, 190))
        for yy in range(y + 18, y + h - 18, 46):
            draw.line((x + 7, yy, x + w - 7, yy), fill=(255, 255, 255, 16), width=1)
        draw.polygon([(x - 10, y), (x + w + 10, y), (x + w - 4, y + 18), (x + 4, y + 18)], fill=(32, 33, 39, 220))

    tower(170, 90, 128, 500)
    tower(2100, 90, 128, 500)

    # Red moon / alarm
    moon = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    md = ImageDraw.Draw(moon, "RGBA")
    md.ellipse((1820, 70, 2190, 440), fill=(208, 62, 74, 255))
    md.ellipse((1890, 120, 2150, 380), fill=(255, 255, 255, 35))
    md.ellipse((1860, 100, 2170, 410), outline=(255, 255, 255, 42), width=2)
    moon = moon.filter(ImageFilter.GaussianBlur(0.5))
    glow2 = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    gd2 = ImageDraw.Draw(glow2, "RGBA")
    gd2.ellipse((1760, 10, 2240, 490), fill=(199, 47, 57, 72))
    glow2 = glow2.filter(ImageFilter.GaussianBlur(42))
    img = Image.alpha_composite(img, glow2)
    img = Image.alpha_composite(img, moon)
    draw = ImageDraw.Draw(img, "RGBA")

    # Survey Corps-like emblem
    ex, ey = 120, 980
    # shield
    draw.ellipse((ex, ey, ex + 220, ey + 180), outline=(216, 184, 107, 195), width=3)
    draw.ellipse((ex + 20, ey + 20, ex + 200, ey + 160), outline=(255, 255, 255, 35), width=2)
    # wings
    wing_color = (216, 184, 107, 170)
    for dx in [0, 1]:
        ox = ex + 95
        oy = ey + 35
        pts = [(ox, oy), (ox - 40 - dx * 6, oy + 10), (ox - 80 - dx * 10, oy + 35), (ox - 125, oy + 70), (ox - 70, oy + 60), (ox - 38, oy + 40)]
        draw.polygon(pts, fill=wing_color)
        pts2 = [(ox, oy + 10), (ox + 38 + dx * 6, oy + 20), (ox + 82 + dx * 10, oy + 44), (ox + 126, oy + 78), (ox + 70, oy + 70), (ox + 42, oy + 48)]
        draw.polygon(pts2, fill=wing_color)
    draw.ellipse((ex + 68, ey + 25, ex + 152, ey + 100), fill=(199, 47, 57, 175), outline=(255, 255, 255, 40), width=2)
    draw.text((ex + 28, ey + 148), "Survey Corps", fill=(216, 184, 107, 210))

    # Fine scanlines / noise / slashes
    for yy in range(0, height, 18):
        draw.line((0, yy, width, yy), fill=(255, 255, 255, 6), width=1)
    for _ in range(58):
        x1 = np.random.randint(0, width - 120)
        y1 = np.random.randint(0, height)
        x2 = x1 + np.random.randint(30, 140)
        y2 = y1 + np.random.randint(-14, 14)
        col = (255, 255, 255, np.random.randint(12, 36))
        if np.random.rand() > 0.68:
            col = (199, 47, 57, np.random.randint(30, 80))
        draw.line((x1, y1, x2, y2), fill=col, width=np.random.randint(1, 4))

    # vignette
    vignette = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    vd = ImageDraw.Draw(vignette, "RGBA")
    vd.ellipse((-120, -100, width + 120, height + 100), outline=(0, 0, 0, 0), width=1)
    for i in range(0, 40):
        alpha = int(255 * (i / 40) ** 2 * 0.18)
        vd.ellipse((i * 8, i * 8, width - i * 8, height - i * 8), outline=(0, 0, 0, alpha), width=16)
    img = Image.alpha_composite(img, vignette)

    img.save(path)


def make_donut(path: Path, positive: int, negative: int):
    fig, ax = plt.subplots(figsize=(5.2, 4.2), dpi=200)
    fig.patch.set_facecolor("#141820")
    ax.set_facecolor("#141820")
    colors = ["#C72F39", "#D8B86B"]
    ax.pie([positive, negative], startangle=90, counterclock=False, colors=colors,
           wedgeprops=dict(width=0.34, edgecolor="#141820", linewidth=2))
    ax.text(0, 0.08, f"{positive/(positive+negative):.2%}", ha="center", va="center",
            fontsize=24, color="#F3EFE7", fontweight="bold")
    ax.text(0, -0.18, "stroke positive", ha="center", va="center", fontsize=11, color="#B8B0A2")
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.12, facecolor=fig.get_facecolor())
    plt.close(fig)


def make_metrics_chart(path: Path, metrics: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200)
    fig.patch.set_facecolor("#141820")
    ax.set_facecolor("#141820")
    models = metrics["model"].tolist()
    x = np.arange(len(models))
    width = 0.28
    auc = metrics["auroc"].values
    auprc = metrics["auprc"].values
    colors_auc = ["#A6C7C4" if m != "LightGBM" else "#D8B86B" for m in models]
    colors_pr = ["#7A97C8" if m != "LightGBM" else "#C72F39" for m in models]
    ax.bar(x - width / 2, auc, width, color=colors_auc, label="AUROC", edgecolor="#EDE6D9", linewidth=0.5)
    ax.bar(x + width / 2, auprc, width, color=colors_pr, label="AUPRC", edgecolor="#EDE6D9", linewidth=0.5)
    ax.set_ylim(0, 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(models, color="#F3EFE7", fontsize=10)
    ax.set_yticks([0, .2, .4, .6, .8, 1.0])
    ax.set_yticklabels([f"{t:.1f}" for t in [0, .2, .4, .6, .8, 1.0]], color="#B8B0A2", fontsize=9)
    ax.grid(axis="y", color="#303542", alpha=0.9, linewidth=0.8)
    for spine in ax.spines.values():
        spine.set_color("#303542")
    ax.legend(facecolor="#141820", edgecolor="#303542", labelcolor="#F3EFE7", framealpha=1, loc="upper left")
    ax.set_title("Model comparison (higher is better)", color="#F3EFE7", fontsize=14, fontweight="bold", pad=12)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.15, facecolor=fig.get_facecolor())
    plt.close(fig)


def make_split_chart(path: Path, split: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=200)
    fig.patch.set_facecolor("#141820")
    ax.set_facecolor("#141820")
    labels = split["split"].tolist()
    vals = split["positive_rate"].values
    colors = ["#C72F39", "#D8B86B"]
    bars = ax.bar(labels, vals, color=colors, edgecolor="#EDE6D9", linewidth=0.6)
    ax.set_ylim(0, max(vals) * 1.6)
    ax.set_ylabel("positive rate", color="#B8B0A2")
    ax.grid(axis="y", color="#303542", alpha=0.9, linewidth=0.8)
    for spine in ax.spines.values():
        spine.set_color("#303542")
    ax.tick_params(colors="#F3EFE7")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + max(vals) * 0.05, f"{v:.2%}", ha="center", va="bottom",
                color="#F3EFE7", fontsize=10, fontweight="bold")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.15, facecolor=fig.get_facecolor())
    plt.close(fig)


def add_stat_card(slide, x, y, w, h, label, value, sub=None, accent=BG["gold"]):
    add_panel(slide, x, y, w, h, fill=BG["panel2"])
    slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, Inches(x), Inches(y), Inches(0.08), Inches(h)).fill.solid()
    slide.shapes[-1].fill.fore_color.rgb = rgb(accent)
    slide.shapes[-1].line.fill.background()
    add_textbox(slide, x + 0.18, y + 0.14, w - 0.28, 0.24, label, font_size=10, color=BG["muted"], bold=True)
    add_textbox(slide, x + 0.18, y + 0.38, w - 0.28, 0.45, value, font_name="Arial Black", font_size=24, bold=True)
    if sub:
        add_textbox(slide, x + 0.18, y + 0.82, w - 0.28, h - 0.9, sub, font_size=10.5, color=BG["muted"])


def add_chip_row(slide, x, y, items, width=None):
    cur_x = x
    for text, accent in items:
        w = width if width else max(1.0, len(text) * 0.075 + 0.45)
        add_textbox(slide, cur_x, y, w, 0.28, text, font_size=10.5, color=BG["text"], bold=True,
                    fill=BG["soft"], line=accent, rounded=True, margin=0.04)
        cur_x += w + 0.09


def build_deck():
    df = pd.read_csv(CSV_PATH)
    metrics = pd.read_csv(METRICS_PATH)
    split = pd.read_csv(SPLIT_PATH)

    pos = int(df["stroke"].sum())
    neg = int((df["stroke"] == 0).sum())
    missing_bmi = int(df["bmi"].isna().sum())

    donut_path = ASSETS / "donut.png"
    metrics_chart_path = ASSETS / "metrics_chart.png"
    split_chart_path = ASSETS / "split_chart.png"
    make_donut(donut_path, pos, neg)
    make_metrics_chart(metrics_chart_path, metrics)
    make_split_chart(split_chart_path, split)

    bg_intro = ASSETS / "bg_intro.png"
    bg_content = ASSETS / "bg_content.png"
    bg_close = ASSETS / "bg_close.png"
    make_background(bg_intro, "intro")
    make_background(bg_content, "content")
    make_background(bg_close, "close")

    prs = Presentation()
    prs.slide_width = Inches(W)
    prs.slide_height = Inches(H)
    prs.core_properties.title = "Stroke Prediction Battle Report"
    prs.core_properties.author = "Codex"

    def new_slide(bg=bg_content):
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        add_bg(slide, bg)
        return slide

    # 1 Cover
    slide = new_slide(bg_intro)
    add_header(slide, 1, "Survey Corps / Data briefing", "STROKE PREDICTION", "Attack-on-Titan-inspired medical classification deck")
    add_textbox(slide, 0.55, 1.95, 5.95, 0.72,
                "데이터 누수 없이 첫 모델 비교까지 마친 의료 분류 실험입니다.\n양성 클래스가 희귀한 만큼, accuracy보다 분리력을 먼저 봐야 했습니다.",
                font_size=16, color=BG["text"])
    add_chip_row(slide, 0.55, 2.9, [("5,110 records", BG["accent"]), ("12 columns", BG["gold"]), ("4.87% positive", BG["teal"]), ("3 models", BG["accent"])])
    add_stat_card(slide, 0.55, 3.55, 1.7, 1.2, "Positive", "249", "stroke = 1 samples", accent=BG["accent"])
    add_stat_card(slide, 2.38, 3.55, 1.7, 1.2, "Missing", "201", "only bmi", accent=BG["gold"])
    add_stat_card(slide, 4.21, 3.55, 1.7, 1.2, "Best model", "LightGBM", "AUROC/AUPRC top", accent=BG["teal"])
    add_panel(slide, 8.1, 1.2, 4.55, 5.3, fill=BG["panel"])
    slide.shapes.add_picture(str(donut_path), Inches(8.46), Inches(1.7), width=Inches(3.8), height=Inches(3.8))
    add_textbox(slide, 8.45, 5.55, 3.85, 0.28, "rare positive class", font_size=12, color=BG["muted"], align=PP_ALIGN.CENTER)
    add_textbox(slide, 8.45, 5.85, 3.85, 0.68, "정찰병이 성벽 밖을 보는 것처럼, 우리는 희귀 양성을 조심스럽게 추적합니다.",
                font_size=13, color=BG["text"], align=PP_ALIGN.CENTER)

    # 2 Dataset overview
    slide = new_slide()
    add_header(slide, 2, "Inside the walls / dataset scan", "데이터 개요", "행·열 구조와 컬럼 성격을 먼저 정리해 전체 전장을 파악합니다.")
    add_panel(slide, 0.55, 1.9, 6.0, 4.9)
    add_textbox(slide, 0.78, 2.15, 5.2, 0.35, "core facts", font_size=11, color=BG["gold"], bold=True)
    add_textbox(slide, 0.78, 2.48, 5.3, 1.0,
                "파일은 5,110행 12열이며, 타깃은 stroke입니다.\n숫자형과 범주형이 섞여 있어, 열을 종류별로 나누어 다루는 것이 중요합니다.",
                font_size=15, color=BG["text"])
    add_chip_row(slide, 0.78, 3.68, [("numeric: 7", BG["accent"]), ("categorical: 5", BG["gold"]), ("target: stroke", BG["teal"])], width=1.3)
    add_textbox(slide, 0.78, 4.25, 5.1, 0.25, "features", font_size=11, color=BG["muted"], bold=True)
    add_chip_row(slide, 0.78, 4.54, [
        ("age", BG["accent"]), ("hypertension", BG["gold"]), ("heart_disease", BG["gold"]),
        ("avg_glucose_level", BG["teal"]), ("bmi", BG["accent"]), ("gender", BG["gold"]),
        ("smoking_status", BG["gold"])
    ], width=1.2)
    add_panel(slide, 6.85, 1.9, 5.9, 4.9, fill=BG["panel2"])
    add_stat_card(slide, 7.1, 2.2, 2.5, 1.0, "Rows", "5,110", "samples", accent=BG["accent"])
    add_stat_card(slide, 9.75, 2.2, 2.6, 1.0, "Columns", "12", "features", accent=BG["gold"])
    add_stat_card(slide, 7.1, 3.42, 2.5, 1.0, "Missing bmi", "201", "null values", accent=BG["teal"])
    add_stat_card(slide, 9.75, 3.42, 2.6, 1.0, "Positives", "249", "stroke = 1", accent=BG["accent"])
    add_textbox(slide, 7.1, 4.7, 5.0, 0.22, "column map", font_size=11, color=BG["muted"], bold=True)
    add_textbox(slide, 7.1, 4.98, 5.0, 0.42, "Numeric: id, age, hypertension, heart_disease, avg_glucose_level, bmi, stroke", font_size=11.3, color=BG["text"])
    add_textbox(slide, 7.1, 5.38, 5.0, 0.42, "Categorical: gender, ever_married, work_type, Residence_type, smoking_status", font_size=11.3, color=BG["text"])

    # 3 Target distribution and split
    slide = new_slide()
    add_header(slide, 3, "Formation line / stratified split", "타깃 분포와 분리", "train:test = 8:2를 유지하고 stratify로 양성 비율을 맞췄습니다.")
    add_panel(slide, 0.55, 1.9, 4.7, 4.95)
    slide.shapes.add_picture(str(donut_path), Inches(0.92), Inches(2.1), width=Inches(3.85), height=Inches(3.85))
    add_textbox(slide, 0.78, 6.0, 4.1, 0.3, "target distribution", font_size=11, color=BG["muted"], align=PP_ALIGN.CENTER)
    add_panel(slide, 5.5, 1.9, 7.25, 4.95)
    add_textbox(slide, 5.8, 2.16, 6.4, 0.32, "split summary", font_size=12, color=BG["gold"], bold=True)
    slide.shapes.add_picture(str(split_chart_path), Inches(5.8), Inches(2.48), width=Inches(3.7), height=Inches(2.5))
    add_textbox(slide, 9.8, 2.52, 2.45, 0.22, "train", font_size=12, color=BG["muted"], bold=True)
    add_textbox(slide, 9.8, 2.78, 2.45, 0.4, "4,088 rows\n199 positive", font_name="Arial Black", font_size=22, color=BG["text"])
    add_textbox(slide, 9.8, 3.48, 2.45, 0.22, "test", font_size=12, color=BG["muted"], bold=True)
    add_textbox(slide, 9.8, 3.74, 2.45, 0.4, "1,022 rows\n50 positive", font_name="Arial Black", font_size=22, color=BG["text"])
    add_chip_row(slide, 5.78, 5.18, [("train positive: 4.87%", BG["accent"]), ("test positive: 4.89%", BG["teal"])], width=2.0)
    add_textbox(slide, 5.8, 5.72, 6.3, 0.35, "stratify가 제대로 작동해 train/test 모두 원본과 거의 같은 희귀 비율을 유지했습니다.",
                font_size=13.2, color=BG["text"])

    # 4 Leakage
    slide = new_slide()
    add_header(slide, 4, "Titan breach / leakage control", "누수 점검", "타깃 직접 누수와 train/test 전에 전체 데이터를 보는 실수를 막아야 합니다.")
    add_panel(slide, 0.55, 1.9, 6.25, 4.95)
    risk_rows = [
        ("HIGH", "stroke를 입력에 넣는 경우", "타깃 자체라서 입력에 있으면 안 됩니다.", BG["accent"]),
        ("HIGH", "id를 입력으로 쓰는 경우", "식별자 성격이라 일반화 신호가 아닙니다.", BG["accent"]),
        ("MID", "전체 데이터로 결측치 대체", "test 분포가 train에 섞입니다.", BG["gold"]),
    ]
    y = 2.18
    for lvl, title, desc, acc in risk_rows:
        add_panel(slide, 0.8, y, 5.7, 1.15, fill=BG["panel2"])
        add_textbox(slide, 0.98, y + 0.18, 0.8, 0.24, lvl, font_size=11, color=acc, bold=True)
        add_textbox(slide, 1.7, y + 0.15, 4.55, 0.24, title, font_size=14, color=BG["text"], bold=True)
        add_textbox(slide, 1.7, y + 0.48, 4.65, 0.34, desc, font_size=11.4, color=BG["muted"])
        y += 1.36
    add_panel(slide, 7.05, 1.9, 5.7, 4.95)
    add_textbox(slide, 7.32, 2.15, 4.8, 0.24, "safe flow", font_size=11, color=BG["gold"], bold=True)
    safe_steps = [
        ("1", "split first"),
        ("2", "fit on train"),
        ("3", "transform test"),
        ("4", "score only once"),
    ]
    sx = 7.35
    for i, (n, label) in enumerate(safe_steps):
        add_panel(slide, sx + i * 1.2, 2.55, 0.95, 1.0, fill=BG["soft"])
        add_textbox(slide, sx + i * 1.2, 2.66, 0.95, 0.24, n, font_name="Arial Black", font_size=18,
                    color=BG["gold"], align=PP_ALIGN.CENTER)
        add_textbox(slide, sx + i * 1.2, 2.96, 0.95, 0.28, label, font_size=9.4, color=BG["text"],
                    align=PP_ALIGN.CENTER)
        if i < len(safe_steps) - 1:
            slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(sx + i * 1.2 + 0.95), Inches(3.05),
                                       Inches(sx + (i + 1) * 1.2), Inches(3.05)).line.color.rgb = rgb(BG["gold"])
            slide.shapes[-1].line.width = Pt(1.3)
    add_textbox(slide, 7.32, 4.18, 4.85, 0.2, "why this matters", font_size=11, color=BG["muted"], bold=True)
    add_textbox(slide, 7.32, 4.5, 4.85, 0.82,
                "결측 대체, 인코딩, 스케일링은 test를 포함해 계산하면 성능이 부풀려집니다.\ntrain에서만 기준을 배우고, test는 그 기준을 그대로 적용해야 합니다.",
                font_size=12.8, color=BG["text"])

    # 5 Preprocess
    slide = new_slide()
    add_header(slide, 5, "Training camp / preprocessing", "전처리 설계", "binary는 그대로, continuous는 표준화, categorical은 one-hot 인코딩을 사용했습니다.")
    cols = [
        (0.55, "binary lane", "hypertension / heart_disease", ["0/1 retained", "most frequent impute", "already binary"], BG["accent"]),
        (4.35, "continuous lane", "age / avg_glucose_level / bmi", ["median impute", "standardize", "scale by train only"], BG["gold"]),
        (8.15, "categorical lane", "gender / ever_married / work_type / Residence_type / smoking_status", ["one-hot encoding", "unknown ignored", "train categories only"], BG["teal"]),
    ]
    for x, tag, title, items, acc in cols:
        add_panel(slide, x, 2.0, 3.55, 4.6)
        add_tag(slide, x + 0.18, 2.22, tag)
        add_textbox(slide, x + 0.18, 2.6, 3.1, 0.54, title, font_size=15, color=BG["text"], bold=True)
        yy = 3.2
        for item in items:
            add_textbox(slide, x + 0.18, yy, 3.08, 0.34, f"• {item}", font_size=11.5, color=BG["text"])
            yy += 0.52
        # accent strip
        slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, Inches(x), Inches(2.0), Inches(0.08), Inches(4.6)).fill.solid()
        slide.shapes[-1].fill.fore_color.rgb = rgb(acc)
        slide.shapes[-1].line.fill.background()
    # arrows between cards
    for x in [4.12, 7.92]:
        arr = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.CHEVRON, Inches(x), Inches(3.73), Inches(0.3), Inches(0.3))
        arr.fill.solid()
        arr.fill.fore_color.rgb = rgb(BG["gold"])
        arr.line.fill.background()
    add_textbox(slide, 0.55, 6.74, 12.1, 0.28, "전처리 파이프라인은 train에서 fit하고 test는 transform만 하도록 분리했습니다.",
                font_size=12.8, color=BG["muted"], align=PP_ALIGN.CENTER)

    # 6 Model comparison
    slide = new_slide()
    add_header(slide, 6, "Titans encountered / model trial", "첫 모델 비교", "같은 전처리 조건에서 Decision Tree, Random Forest, LightGBM을 비교했습니다.")
    add_panel(slide, 0.55, 1.9, 6.15, 5.0)
    add_textbox(slide, 0.8, 2.18, 5.6, 0.24, "metrics table", font_size=11, color=BG["gold"], bold=True)
    # table headers
    headers = ["Model", "Time", "Acc", "Sens", "Spec", "Prec", "F1", "AUROC", "AUPRC"]
    xs = [0.82, 2.0, 2.77, 3.52, 4.28, 5.0, 5.67, 6.23, 6.96]
    for i, h in enumerate(headers):
        add_textbox(slide, xs[i], 2.5, 0.75 if i > 0 else 1.1, 0.22, h, font_size=9.5, color=BG["muted"], bold=True,
                    align=PP_ALIGN.RIGHT if i > 0 else PP_ALIGN.LEFT)
    # rows
    row_y = [2.82, 3.42, 4.02]
    for idx, row in metrics.iterrows():
        fill = BG["panel2"] if row["model"] != "LightGBM" else "24262E"
        add_panel(slide, 0.78, row_y[idx], 5.55, 0.5, fill=fill)
        vals = [
            row["model"],
            f'{row["train_time_sec"]:.3f}s',
            f'{row["accuracy"]:.3f}',
            f'{row["sensitivity"]:.3f}',
            f'{row["specificity"]:.3f}',
            f'{row["precision"]:.3f}',
            f'{row["f1"]:.3f}',
            f'{row["auroc"]:.3f}',
            f'{row["auprc"]:.3f}',
        ]
        aligns = [PP_ALIGN.LEFT] + [PP_ALIGN.RIGHT] * 8
        widths = [1.08, 0.72, 0.6, 0.6, 0.6, 0.58, 0.58, 0.7, 0.7]
        cx = 0.88
        for i, val in enumerate(vals):
            color = BG["text"] if i == 0 else (BG["gold"] if row["model"] == "LightGBM" and i in [7, 8] else BG["text"])
            add_textbox(slide, cx, row_y[idx] + 0.07, widths[i], 0.2, val,
                        font_size=11 if i == 0 else 10.8, color=color, bold=i in [0, 7, 8], align=aligns[i])
            cx += widths[i] + 0.03
    add_textbox(slide, 0.8, 4.82, 5.6, 0.24, "lightweight reading", font_size=11, color=BG["muted"], bold=True)
    add_textbox(slide, 0.8, 5.08, 5.65, 0.56, "Accuracy는 비슷해 보여도 AUROC와 AUPRC는 LightGBM이 더 선명합니다.\n희귀 양성에서는 이 두 지표가 훨씬 더 믿을 만합니다.",
                font_size=12, color=BG["text"])
    add_panel(slide, 6.95, 1.9, 5.8, 5.0, fill=BG["panel2"])
    slide.shapes.add_picture(str(metrics_chart_path), Inches(7.2), Inches(2.05), width=Inches(5.3), height=Inches(3.65))
    add_textbox(slide, 7.2, 5.82, 5.1, 0.28, "AUROC/AUPRC comparison", font_size=11, color=BG["muted"], align=PP_ALIGN.CENTER)

    # 7 Interpretation
    slide = new_slide()
    add_header(slide, 7, "Regiment review / trade-offs", "성능 해석", "불균형 데이터에서는 accuracy보다 민감도와 분리력이 더 중요합니다.")
    add_panel(slide, 0.55, 1.9, 4.1, 4.95)
    add_textbox(slide, 0.8, 2.14, 3.5, 0.24, "leaderboard", font_size=11, color=BG["gold"], bold=True)
    ranks = [("1", "LightGBM", "AUROC 0.823 / AUPRC 0.192", BG["teal"]),
             ("2", "Random Forest", "AUROC 0.786 / AUPRC 0.144", BG["gold"]),
             ("3", "Decision Tree", "AUROC 0.587 / AUPRC 0.081", BG["accent"])]
    ry = 2.48
    for n, name, desc, acc in ranks:
        add_panel(slide, 0.8, ry, 3.55, 0.98, fill=BG["panel2"])
        add_textbox(slide, 0.98, ry + 0.14, 0.36, 0.28, n, font_name="Arial Black", font_size=20, color=acc, bold=True)
        add_textbox(slide, 1.45, ry + 0.12, 2.7, 0.24, name, font_size=13.6, bold=True)
        add_textbox(slide, 1.45, ry + 0.43, 2.7, 0.26, desc, font_size=10.5, color=BG["muted"])
        ry += 1.18
    add_panel(slide, 4.95, 1.9, 7.3, 4.95)
    add_textbox(slide, 5.2, 2.15, 6.1, 0.24, "performance reading", font_size=11, color=BG["gold"], bold=True)
    add_textbox(slide, 5.2, 2.46, 6.1, 0.7, "LightGBM이 가장 균형이 좋았습니다.", font_name="Arial Black", font_size=25, color=BG["text"], bold=True)
    add_textbox(slide, 5.2, 3.25, 6.1, 0.8,
                "• Decision Tree는 양성 탐지 감각이 조금 더 있지만 전체 분리력이 낮습니다.\n• Random Forest는 매우 보수적이라 양성을 거의 잡지 못합니다.\n• LightGBM은 양성과 음성을 가장 잘 가릅니다.",
                font_size=12.5, color=BG["text"])
    add_chip_row(slide, 5.2, 4.45, [("best AUROC", BG["teal"]), ("best AUPRC", BG["gold"]), ("best precision", BG["accent"])], width=1.25)
    add_textbox(slide, 5.2, 5.05, 6.1, 0.55,
                "accuracy가 아니라 AUROC/AUPRC로 봐야 이번 실험의 진짜 차이가 보입니다.",
                font_size=13.4, color=BG["muted"])

    # 8 Artifacts
    slide = new_slide()
    add_header(slide, 8, "Archive vault / saved files", "저장된 산출물", "예측 확률까지 파일로 남겨 이후 임계값 조정이나 분석을 이어갈 수 있습니다.")
    add_panel(slide, 0.55, 1.9, 7.5, 4.95)
    files = [
        ("M", "model_metrics.csv", "metrics summary"),
        ("P", "test_y_prob.csv", "combined y_prob for all models"),
        ("D", "decision_tree_y_prob.csv", "Decision Tree probabilities"),
        ("R", "random_forest_y_prob.csv", "Random Forest probabilities"),
        ("L", "lightgbm_y_prob.csv", "LightGBM probabilities"),
    ]
    fy = 2.22
    for letter, name, desc in files:
        add_panel(slide, 0.82, fy, 6.95, 0.72, fill=BG["panel2"])
        add_textbox(slide, 1.0, fy + 0.12, 0.36, 0.28, letter, font_name="Arial Black", font_size=18, color=BG["gold"], bold=True)
        add_textbox(slide, 1.42, fy + 0.08, 4.45, 0.22, name, font_size=13.5, bold=True)
        add_textbox(slide, 1.42, fy + 0.35, 4.9, 0.2, desc, font_size=10.5, color=BG["muted"])
        fy += 0.84
    add_panel(slide, 8.25, 1.9, 4.8, 4.95, fill=BG["panel2"])
    add_textbox(slide, 8.55, 2.2, 3.95, 0.22, "file paths", font_size=11, color=BG["gold"], bold=True)
    add_textbox(slide, 8.55, 2.52, 3.95, 1.0,
                f"{METRICS_PATH.relative_to(ROOT)}\n{SPLIT_PATH.relative_to(ROOT)}\n{(ROOT / 'slides' / 'stroke_prediction_aot_report.pptx').relative_to(ROOT)}",
                font_size=11.2, color=BG["text"])
    add_textbox(slide, 8.55, 4.08, 3.95, 0.22, "artifact note", font_size=11, color=BG["muted"], bold=True)
    add_textbox(slide, 8.55, 4.34, 3.95, 1.0, "확률 예측값을 파일로 저장했기 때문에, 다음 단계에서 임계값과 calibration을 따로 실험하기 쉽습니다.",
                font_size=12.4, color=BG["text"])

    # 9 Takeaways
    slide = new_slide(bg_close)
    add_header(slide, 9, "After the battle / key takeaways", "핵심 정리", "이번 전투에서 읽은 것은 데이터 누수 방지와 불균형 대응의 중요성입니다.")
    add_panel(slide, 0.55, 1.9, 4.0, 4.95)
    add_textbox(slide, 0.82, 2.18, 3.2, 0.24, "top line", font_size=11, color=BG["gold"], bold=True)
    add_textbox(slide, 0.82, 2.5, 3.2, 0.65, "LightGBM", font_name="Arial Black", font_size=31, color=BG["text"], bold=True)
    add_textbox(slide, 0.82, 3.2, 3.2, 0.28, "best balance across ranking metrics", font_size=12, color=BG["muted"])
    add_stat_card(slide, 0.82, 3.68, 1.7, 1.15, "AUROC", "0.823", "best among three", accent=BG["teal"])
    add_stat_card(slide, 2.72, 3.68, 1.55, 1.15, "AUPRC", "0.192", "best among three", accent=BG["gold"])
    add_textbox(slide, 0.82, 5.08, 3.2, 0.95,
                "accuracy는 비슷해 보여도, 희귀 양성에서는 AUROC/AUPRC가 더 많은 이야기를 해줍니다.\n이번 첫 비교에서는 그 신호가 꽤 분명했습니다.",
                font_size=12.3, color=BG["text"])
    add_panel(slide, 4.75, 1.9, 7.8, 4.95)
    takeaway_cards = [
        ("1", "클래스 불균형 때문에 accuracy만 보면 오판하기 쉽습니다.", BG["accent"]),
        ("2", "전처리 기준은 train에서만 배워야 test가 공정해집니다.", BG["gold"]),
        ("3", "첫 비교에서는 LightGBM이 AUROC/AUPRC 모두 가장 좋았습니다.", BG["teal"]),
    ]
    ty = 2.22
    for n, txt, acc in takeaway_cards:
        add_panel(slide, 5.0, ty, 7.2, 1.02, fill=BG["panel2"])
        add_textbox(slide, 5.2, ty + 0.14, 0.4, 0.3, n, font_name="Arial Black", font_size=20, color=acc, bold=True)
        add_textbox(slide, 5.75, ty + 0.1, 6.1, 0.48, txt, font_size=13.5, color=BG["text"], bold=True)
        ty += 1.15

    # 10 Roadmap
    slide = new_slide()
    add_header(slide, 10, "Next sortie / roadmap", "다음 실험", "임계값 조정과 불균형 대응을 통해 더 강한 모델을 만들어갑니다.")
    add_panel(slide, 0.55, 1.9, 12.25, 4.95, fill=BG["panel2"])
    steps = [
        ("01", "Threshold tuning", "양성 탐지에 맞게 분류 기준을 조정"),
        ("02", "Class weights", "희귀 클래스의 영향력을 더 크게 반영"),
        ("03", "Calibration", "예측 확률의 신뢰도 점검"),
        ("04", "Feature importance", "어떤 변수가 판단에 기여했는지 확인"),
        ("05", "Cross-validation", "분할 하나에 의존하지 않는 안정적 비교"),
    ]
    sx = 0.8
    for i, (num, title, desc) in enumerate(steps):
        x = sx + i * 2.36
        add_panel(slide, x, 2.3, 2.1, 3.85, fill=BG["panel"])
        add_textbox(slide, x + 0.16, 2.48, 0.35, 0.24, num, font_name="Arial Black", font_size=19, color=BG["gold"], bold=True)
        add_textbox(slide, x + 0.16, 2.92, 1.75, 0.52, title, font_size=14.5, color=BG["text"], bold=True)
        add_textbox(slide, x + 0.16, 3.6, 1.75, 1.1, desc, font_size=11.2, color=BG["muted"])
        if i < len(steps) - 1:
            slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x + 2.1), Inches(4.0), Inches(x + 2.3), Inches(4.0)).line.color.rgb = rgb(BG["gold"])
            slide.shapes[-1].line.width = Pt(1.6)
    add_textbox(slide, 0.9, 6.28, 11.5, 0.36, "다음에는 LightGBM을 기준으로 threshold와 class weight를 먼저 만지고, 그다음 calibration으로 확률을 다듬으면 됩니다.",
                font_size=13, color=BG["text"], align=PP_ALIGN.CENTER)

    prs.save(PPTX_PATH)
    print(PPTX_PATH)


if __name__ == "__main__":
    build_deck()
