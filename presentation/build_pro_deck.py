"""Build a polished, executive-academic French presentation for Motion X-Ray.

Creates a brand-new deck `presentation/Motion-XRay-Presentation-Pro.pptx`
without modifying the teammate's `Motion-XRay-Beamer-White.pptx`.

Usage
-----
    python presentation/build_pro_deck.py
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.shapes import MSO_SHAPE  # noqa: E402
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN  # noqa: E402
from pptx.oxml import parse_xml  # noqa: E402
from pptx.oxml.ns import nsdecls  # noqa: E402
from pptx.util import Inches, Pt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "report" / "figures"
RESULTS = ROOT / "experiments" / "results"
PRES_DIR = ROOT / "presentation"
PRO_ASSETS = PRES_DIR / "assets" / "pro_deck"
OUT_PPTX = PRES_DIR / "Motion-XRay-Presentation-Pro.pptx"

# ---------------------------------------------------------------------------
# Easy-to-edit metadata (update name/year here if needed)
# ---------------------------------------------------------------------------
AUTHORS_DISPLAY = "Mohamed Ait Abbou & Yahya Berghabi"
SUPERVISOR = "Pr. Laila AMIR"
YEAR_LABEL = "2026–2027"
INSTITUTION = "Université Cadi Ayyad · FST Marrakech"
REPO_URL = "github.com/motion-xray-team/MotionEstimation-project"

# ---------------------------------------------------------------------------
# Color palette (harmonized with report.tex)
# ---------------------------------------------------------------------------
NAVY = RGBColor(0x0B, 0x25, 0x45)      # Deep academic navy
BLUE_MID = RGBColor(0x1D, 0x4E, 0x89)  # Secondary blue (LK)
TEAL = RGBColor(0x1B, 0x7F, 0x5A)      # Accent teal (best / LK+pyr)
TEAL_BG = RGBColor(0xEC, 0xF7, 0xF2)   # Soft teal tint
CORAL = RGBColor(0xB8, 0x3A, 0x3A)     # Accent coral (HS / trade-off)
CORAL_BG = RGBColor(0xFC, 0xF0, 0xF0)  # Soft coral tint
BG_SLIDE = RGBColor(0xF6, 0xF8, 0xFB)  # Subtle off-white canvas
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xD8, 0xE1, 0xEC)
INK = RGBColor(0x1B, 0x24, 0x30)
MUTED = RGBColor(0x5B, 0x68, 0x7A)
LIGHT_NAVY = RGBColor(0xE8, 0xEE, 0xF5)
GOLD = RGBColor(0xC6, 0x8B, 0x17)

HEX_NAVY = "#0B2545"
HEX_BLUE = "#1D4E89"
HEX_TEAL = "#1B7F5A"
HEX_CORAL = "#B83A3A"
HEX_MUTED = "#5B687A"
HEX_GRID = "#DCE3EC"

FONT_MAIN = "Segoe UI"


# ---------------------------------------------------------------------------
# Step 1: Prepare cropped visuals & French publication-grade charts
# ---------------------------------------------------------------------------
def crop_image(
    src, dst, top_frac=0.0, bottom_frac=0.0, left_frac=0.0, right_frac=0.0, max_width=1600
):
    with Image.open(src) as im:
        w, h = im.size
        box = (
            int(w * left_frac),
            int(h * top_frac),
            int(w * (1.0 - right_frac)),
            int(h * (1.0 - bottom_frac)),
        )
        cropped = im.crop(box)
        if max_width and cropped.width > max_width:
            new_h = int(cropped.height * (max_width / cropped.width))
            cropped = cropped.resize((max_width, new_h), Image.Resampling.LANCZOS)
        dst = Path(dst)
        if dst.suffix.lower() in (".jpg", ".jpeg"):
            cropped.convert("RGB").save(dst, format="JPEG", quality=92, optimize=True)
        else:
            cropped.save(dst, optimize=True)
    return dst


def build_alpha_sweep_chart(dst):
    with open(RESULTS / "hs_sweep.csv", newline="") as f:
        rows = list(csv.DictReader(f))

    alphas = [float(r["alpha"]) for r in rows]
    epes = [float(r["epe_px"]) for r in rows]
    best_i = int(np.argmin(epes))

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=220)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.semilogx(
        alphas, epes, marker="o", markersize=6.5, linewidth=2.4, color=HEX_CORAL, zorder=3
    )
    ax.scatter(
        [alphas[best_i]],
        [epes[best_i]],
        s=115,
        color=HEX_TEAL,
        edgecolor="white",
        linewidth=1.5,
        zorder=5,
        label=f"Optimum : α = {alphas[best_i]:.2f} (EPE = {epes[best_i]:.3f} px)",
    )
    ax.annotate(
        "Optimal\nα = 0,02\n(0,156 px)",
        xy=(alphas[best_i], epes[best_i]),
        xytext=(0.058, 0.36),
        fontsize=9,
        fontweight="bold",
        color=HEX_TEAL,
        arrowprops=dict(arrowstyle="->", color=HEX_TEAL, lw=1.5),
    )
    ax.annotate(
        "Sur-lissage\n(flot écrasé)",
        xy=(0.20, 2.14),
        xytext=(0.075, 2.02),
        fontsize=8.5,
        color=HEX_MUTED,
        arrowprops=dict(arrowstyle="->", color=HEX_MUTED, lw=1.1),
    )

    ax.set_xlabel("Paramètre de lissage α (échelle logarithmique)", fontsize=10, color=HEX_NAVY)
    ax.set_ylabel("EPE moyenne (pixels)", fontsize=10, color=HEX_NAVY)
    ax.set_title("Horn–Schunck : influence du lissage α (200 itérations)", fontsize=11, fontweight="bold", color=HEX_NAVY, pad=10)
    ax.grid(True, which="both", linestyle="--", linewidth=0.6, color=HEX_GRID)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(HEX_MUTED)
    ax.spines["bottom"].set_color(HEX_MUTED)
    ax.legend(frameon=True, facecolor="#F6F8FB", edgecolor=HEX_GRID, fontsize=8.8, loc="upper left")

    fig.tight_layout()
    fig.savefig(dst, dpi=220, facecolor="white")
    plt.close(fig)
    return dst


def build_noise_chart(dst):
    with open(RESULTS / "noise_robustness.csv", newline="") as f:
        rows = list(csv.DictReader(f))

    hs = [r for r in rows if r["method"] == "Horn-Schunck"]
    lk = [r for r in rows if r["method"] == "Lucas-Kanade"]
    sigmas = [float(r["noise_std"]) for r in hs]
    hs_epe = [float(r["epe_px"]) for r in hs]
    lk_epe = [float(r["epe_px"]) for r in lk]
    hs_bad = [float(r["bad_pixel_rate_3px"]) * 100.0 for r in hs]
    lk_bad = [float(r["bad_pixel_rate_3px"]) * 100.0 for r in lk]

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.8), dpi=220)
    fig.patch.set_facecolor("white")

    for ax, y_hs, y_lk, ylabel, title in (
        (axes[0], hs_epe, lk_epe, "EPE moyenne (pixels)", "Erreur moyenne (EPE) vs bruit"),
        (axes[1], hs_bad, lk_bad, "Mauvais pixels > 3 px (%)", "Taux de mauvais pixels vs bruit"),
    ):
        ax.set_facecolor("white")
        ax.plot(
            sigmas, y_hs, marker="o", linewidth=2.4, markersize=6, color=HEX_CORAL, label="Horn–Schunck (global)"
        )
        ax.plot(
            sigmas, y_lk, marker="s", linewidth=2.4, markersize=6, color=HEX_TEAL, label="Lucas–Kanade (local, 15×15)"
        )
        ax.axvspan(0.0, 0.025, color="#FCF0F0", alpha=0.55, zorder=0)
        ax.axvspan(0.025, 0.155, color="#ECF7F2", alpha=0.45, zorder=0)
        ax.set_xlabel("Écart-type du bruit gaussien σ", fontsize=9.5, color=HEX_NAVY)
        ax.set_ylabel(ylabel, fontsize=9.5, color=HEX_NAVY)
        ax.set_title(title, fontsize=10.5, fontweight="bold", color=HEX_NAVY, pad=8)
        ax.set_xlim(-0.005, 0.155)
        ax.grid(True, linestyle="--", linewidth=0.6, color=HEX_GRID)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=True, facecolor="white", edgecolor=HEX_GRID, fontsize=8.5, loc="upper left")

    axes[0].annotate(
        "HS meilleur\n(σ ≤ 0,02)",
        xy=(0.012, 0.36),
        xytext=(0.018, 1.75),
        fontsize=8.2,
        color=HEX_CORAL,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=HEX_CORAL, lw=1.1),
    )
    axes[0].text(0.072, 0.32, "LK plus robuste (σ ≥ 0,05)", fontsize=8.3, color=HEX_TEAL, fontweight="bold")

    fig.tight_layout(w_pad=2.2)
    fig.savefig(dst, dpi=220, facecolor="white")
    plt.close(fig)
    return dst


def build_runtime_chart(dst):
    with open(RESULTS / "comparison.csv", newline="") as f:
        rows = list(csv.DictReader(f))

    datasets = ["synthetic", "RubberWhale", "Venus", "Grove3"]
    labels = ["Synthétique\n(256×256)", "RubberWhale\n(584×388)", "Venus\n(420×380)", "Grove3\n(640×480)"]
    lookup = {(r["dataset"], r["method"]): float(r["runtime_ms"]) for r in rows}

    t_lk = [lookup[(d, "Lucas-Kanade")] for d in datasets]
    t_pyr = [lookup[(d, "LK + pyramid")] for d in datasets]
    t_hs = [lookup[(d, "Horn-Schunck")] for d in datasets]

    x = np.arange(len(datasets))
    w = 0.25

    fig, ax = plt.subplots(figsize=(6.8, 4.1), dpi=220)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    b1 = ax.bar(x - w, t_lk, width=w, color=HEX_BLUE, label="LK simple")
    b2 = ax.bar(x, t_pyr, width=w, color=HEX_TEAL, label="LK + pyramide")
    b3 = ax.bar(x + w, t_hs, width=w, color=HEX_CORAL, label="Horn–Schunck")

    ax.set_yscale("log")
    ax.set_ylim(10, 14000)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9, color=HEX_NAVY)
    ax.set_ylabel("Temps de calcul médian (ms, échelle log)", fontsize=9.5, color=HEX_NAVY)
    ax.set_title("Comparaison des temps de calcul (Python / NumPy)", fontsize=10.8, fontweight="bold", color=HEX_NAVY, pad=10)
    ax.grid(True, axis="y", which="both", linestyle="--", linewidth=0.6, color=HEX_GRID)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            txt = f"{val/1000:.2f}s" if val >= 1000 and val < 2000 else (f"{val/1000:.1f}s" if val >= 2000 else f"{val:.0f}")
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val * 1.15,
                txt,
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color=HEX_NAVY,
            )

    ax.legend(frameon=True, facecolor="#F6F8FB", edgecolor=HEX_GRID, fontsize=8.8, loc="upper left")
    fig.tight_layout()
    fig.savefig(dst, dpi=220, facecolor="white")
    plt.close(fig)
    return dst


def prepare_assets():
    PRO_ASSETS.mkdir(parents=True, exist_ok=True)
    return {
        "concept": crop_image(FIGURES / "fig_partb_concept.png", PRO_ASSETS / "concept.jpg", top_frac=0.0),
        "synthetic": crop_image(FIGURES / "fig_partb_synthetic.png", PRO_ASSETS / "synthetic.jpg", top_frac=0.0),
        "real": crop_image(FIGURES / "fig_partb_real.png", PRO_ASSETS / "real.jpg", top_frac=0.0),
        "nonrigid": crop_image(
            PRES_DIR / "assets" / "nonrigid_bear" / "slide7_bear_1.jpg",
            PRO_ASSETS / "nonrigid_bear.jpg",
            top_frac=0.0,
            bottom_frac=0.0,
        ),
        "alpha_chart": build_alpha_sweep_chart(PRO_ASSETS / "alpha_sweep_fr.png"),
        "noise_chart": build_noise_chart(PRO_ASSETS / "noise_robustness_fr.png"),
        "runtime_chart": build_runtime_chart(PRO_ASSETS / "runtime_comparison_fr.png"),
        "logo_fst": FIGURES / "logo_fst.png",
        "logo_uca": FIGURES / "logo_uca.png",
    }


# ---------------------------------------------------------------------------
# Step 2: PowerPoint layout helpers
# ---------------------------------------------------------------------------
def set_slide_bg(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_slide_transition(slide, speed="med"):
    """Add a smooth, subtle Fade transition (valid ECMA-376 OOXML order)."""
    sld = slide._element
    transition = parse_xml(
        f'<p:transition {nsdecls("p")} spd="{speed}"><p:fade/></p:transition>'
    )
    p_ns = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
    clr_map = sld.find(f"{p_ns}clrMapOvr")
    if clr_map is not None:
        clr_map.addnext(transition)
    else:
        c_sld = sld.find(f"{p_ns}cSld")
        c_sld.addnext(transition)


def add_rect(slide, left, top, width, height, fill_color, border_color=None, border_pt=0.75, rounded=False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    if rounded:
        shape.adjustments[0] = 0.06
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    if border_color is not None:
        shape.line.color.rgb = border_color
        shape.line.width = Pt(border_pt)
    else:
        shape.line.fill.background()
    return shape


def add_textbox(
    slide,
    left,
    top,
    width,
    height,
    text,
    font_size=14,
    bold=False,
    italic=False,
    color=INK,
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.TOP,
    font_name=FONT_MAIN,
):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = font_name
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return box


def add_bullets(
    slide,
    left,
    top,
    width,
    height,
    items,
    font_size=13.5,
    color=INK,
    space_after=6,
    bullet_char="▸ ",
    bullet_color=TEAL,
):
    """Add formatted bullet items; each item can be str or (bold_prefix, rest)."""
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)

    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.15

        r_bul = p.add_run()
        r_bul.text = bullet_char
        r_bul.font.name = FONT_MAIN
        r_bul.font.size = Pt(font_size)
        r_bul.font.bold = True
        r_bul.font.color.rgb = bullet_color

        if isinstance(item, tuple):
            prefix, rest = item
            r1 = p.add_run()
            r1.text = prefix
            r1.font.name = FONT_MAIN
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = NAVY

            r2 = p.add_run()
            r2.text = rest
            r2.font.name = FONT_MAIN
            r2.font.size = Pt(font_size)
            r2.font.color.rgb = color
        else:
            r1 = p.add_run()
            r1.text = item
            r1.font.name = FONT_MAIN
            r1.font.size = Pt(font_size)
            r1.font.color.rgb = color
    return box


def add_picture_fit(slide, img_path, left, top, max_w, max_h, center=True):
    """Insert an image preserving exact aspect ratio inside (max_w, max_h)."""
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / ih
    if max_w / max_h > ratio:
        h = max_h
        w = h * ratio
    else:
        w = max_w
        h = w / ratio
    x = left + (max_w - w) / 2.0 if center else left
    y = top + (max_h - h) / 2.0 if center else top
    return slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), Inches(w), Inches(h))


def add_card(slide, left, top, width, height, accent_color=None, accent_side="top", fill_color=WHITE):
    add_rect(slide, left, top, width, height, fill_color=fill_color, border_color=BORDER, border_pt=0.8, rounded=True)
    if accent_color is not None:
        if accent_side == "top":
            add_rect(slide, left + 0.04, top, width - 0.08, 0.07, fill_color=accent_color)
        elif accent_side == "left":
            add_rect(slide, left, top + 0.04, 0.08, height - 0.08, fill_color=accent_color)


def add_header_and_footer(slide, section_tag, title, subtitle, slide_num, total_slides):
    set_slide_bg(slide, BG_SLIDE)
    # Top slim navy bar
    add_rect(slide, 0, 0, 13.333, 0.09, fill_color=NAVY)
    add_rect(slide, 0, 0, 3.2, 0.09, fill_color=TEAL)

    # Section tag pill (top-right)
    pill_w = 2.35
    add_rect(slide, 13.333 - 0.55 - pill_w, 0.24, pill_w, 0.30, fill_color=LIGHT_NAVY, rounded=True)
    add_textbox(
        slide,
        13.333 - 0.55 - pill_w,
        0.24,
        pill_w,
        0.30,
        section_tag.upper(),
        font_size=9.5,
        bold=True,
        color=NAVY,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )

    # Slide title & subtitle
    add_textbox(slide, 0.55, 0.20, 9.7, 0.45, title, font_size=23, bold=True, color=NAVY)
    add_textbox(slide, 0.55, 0.65, 11.8, 0.32, subtitle, font_size=12.5, italic=False, color=MUTED)

    # Subtle divider line
    add_rect(slide, 0.55, 1.02, 12.23, 0.015, fill_color=BORDER)

    # Bottom footer
    add_rect(slide, 0.55, 7.06, 12.23, 0.012, fill_color=BORDER)
    add_textbox(
        slide,
        0.55,
        7.10,
        10.5,
        0.30,
        f"Motion X-Ray  ·  {AUTHORS_DISPLAY}  ·  FST Marrakech ({YEAR_LABEL})",
        font_size=9.5,
        color=MUTED,
        valign=MSO_ANCHOR.MIDDLE,
    )
    add_textbox(
        slide,
        11.8,
        7.10,
        0.98,
        0.30,
        f"{slide_num} / {total_slides}",
        font_size=9.5,
        bold=True,
        color=NAVY,
        align=PP_ALIGN.RIGHT,
        valign=MSO_ANCHOR.MIDDLE,
    )


def style_table(table, col_widths, headers, rows_data, font_size=11, highlight_cells=None):
    """Populate and style a crisp academic table.

    highlight_cells: dict of (row_idx, col_idx) -> RGBColor (bold colored text)
    """
    highlight_cells = highlight_cells or {}
    for c_idx, w in enumerate(col_widths):
        table.columns[c_idx].width = Inches(w)

    # Header row
    for c_idx, text in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = text
        r.font.name = FONT_MAIN
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = WHITE

    # Data rows
    for r_idx, row_vals in enumerate(rows_data):
        bg = WHITE if r_idx % 2 == 0 else RGBColor(0xF2, 0xF5, 0xFA)
        for c_idx, val in enumerate(row_vals):
            cell = table.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT_MAIN
            r.font.size = Pt(font_size)
            if (r_idx, c_idx) in highlight_cells:
                r.font.bold = True
                r.font.color.rgb = highlight_cells[(r_idx, c_idx)]
            else:
                r.font.bold = (c_idx == 0)
                r.font.color.rgb = INK


# ---------------------------------------------------------------------------
# Step 3: Build all 12 slides
# ---------------------------------------------------------------------------
def build_presentation():
    assets = prepare_assets()

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    total = 12

    # =======================================================================
    # SLIDE 1 — Cover
    # =======================================================================
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1, WHITE)

    # Left deep navy panel + teal accent bar
    add_rect(s1, 0, 0, 4.35, 7.5, fill_color=NAVY)
    add_rect(s1, 4.35, 0, 0.12, 7.5, fill_color=TEAL)

    # Decorative subtle geometric bars on left panel
    add_rect(s1, 0.55, 1.35, 1.15, 0.08, fill_color=TEAL)
    add_textbox(s1, 0.55, 1.55, 3.4, 0.45, "PROJET 3", font_size=13, bold=True, color=RGBColor(0x8E, 0xD1, 0xB7))
    add_textbox(
        s1,
        0.55,
        2.00,
        3.4,
        1.1,
        "Vision par\nOrdinateur",
        font_size=28,
        bold=True,
        color=WHITE,
    )
    add_textbox(
        s1,
        0.55,
        3.35,
        3.35,
        1.4,
        "Estimation du mouvement\npar flot optique dense :\napproche locale vs globale.",
        font_size=13.5,
        color=RGBColor(0xC9, 0xD6, 0xE5),
    )

    # Bottom institution info on left dark panel
    add_rect(s1, 0.55, 5.75, 3.25, 0.02, fill_color=RGBColor(0x2D, 0x4A, 0x6E))
    add_textbox(s1, 0.55, 5.90, 3.4, 0.4, "Université Cadi Ayyad", font_size=12, bold=True, color=WHITE)
    add_textbox(
        s1,
        0.55,
        6.22,
        3.4,
        0.75,
        f"FST Marrakech\nAnnée universitaire {YEAR_LABEL}",
        font_size=11,
        color=RGBColor(0xA8, 0xBA, 0xCE),
    )

    # Right side: logos top-right
    add_picture_fit(s1, assets["logo_fst"], 5.05, 0.42, 2.35, 0.95, center=False)
    add_picture_fit(s1, assets["logo_uca"], 11.45, 0.35, 1.15, 1.10, center=True)

    # Main title block
    add_textbox(s1, 5.05, 1.95, 7.7, 0.95, "Motion X-Ray", font_size=44, bold=True, color=NAVY)
    add_textbox(
        s1,
        5.05,
        2.92,
        7.7,
        1.05,
        "Comparaison des méthodes locales et globales\nd’estimation du mouvement",
        font_size=21,
        color=INK,
    )

    # Pill subtitle
    add_rect(s1, 5.05, 4.15, 6.45, 0.44, fill_color=TEAL_BG, border_color=TEAL, border_pt=0.9, rounded=True)
    add_textbox(
        s1,
        5.15,
        4.17,
        6.25,
        0.40,
        "Lucas–Kanade vs Horn–Schunck : Précision, Robustesse & Coût",
        font_size=12.5,
        bold=True,
        color=TEAL,
        valign=MSO_ANCHOR.MIDDLE,
    )

    # Author & Supervisor cards
    add_card(s1, 5.05, 5.15, 3.95, 1.55, accent_color=NAVY, accent_side="left", fill_color=BG_SLIDE)
    add_textbox(s1, 5.28, 5.28, 3.5, 0.32, "RÉALISÉ PAR", font_size=10, bold=True, color=MUTED)
    add_textbox(
        s1,
        5.28,
        5.62,
        3.6,
        0.95,
        "Mohamed Ait Abbou\nYahya Berghabi",
        font_size=15,
        bold=True,
        color=NAVY,
    )

    add_card(s1, 9.25, 5.15, 3.45, 1.55, accent_color=TEAL, accent_side="left", fill_color=BG_SLIDE)
    add_textbox(s1, 9.48, 5.28, 3.0, 0.32, "ENCADRÉ PAR", font_size=10, bold=True, color=MUTED)
    add_textbox(
        s1,
        9.48,
        5.62,
        3.1,
        0.95,
        f"{SUPERVISOR}\nPrésentation : 22 déc. 2026",
        font_size=14,
        bold=True,
        color=NAVY,
    )

    # =======================================================================
    # SLIDE 2 — Plan de la présentation (Sommaire)
    # =======================================================================
    s_plan = prs.slides.add_slide(blank)
    add_header_and_footer(
        s_plan,
        "Sommaire",
        "Plan de la présentation",
        "Vue d’ensemble de notre comparaison entre Lucas–Kanade et Horn–Schunck",
        2,
        total,
    )

    plan_items = [
        ("01", "Problématique & Méthodes", "Flot optique, problème de l’ouverture, Horn–Schunck (global) vs Lucas–Kanade (local & pyramidal).", NAVY),
        ("02", "Protocole & Données", "Pipeline partagé, jeux de données (synthétique & Middlebury) et métriques d’évaluation.", BLUE_MID),
        ("03", "Validation & Scènes réelles", "Réglage de α sur paire synthétique, puis comparaison sur RubberWhale et Venus.", TEAL),
        ("04", "Robustesse : Non rigide & Bruit", "Déformation sinusoïdale contrôlée (ours, DAVIS) et sensibilité au bruit gaussien.", CORAL),
        ("05", "Coût de calcul", "Temps d’exécution médians et compromis entre précision et latence.", BLUE_MID),
        ("06", "Synthèse & Conclusion", "Recommandations pratiques selon la scène, limites de l’étude et pistes d’amélioration.", TEAL),
    ]
    for idx, (num, ptitle, pdesc, pcol) in enumerate(plan_items):
        col_i = idx % 2
        row_i = idx // 2
        x = 0.55 + col_i * 6.26
        y = 1.25 + row_i * 1.56
        add_card(s_plan, x, y, 5.97, 1.38, accent_color=pcol, accent_side="left")
        # Number badge
        add_rect(s_plan, x + 0.24, y + 0.34, 0.70, 0.70, fill_color=pcol, rounded=True)
        add_textbox(
            s_plan, x + 0.24, y + 0.34, 0.70, 0.70, num,
            font_size=18, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
        )
        add_textbox(s_plan, x + 1.12, y + 0.16, 4.68, 0.36, ptitle, font_size=15, bold=True, color=NAVY)
        add_textbox(s_plan, x + 1.12, y + 0.54, 4.68, 0.74, pdesc, font_size=11.8, color=INK)

    add_rect(s_plan, 0.55, 6.02, 12.23, 0.78, fill_color=TEAL_BG, border_color=TEAL, border_pt=0.8, rounded=True)
    add_textbox(
        s_plan, 0.75, 6.08, 11.85, 0.66,
        "Fil conducteur : évaluer les deux méthodes de façon strictement équitable sur 3 axes : Précision + Robustesse + Coût de calcul.",
        font_size=13.2, bold=True, color=NAVY, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )

    # =======================================================================
    # SLIDE 3 — Problématique & Flot optique
    # =======================================================================
    s2 = prs.slides.add_slide(blank)
    add_header_and_footer(
        s2,
        "1 · Problématique",
        "Estimer le mouvement entre deux images",
        "Du déplacement apparent des pixels au problème de l’ouverture",
        3,
        total,
    )

    # Left column: 3 step cards
    cards_s2 = [
        (
            "1. Le flot optique dense",
            "À partir de deux images consécutives I₀ et I₁, associer à chaque pixel un vecteur de déplacement (u, v) = (dx, dy) en pixels.",
            NAVY,
        ),
        (
            "2. Constance de la luminosité",
            "On suppose qu’un point garde sa luminosité en bougeant : I₁(x+u, y+v) ≈ I₀(x, y).\nLa linéarisation de Taylor donne :   Iₓ·u + Iᵧ·v + Iₜ = 0.",
            BLUE_MID,
        ),
        (
            "3. Le problème de l’ouverture",
            "1 équation pour 2 inconnues (u, v) : sur un bord droit ou une zone unie, le mouvement est ambigu. Il faut ajouter une hypothèse (un a priori).",
            CORAL,
        ),
    ]
    for i, (ctitle, cbody, ccol) in enumerate(cards_s2):
        y = 1.25 + i * 1.55
        add_card(s2, 0.55, y, 7.35, 1.38, accent_color=ccol, accent_side="left")
        add_textbox(s2, 0.80, y + 0.12, 6.9, 0.35, ctitle, font_size=15, bold=True, color=ccol)
        add_textbox(s2, 0.80, y + 0.48, 6.9, 0.82, cbody, font_size=13, color=INK)

    # Right column: 3 Evaluation questions
    add_card(s2, 8.20, 1.25, 4.58, 4.48, accent_color=TEAL, accent_side="top")
    add_textbox(s2, 8.42, 1.45, 4.1, 0.40, "Objectif du Projet 3", font_size=16, bold=True, color=NAVY)
    add_textbox(
        s2,
        8.42,
        1.85,
        4.15,
        0.45,
        "Comparer équitablement deux approches sur 3 axes :",
        font_size=12,
        color=MUTED,
    )
    add_bullets(
        s2,
        8.42,
        2.38,
        4.15,
        3.15,
        [
            ("Précision : ", "quelle méthode se rapproche le plus du vrai mouvement (EPE, erreur angulaire) ?"),
            ("Robustesse : ", "comment réagissent-elles aux grands mouvements, au bruit et aux objets non rigides ?"),
            ("Coût de calcul : ", "quel est le compromis précision / temps d’exécution ?"),
        ],
        font_size=13,
        space_after=14,
        bullet_color=TEAL,
    )

    # Bottom highlight strip
    add_rect(s2, 0.55, 6.02, 12.23, 0.78, fill_color=TEAL_BG, border_color=TEAL, border_pt=0.8, rounded=True)
    add_textbox(
        s2,
        0.75,
        6.08,
        11.85,
        0.66,
        "Idée clé à retenir :  « Horn–Schunck lisse partout (global), Lucas–Kanade lisse localement (fenêtre). Le défaut de l’un est la force de l’autre. »",
        font_size=13.5,
        bold=True,
        color=NAVY,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )

    # =======================================================================
    # SLIDE 4 — Méthodes comparées : Local vs Global
    # =======================================================================
    s3 = prs.slides.add_slide(blank)
    add_header_and_footer(
        s3,
        "2 · Méthodes",
        "Méthodes comparées : approche locale vs globale",
        "Deux façons de lever le problème de l’ouverture + extension multi-échelle",
        4,
        total,
    )

    # Top visual card
    add_card(s3, 0.55, 1.18, 12.23, 3.15, fill_color=WHITE)
    add_picture_fit(s3, assets["concept"], 0.70, 1.26, 11.93, 2.98)

    # Bottom 3 method cards
    method_cards = [
        (
            "Horn–Schunck (Global)",
            CORAL,
            [
                ("A priori : ", "champ lisse sur toute l’image (α = 0,02, 200 itér.)."),
                ("Force : ", "champ dense complet, remplit les zones unies."),
                ("Limite : ", "lent ; floute les bords et les déformations."),
            ],
        ),
        (
            "Lucas–Kanade (Local)",
            BLUE_MID,
            [
                ("A priori : ", "flot constant dans une fenêtre 15×15 (système 2×2)."),
                ("Force : ", "très rapide et précis sur les zones texturées."),
                ("Limite : ", "échoue sur zones unies et déplacements > 1 px."),
            ],
        ),
        (
            "LK + Pyramide (3 niveaux)",
            TEAL,
            [
                ("Principe : ", "résolution grossier → fin par recalage successif."),
                ("Force : ", "ramène 9 px à ~2,25 px au quart de résolution."),
                ("Limite : ", "3–4× plus lent que LK simple (mais très sous HS)."),
            ],
        ),
    ]
    for i, (mtitle, mcol, mbullets) in enumerate(method_cards):
        x = 0.55 + i * 4.16
        add_card(s3, x, 4.50, 3.92, 2.38, accent_color=mcol, accent_side="top")
        add_textbox(s3, x + 0.16, 4.64, 3.60, 0.36, mtitle, font_size=14.5, bold=True, color=mcol)
        add_bullets(s3, x + 0.16, 5.04, 3.60, 1.75, mbullets, font_size=11.5, space_after=6, bullet_color=mcol)

    # =======================================================================
    # SLIDE 5 — Conception, Données & Méthodologie
    # =======================================================================
    s4 = prs.slides.add_slide(blank)
    add_header_and_footer(
        s4,
        "3 · Méthodologie",
        "Conception du pipeline, données et métriques",
        "Un protocole reproductible garantissant une comparaison strictement équitable",
        5,
        total,
    )

    # Top pipeline diagram (5 steps + arrows)
    steps_pipe = [
        ("1. Images", "I₀, I₁ brutes\n(PNG)", NAVY),
        ("2. Prétraitement", "Gris [0, 1]\nFlou σ = 1,5", BLUE_MID),
        ("3. Gradients", "Ix, Iy centrés\nIt = I₁ − I₀", BLUE_MID),
        ("4. Estimateurs", "HS | LK |\nLK + pyramide", TEAL),
        ("5. Évaluation", "EPE, AE, >3 px\nTemps médian", CORAL),
    ]
    for i, (stitle, ssub, scol) in enumerate(steps_pipe):
        x = 0.55 + i * 2.52
        add_card(s4, x, 1.25, 2.16, 1.28, accent_color=scol, accent_side="top")
        add_textbox(s4, x + 0.08, 1.40, 2.00, 0.32, stitle, font_size=12.5, bold=True, color=scol, align=PP_ALIGN.CENTER)
        add_textbox(s4, x + 0.08, 1.74, 2.00, 0.72, ssub, font_size=11.5, color=INK, align=PP_ALIGN.CENTER)
        if i < len(steps_pipe) - 1:
            add_textbox(
                s4, x + 2.16, 1.62, 0.36, 0.50, "→", font_size=22, bold=True, color=MUTED, align=PP_ALIGN.CENTER
            )

    # Bottom-left: Datasets table
    add_card(s4, 0.55, 2.82, 7.15, 4.02, accent_color=NAVY, accent_side="left")
    add_textbox(s4, 0.80, 2.95, 6.7, 0.35, "Jeux de données évalués (Synthétique + Middlebury)", font_size=14.5, bold=True, color=NAVY)

    tbl_shape = s4.shapes.add_table(5, 4, Inches(0.80), Inches(3.40), Inches(6.65), Inches(2.65))
    style_table(
        tbl_shape.table,
        [1.75, 1.35, 1.55, 2.00],
        ["Jeu de données", "Taille", "Vitesse moy / max", "Rôle dans l’étude"],
        [
            ["Synthétique", "256 × 256", "2,24 / 2,24 px", "Validation & réglage"],
            ["RubberWhale", "584 × 388", "1,26 / 4,62 px", "Faible mouvement réel"],
            ["Venus", "420 × 380", "3,80 / 9,38 px", "Grand mouvement"],
            ["Grove3", "640 × 480", "3,91 / 18,61 px", "Scène complexe"],
        ],
        font_size=11,
    )
    add_textbox(
        s4,
        0.80,
        6.18,
        6.65,
        0.55,
        "Note : les pixels corrompus (.flo ~10⁹) sont masqués uniquement lors des métriques. Test non rigide illustré sur DAVIS (ours) et évalué sur Grove3 dans le rapport.",
        font_size=10.2,
        italic=True,
        color=MUTED,
    )

    # Bottom-right: Metrics & Protocol card
    add_card(s4, 7.98, 2.82, 4.80, 4.02, accent_color=TEAL, accent_side="left")
    add_textbox(s4, 8.22, 2.95, 4.4, 0.35, "Métriques & Règles du protocole", font_size=14.5, bold=True, color=TEAL)
    add_bullets(
        s4,
        8.22,
        3.42,
        4.38,
        3.30,
        [
            ("EPE (px) : ", "distance euclidienne moyenne entre flèche prédite et vérité terrain."),
            ("Erreur angulaire (°) : ", "précision de direction (convention de Barron, +1)."),
            ("Mauvais pixels (%) : ", "part des pixels avec EPE > 3 px (détecte les outliers)."),
            ("Hyperparamètres figés : ", "réglés uniquement sur la paire synthétique (HS α=0,02, LK w=15), puis jamais retouchés."),
            ("Temps (ms) : ", "médiane de 3 exécutions après préchauffage sur la même machine."),
        ],
        font_size=11.8,
        space_after=8,
        bullet_color=TEAL,
    )

    # =======================================================================
    # SLIDE 6 — Réglage de alpha & Paire Synthétique
    # =======================================================================
    s5 = prs.slides.add_slide(blank)
    add_header_and_footer(
        s5,
        "4 · Validation",
        "Réglage de α (Horn–Schunck) et paire synthétique",
        "Validation contrôlée sur un mouvement constant exact de (2, 1) px (vitesse 2,24 px)",
        6,
        total,
    )

    # Left card: HS alpha sweep chart
    add_card(s5, 0.55, 1.20, 5.75, 4.55, accent_color=CORAL, accent_side="top")
    add_picture_fit(s5, assets["alpha_chart"], 0.68, 1.34, 5.49, 3.35)
    add_textbox(
        s5,
        0.75,
        4.74,
        5.35,
        0.90,
        "• α trop faible (0,005) : sensible au bruit (0,37 px).\n• α = 0,02 (optimal) : EPE = 0,156 px, moyenne (2,02 ; 1,03).\n• α ≥ 0,05 : sur-lissage, le champ s’écrase vers 0.",
        font_size=11.2,
        color=INK,
    )

    # Right card: Synthetic comparison figure + KPIs
    add_card(s5, 6.52, 1.20, 6.26, 4.55, accent_color=TEAL, accent_side="top")
    add_textbox(s5, 6.72, 1.33, 5.8, 0.32, "Flot estimé (haut) et cartes d’erreur EPE (bas)", font_size=12.5, bold=True, color=NAVY)
    add_picture_fit(s5, assets["synthetic"], 6.64, 1.66, 6.02, 3.00)

    # 3 KPI pills inside right card
    kpis_s5 = [
        ("LK + pyramide", "0,059 px", "AE 0,98° · Meilleur", TEAL, TEAL_BG),
        ("Horn–Schunck", "0,156 px", "AE 2,27° · 2ᵉ", CORAL, CORAL_BG),
        ("Lucas–Kanade", "0,331 px", "AE 3,03° · 3ᵉ", BLUE_MID, LIGHT_NAVY),
    ]
    for i, (klabel, kval, ksub, kcol, kbg) in enumerate(kpis_s5):
        kx = 6.70 + i * 1.98
        add_rect(s5, kx, 4.78, 1.88, 0.85, fill_color=kbg, border_color=kcol, border_pt=0.8, rounded=True)
        add_textbox(s5, kx, 4.82, 1.88, 0.24, klabel, font_size=9.5, bold=True, color=kcol, align=PP_ALIGN.CENTER)
        add_textbox(s5, kx, 5.05, 1.88, 0.30, kval, font_size=15, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
        add_textbox(s5, kx, 5.36, 1.88, 0.22, ksub, font_size=8.8, color=MUTED, align=PP_ALIGN.CENTER)

    # Bottom takeaway
    add_rect(s5, 0.55, 5.95, 12.23, 0.85, fill_color=LIGHT_NAVY, border_color=NAVY, border_pt=0.6, rounded=True)
    add_textbox(
        s5,
        0.75,
        6.02,
        11.83,
        0.72,
        "Bilan validation : les 3 méthodes retrouvent le vrai mouvement (0 % de mauvais pixels) et passent le critère EPE < 0,5 px. Sur un mouvement uniforme, le lissage global de HS surpasse LK simple, mais LK pyramidal reste le plus précis.",
        font_size=12.5,
        color=INK,
        valign=MSO_ANCHOR.MIDDLE,
    )

    # =======================================================================
    # SLIDE 7 — Résultats réels Middlebury
    # =======================================================================
    s6 = prs.slides.add_slide(blank)
    add_header_and_footer(
        s6,
        "5 · Scènes réelles",
        "Scènes Middlebury : petit vs grand mouvement",
        "HS gagne légèrement sur petit mouvement ; LK pyramidal domine dès que la vitesse dépasse 2–3 px",
        7,
        total,
    )

    # Left visual: RubberWhale + Venus
    add_card(s6, 0.55, 1.20, 7.65, 5.62, fill_color=WHITE)
    add_picture_fit(s6, assets["real"], 0.65, 1.32, 7.45, 5.05)
    add_textbox(
        s6,
        0.70,
        6.40,
        7.35,
        0.35,
        "Haut : RubberWhale (vitesse max 4,6 px, HS meilleur).   Bas : Venus (vitesse max 9,4 px, LK+pyramide domine).",
        font_size=10.5,
        italic=True,
        color=MUTED,
        align=PP_ALIGN.CENTER,
    )

    # Right column: summary table + analysis
    add_card(s6, 8.40, 1.20, 4.38, 3.25, accent_color=NAVY, accent_side="top")
    add_textbox(s6, 8.58, 1.34, 4.0, 0.34, "EPE (px) et Mauvais pixels (%)", font_size=13, bold=True, color=NAVY)
    t_real = s6.shapes.add_table(4, 4, Inches(8.56), Inches(1.75), Inches(4.06), Inches(2.45))
    style_table(
        t_real.table,
        [1.18, 0.90, 1.04, 0.94],
        ["Scène", "LK", "LK+Pyr", "HS"],
        [
            ["RubberWhale", "0,473\n(1,5%)", "0,491\n(2,0%)", "0,439\n(0,9%)"],
            ["Venus", "2,006\n(26,7%)", "0,978\n(8,4%)", "2,172\n(31,2%)"],
            ["Grove3", "1,840\n(22,1%)", "1,270\n(12,5%)", "2,569\n(29,5%)"],
        ],
        font_size=10.2,
        highlight_cells={(0, 3): TEAL, (1, 2): TEAL, (2, 2): TEAL},
    )

    # Key insights card
    add_card(s6, 8.40, 4.62, 4.38, 2.20, accent_color=TEAL, accent_side="left", fill_color=TEAL_BG)
    add_textbox(s6, 8.62, 4.74, 4.0, 0.32, "Enseignements clés", font_size=13.5, bold=True, color=TEAL)
    add_bullets(
        s6,
        8.62,
        5.08,
        4.02,
        1.65,
        [
            ("RubberWhale : ", "mouvement doux → HS gagne (0,439 px, 0,9% d’outliers)."),
            ("Venus & Grove3 : ", "la limite de Taylor casse HS et LK simple (> 2 px)."),
            ("Pyramide : ", "réduit l’erreur de > 50% sur Venus (2,17 → 0,98 px)."),
        ],
        font_size=11.2,
        space_after=5,
        bullet_color=TEAL,
    )

    # =======================================================================
    # SLIDE 8 — Robustesse 1/2 : Déformation non rigide (ours, DAVIS 2017)
    # =======================================================================
    s7 = prs.slides.add_slide(blank)
    add_header_and_footer(
        s7,
        "6 · Non rigide",
        "Robustesse (1/2) : objet non rigide (déformation sinusoïdale)",
        "Déformation exacte appliquée à une photo réelle (ours, DAVIS 2017) : u = A·sin(2πy/110), v = A·sin(2πx/110 + π/3)",
        8,
        total,
    )

    # Top full-width visual (bear: straight grid -> wavy grid -> LK+pyramid arrows)
    add_card(s7, 0.55, 1.20, 12.23, 3.65, fill_color=WHITE)
    add_picture_fit(s7, assets["nonrigid"], 0.72, 1.32, 11.89, 3.40)

    # Bottom 3 KPI cards + right interpretation
    nr_kpis = [
        ("LK + pyramide (3 px)", "0,443 px", "5 px : 1,10 px · Meilleur", TEAL, TEAL_BG),
        ("LK simple (3 px)", "0,619 px", "AE 7,4° · 0,1 % mauvais", BLUE_MID, LIGHT_NAVY),
        ("Horn–Schunck (3 px)", "0,765 px", "5 px : 2,91 px · Aplatit l’onde", CORAL, CORAL_BG),
    ]
    for i, (lbl, val, sub, col, bg) in enumerate(nr_kpis):
        x = 0.55 + i * 2.52
        add_rect(s7, x, 5.05, 2.36, 1.75, fill_color=bg, border_color=col, border_pt=1.0, rounded=True)
        add_textbox(s7, x + 0.1, 5.18, 2.16, 0.34, lbl, font_size=11, bold=True, color=col, align=PP_ALIGN.CENTER)
        add_textbox(s7, x + 0.1, 5.56, 2.16, 0.52, val, font_size=24, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
        add_textbox(s7, x + 0.1, 6.18, 2.16, 0.48, sub, font_size=10, color=INK, align=PP_ALIGN.CENTER)

    add_card(s7, 8.15, 5.05, 4.63, 1.75, accent_color=NAVY, accent_side="left")
    add_textbox(s7, 8.38, 5.16, 4.25, 0.32, "Pourquoi LK gagne sur le non rigide ?", font_size=13, bold=True, color=NAVY)
    add_bullets(
        s7,
        8.38,
        5.50,
        4.25,
        1.22,
        [
            ("HS : ", "le lissage global aplatit les crêtes de l’onde."),
            ("LK + pyramide : ", "la fenêtre locale et la pyramide suivent la courbure (1,10 px vs 2,91 px à 5 px)."),
        ],
        font_size=11.5,
        space_after=5,
        bullet_color=TEAL,
    )

    # =======================================================================
    # SLIDE 9 — Robustesse 2/2 : Bruit gaussien
    # =======================================================================
    s8 = prs.slides.add_slide(blank)
    add_header_and_footer(
        s8,
        "7 · Bruit",
        "Robustesse (2/2) : sensibilité au bruit gaussien",
        "Bruit additif N(0, σ) appliqué aux images brutes avant le prétraitement partagé (paire synthétique)",
        9,
        total,
    )

    # Left: crisp French 2-panel noise chart
    add_card(s8, 0.55, 1.20, 7.95, 4.45, fill_color=WHITE)
    add_picture_fit(s8, assets["noise_chart"], 0.65, 1.32, 7.75, 4.20)

    # Right: table
    add_card(s8, 8.70, 1.20, 4.08, 4.45, accent_color=NAVY, accent_side="top")
    add_textbox(s8, 8.86, 1.34, 3.8, 0.34, "Résultats chiffrés (EPE & > 3 px)", font_size=12.5, bold=True, color=NAVY)

    t_noise = s8.shapes.add_table(7, 4, Inches(8.84), Inches(1.74), Inches(3.80), Inches(3.70))
    style_table(
        t_noise.table,
        [0.78, 0.96, 0.96, 1.10],
        ["σ", "HS (px)", "LK (px)", "HS / LK >3px"],
        [
            ["0,00", "0,156", "0,331", "0% / 0%"],
            ["0,01", "0,329", "0,418", "0% / 0%"],
            ["0,02", "0,608", "0,617", "0% / 0%"],
            ["0,05", "1,513", "1,391", "3,8% / 2,6%"],
            ["0,10", "2,477", "2,034", "30,3% / 11,8%"],
            ["0,15", "2,889", "2,235", "43,0% / 18,1%"],
        ],
        font_size=10.3,
        highlight_cells={
            (0, 1): TEAL,
            (1, 1): TEAL,
            (2, 1): TEAL,
            (3, 2): TEAL,
            (4, 2): TEAL,
            (5, 2): TEAL,
        },
    )

    # Bottom takeaway strip
    add_rect(s8, 0.55, 5.86, 12.23, 0.95, fill_color=CORAL_BG, border_color=CORAL, border_pt=0.8, rounded=True)
    add_textbox(
        s8,
        0.75,
        5.94,
        11.83,
        0.80,
        "Interprétation : à faible bruit (σ ≤ 0,02), Horn–Schunck reste meilleur. Au-delà (σ ≥ 0,05), les gradients bruités se propagent globalement dans HS (43 % de mauvais pixels à σ = 0,15), tandis que LK moyenne le bruit dans chaque fenêtre 15×15 (18,1 %).",
        font_size=12.3,
        color=INK,
        valign=MSO_ANCHOR.MIDDLE,
    )

    # =======================================================================
    # SLIDE 10 — Coût de calcul
    # =======================================================================
    s9 = prs.slides.add_slide(blank)
    add_header_and_footer(
        s9,
        "8 · Coût de calcul",
        "Coût de calcul : le compromis précision / latence",
        "Temps médian de 3 exécutions (Python 3.14 / NumPy / SciPy, même machine)",
        10,
        total,
    )

    # Left: Bar chart
    add_card(s9, 0.55, 1.20, 7.10, 5.62, fill_color=WHITE)
    add_picture_fit(s9, assets["runtime_chart"], 0.68, 1.32, 6.84, 5.35)

    # Right top: Table
    add_card(s9, 7.88, 1.20, 4.90, 2.85, accent_color=NAVY, accent_side="top")
    add_textbox(s9, 8.05, 1.34, 4.5, 0.34, "Temps médians par paire d’images", font_size=13, bold=True, color=NAVY)
    t_time = s9.shapes.add_table(5, 4, Inches(8.04), Inches(1.74), Inches(4.58), Inches(2.15))
    style_table(
        t_time.table,
        [1.36, 0.96, 1.12, 1.14],
        ["Jeu", "LK", "LK+Pyr", "HS"],
        [
            ["Synthétique", "20 ms", "74 ms", "1 450 ms"],
            ["RubberWhale", "65 ms", "270 ms", "4 884 ms"],
            ["Venus", "41 ms", "195 ms", "3 508 ms"],
            ["Grove3", "93 ms", "396 ms", "6 720 ms"],
        ],
        font_size=10.5,
        highlight_cells={(0, 1): TEAL, (1, 1): TEAL, (2, 1): TEAL, (3, 1): TEAL, (3, 3): CORAL},
    )

    # Right bottom: 2 punchy KPI callouts
    add_rect(s9, 7.88, 4.28, 2.34, 1.28, fill_color=CORAL_BG, border_color=CORAL, border_pt=0.9, rounded=True)
    add_textbox(s9, 7.95, 4.38, 2.20, 0.55, "72 – 85×", font_size=26, bold=True, color=CORAL, align=PP_ALIGN.CENTER)
    add_textbox(s9, 7.95, 4.98, 2.20, 0.50, "HS plus lent que\nLK simple", font_size=11, color=INK, align=PP_ALIGN.CENTER)

    add_rect(s9, 10.44, 4.28, 2.34, 1.28, fill_color=TEAL_BG, border_color=TEAL, border_pt=0.9, rounded=True)
    add_textbox(s9, 10.51, 4.38, 2.20, 0.55, "17 – 20×", font_size=26, bold=True, color=TEAL, align=PP_ALIGN.CENTER)
    add_textbox(s9, 10.51, 4.98, 2.20, 0.50, "HS plus lent que\nLK + pyramide", font_size=11, color=INK, align=PP_ALIGN.CENTER)

    add_card(s9, 7.88, 5.74, 4.90, 1.08, accent_color=BLUE_MID, accent_side="left")
    add_textbox(
        s9,
        8.10,
        5.84,
        4.55,
        0.90,
        "Pourquoi cet écart ? HS exécute 200 convolutions globales sur toute l’image, contre quelques filtres uniformes et un système 2×2 direct pour LK.",
        font_size=11.3,
        color=INK,
        valign=MSO_ANCHOR.MIDDLE,
    )

    # =======================================================================
    # SLIDE 11 — Synthèse, Limites & Recommandation pratique
    # =======================================================================
    s10 = prs.slides.add_slide(blank)
    add_header_and_footer(
        s10,
        "9 · Synthèse",
        "Synthèse critique et recommandation pratique",
        "Il n’existe pas de gagnant universel : le choix dépend du mouvement, du bruit et de la latence",
        11,
        total,
    )

    # Top 3 decision cards
    recs = [
        (
            "Choisir Horn–Schunck",
            "Quand le mouvement est faible & régulier",
            CORAL,
            CORAL_BG,
            [
                "Mouvements lents et continus (ex. RubberWhale : 0,439 px).",
                "Scène avec grandes zones uniformes à remplir.",
                "Faible bruit et aucune contrainte temps réel.",
            ],
        ),
        (
            "Choisir LK + Pyramide  ★",
            "Recommandation par défaut",
            TEAL,
            TEAL_BG,
            [
                "Grands mouvements jusqu’à ~18 px (Venus, Grove3).",
                "Objets non rigides qui se déforment (0,44 px à 3 px).",
                "Excellent compromis précision / rapidité (< 400 ms).",
            ],
        ),
        (
            "Choisir LK Simple",
            "Quand la vitesse prime",
            BLUE_MID,
            LIGHT_NAVY,
            [
                "Mouvements faibles (< 1–2 px) et scènes texturées.",
                "Environnements très bruités (meilleur à σ = 0,15).",
                "Ultra-rapide : 20 à 93 ms par paire d’images.",
            ],
        ),
    ]
    for i, (rtitle, rsub, rcol, rbg, ritems) in enumerate(recs):
        x = 0.55 + i * 4.16
        add_card(s10, x, 1.25, 3.92, 3.45, accent_color=rcol, accent_side="top")
        add_rect(s10, x + 0.16, 1.44, 3.60, 0.68, fill_color=rbg, rounded=True)
        add_textbox(s10, x + 0.24, 1.48, 3.44, 0.34, rtitle, font_size=14, bold=True, color=rcol)
        add_textbox(s10, x + 0.24, 1.80, 3.44, 0.28, rsub, font_size=10.5, italic=True, color=MUTED)
        add_bullets(s10, x + 0.18, 2.26, 3.58, 2.30, ritems, font_size=12, space_after=10, bullet_color=rcol)

    # Bottom: Limits & Perspectives box
    add_card(s10, 0.55, 4.95, 12.23, 1.88, accent_color=NAVY, accent_side="left")
    add_textbox(s10, 0.80, 5.06, 11.7, 0.34, "Limites de l’étude et pistes d’amélioration", font_size=14, bold=True, color=NAVY)
    add_bullets(
        s10,
        0.80,
        5.44,
        5.75,
        1.30,
        [
            ("Données : ", "3 scènes Middlebury + 1 paire synthétique ; déformation non rigide contrôlée."),
            ("Conditions : ", "pas d’occultations majeures ni de variations d’éclairage testées."),
        ],
        font_size=11.8,
        space_after=6,
        bullet_color=NAVY,
    )
    add_bullets(
        s10,
        6.75,
        5.44,
        5.85,
        1.30,
        [
            ("Implémentation : ", "un Horn–Schunck multi-échelle (pyramidal) et compilé/GPU réduirait l’écart."),
            ("Ouverture : ", "méthodes modernes (TV-L1, RAFT) pour gérer discontinuités et occultations."),
        ],
        font_size=11.8,
        space_after=6,
        bullet_color=TEAL,
    )

    # =======================================================================
    # SLIDE 11 — Conclusion & Questions
    # =======================================================================
    s11 = prs.slides.add_slide(blank)
    set_slide_bg(s11, NAVY)

    # Top teal accent stripe
    add_rect(s11, 0, 0, 13.333, 0.14, fill_color=TEAL)

    # Subtle centered card
    add_rect(s11, 1.35, 1.15, 10.63, 4.95, fill_color=RGBColor(0x11, 0x31, 0x59), border_color=TEAL, border_pt=1.2, rounded=True)

    add_textbox(
        s11,
        1.65,
        1.48,
        10.03,
        0.45,
        "CONCLUSION",
        font_size=13,
        bold=True,
        color=RGBColor(0x8E, 0xD1, 0xB7),
        align=PP_ALIGN.CENTER,
    )
    add_textbox(
        s11,
        1.85,
        2.02,
        9.63,
        1.35,
        "« Horn–Schunck lisse partout, Lucas–Kanade lisse localement.\nLe bon choix dépend de la plage de mouvement,\ndu niveau de bruit et du budget de latence. »",
        font_size=20,
        italic=True,
        color=WHITE,
        align=PP_ALIGN.CENTER,
    )

    add_rect(s11, 4.9, 3.60, 3.53, 0.03, fill_color=TEAL)

    add_textbox(
        s11,
        1.65,
        3.88,
        10.03,
        0.75,
        "Merci pour votre attention",
        font_size=34,
        bold=True,
        color=WHITE,
        align=PP_ALIGN.CENTER,
    )
    add_textbox(
        s11,
        1.65,
        4.66,
        10.03,
        0.45,
        "Avez-vous des questions ?",
        font_size=18,
        color=RGBColor(0xC9, 0xD6, 0xE5),
        align=PP_ALIGN.CENTER,
    )

    # GitHub repo pill
    add_rect(s11, 3.35, 5.26, 6.63, 0.48, fill_color=NAVY, border_color=RGBColor(0x3D, 0x62, 0x8F), border_pt=0.9, rounded=True)
    add_textbox(
        s11,
        3.45,
        5.28,
        6.43,
        0.44,
        f"Code reproductible :  {REPO_URL}",
        font_size=12,
        bold=True,
        color=RGBColor(0x8E, 0xD1, 0xB7),
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )

    # Bottom footer on dark slide
    add_textbox(
        s11,
        0.65,
        6.55,
        12.03,
        0.45,
        f"{AUTHORS_DISPLAY}  ·  Encadré par {SUPERVISOR}  ·  {INSTITUTION} ({YEAR_LABEL})",
        font_size=11.5,
        color=RGBColor(0xA8, 0xBA, 0xCE),
        align=PP_ALIGN.CENTER,
    )

    # Add a smooth, subtle Fade transition to every slide
    for slide in prs.slides:
        add_slide_transition(slide, speed="med")

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Saved polished presentation: {OUT_PPTX.relative_to(ROOT)} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build_presentation()
