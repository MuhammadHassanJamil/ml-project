"""Generate 3-slide academic presentation (PPTX + PDF) for LandWatch AI."""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

from reportlab.lib import colors as rl_colors
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas


# Palette (matches reference clean academic theme + LandWatch emerald/blue)
BG_LIGHT = RGBColor(248, 250, 252)
WHITE = RGBColor(255, 255, 255)
NAVY = RGBColor(15, 23, 42)
SLATE = RGBColor(71, 85, 105)
MUTED = RGBColor(100, 116, 139)
BLUE = RGBColor(29, 78, 216)
BLUE_SOFT = RGBColor(239, 246, 255)
EMERALD = RGBColor(5, 150, 105)
EMERALD_SOFT = RGBColor(236, 253, 245)
AMBER = RGBColor(180, 83, 9)
AMBER_SOFT = RGBColor(255, 251, 235)
BORDER = RGBColor(203, 213, 225)


def _add_rect(
    slide, left: float, top: float, width: float, height: float,
    fill_rgb: RGBColor, border_rgb: RGBColor | None = None, rounded: bool = True
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_rgb
    if border_rgb is not None:
        shp.line.color.rgb = border_rgb
        shp.line.width = Pt(1)
    else:
        shp.line.fill.background()
    if rounded and hasattr(shp, "adjustments") and len(shp.adjustments) > 0:
        shp.adjustments[0] = 0.04
    return shp


def _add_text(
    slide, left: float, top: float, width: float, height: float,
    text: str, font_size: int = 12, bold: bool = False, color: RGBColor = NAVY,
    align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = Pt(4)
    tf.margin_right = Pt(4)
    tf.margin_top = Pt(2)
    tf.margin_bottom = Pt(2)
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = "Calibri"
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.color.rgb = color
    return tb


def _add_label_value(
    slide, left: float, top: float, width: float, height: float,
    label: str, value: str, font_size: int = 10.5
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Pt(4)
    tf.margin_right = Pt(4)
    tf.margin_top = Pt(2)
    tf.margin_bottom = Pt(2)
    p = tf.paragraphs[0]
    r1 = p.add_run()
    r1.text = f"{label}: "
    r1.font.name = "Calibri"
    r1.font.size = Pt(font_size)
    r1.font.bold = True
    r1.font.color.rgb = BLUE
    r2 = p.add_run()
    r2.text = value
    r2.font.name = "Calibri"
    r2.font.size = Pt(font_size)
    r2.font.bold = False
    r2.font.color.rgb = NAVY


def build_pptx(out_path: Path) -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ================= SLIDE 1: TITLE =================
    s1 = prs.slides.add_slide(blank)
    _add_rect(s1, 0, 0, 13.333, 7.5, BG_LIGHT, rounded=False)
    _add_rect(s1, 0, 0, 13.333, 0.14, BLUE, rounded=False)

    # Academic badge
    _add_rect(s1, 5.75, 0.85, 1.83, 0.42, BLUE_SOFT, BLUE)
    _add_text(s1, 5.75, 0.85, 1.83, 0.42, "SEMESTER PROJECT", 11, True, BLUE, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)

    _add_text(
        s1, 0.9, 1.55, 11.53, 1.0,
        "LandWatch AI: Urban Expansion Monitoring Platform",
        34, True, NAVY, PP_ALIGN.CENTER,
    )
    _add_text(
        s1, 1.4, 2.55, 10.5, 0.9,
        "An end-to-end geospatial AI platform monitoring urban growth and land-cover transitions across Lahore District (2018–2026) using Sentinel-2 imagery, a Vision Transformer trained from scratch, and cloud deployment.",
        15, False, SLATE, PP_ALIGN.CENTER,
    )

    # Metadata Card
    _add_rect(s1, 2.35, 3.85, 8.63, 2.55, WHITE, BORDER)
    _add_rect(s1, 2.35, 3.85, 0.12, 2.55, EMERALD, rounded=False)

    meta_rows = [
        ("Presented by", "Muhammad Hassan Jamil"),
        ("Instructor", "Dr. Rao Muhammad Adeel Nawab"),
        ("Department", "Department of Computer Science, COMSATS University Islamabad, Lahore Campus"),
        ("Tech Stack", "PyTorch • Hugging Face ViT • FastAPI • Google Earth Engine / ESA WorldCover • Streamlit"),
    ]
    y = 4.1
    for lbl, val in meta_rows:
        _add_label_value(s1, 2.7, y, 8.0, 0.45, lbl, val, font_size=13)
        y += 0.52

    # ================= SLIDE 2: TECHNICAL SPECIFICATION =================
    s2 = prs.slides.add_slide(blank)
    _add_rect(s2, 0, 0, 13.333, 7.5, BG_LIGHT, rounded=False)
    _add_rect(s2, 0, 0, 13.333, 0.12, BLUE, rounded=False)

    _add_text(s2, 0.55, 0.28, 8.5, 0.4, "TECHNICAL SPECIFICATION", 22, True, BLUE)
    _add_text(s2, 0.55, 0.68, 8.5, 0.32, "LandWatch AI — Lahore District Urban Expansion & Land-Cover System", 12.5, False, SLATE)

    # Left Column Cards (Specs)
    specs = [
        (
            "Dataset & Study Area",
            "Sentinel-2 L2A (COPERNICUS/S2_SR_HARMONIZED, Oct–Nov 2018–2026) over Lahore District (1,675.57 km², EPSG:4326/32643) + ESA WorldCover 10m (2021) weak reference; 16×16 tiles (320m); 5 classes; spatial test set = 4,914 samples."
        ),
        (
            "Input & Output",
            "Input: (9, 16, 16) tensor — 6 Sentinel-2 bands (B2, B3, B4, B8, B11, B12) + 3 rescaled indices (NDVI, NDBI, MNDWI) in [0, 1]. Output: 5-class probabilities, softmax confidence raster, 5×5 transition matrix (km²), & PDF report."
        ),
        (
            "Algorithm & Model Comparison",
            "ViTForImageClassification trained FROM SCRATCH (1,812,101 params, patch=4, dim=192, 4 layers, 3 heads, intermediate=768): (1) 6-ch 64×64 spectral rules (139 tiles, 0 Water), (2) 6-ch 16×16 WorldCover (74.07% Acc / 0.5469 F1), (3) Best 9-ch 16×16 + Purity + TTA (83.64% Acc / 0.6264 F1)."
        ),
        (
            "Training Regime",
            "AdamW (lr=5e-4, weight_decay=0.01), 5-epoch linear warmup + cosine decay, label_smoothing=0.05, inverse-sqrt class weights (max=3.5), flips + 90° rotations, batch_size=64, AMP (Colab T4 GPU), early stopping (patience=10, best epoch 19/29), train label_purity ≥ 0.68."
        ),
        (
            "Evaluation Methodology & Measures",
            "Spatial-block train/val/test split (prevents neighboring tile leakage); Accuracy (83.64%), Macro Precision (64.52%), Macro Recall (61.57%), Macro F1 (62.64%), Confusion Matrix, & Confidence-thresholded (≥0.55) Change Detection."
        ),
    ]

    cy = 1.15
    for title_txt, desc_txt in specs:
        _add_rect(s2, 0.55, cy, 8.2, 1.12, WHITE, BORDER)
        _add_rect(s2, 0.55, cy, 0.09, 1.12, BLUE, rounded=False)
        _add_label_value(s2, 0.72, cy + 0.08, 7.9, 0.98, title_txt, desc_txt, font_size=10.5)
        cy += 1.22

    # Right Column (Best Results Card)
    _add_rect(s2, 9.0, 1.15, 3.78, 6.0, WHITE, BLUE)
    _add_rect(s2, 9.0, 1.15, 3.78, 0.65, BLUE, rounded=False)
    _add_text(s2, 9.15, 1.22, 3.48, 0.5, "BEST RESULTS", 16, True, WHITE, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)

    _add_rect(s2, 9.22, 1.95, 3.34, 0.85, EMERALD_SOFT, EMERALD)
    _add_text(s2, 9.3, 2.02, 3.18, 0.3, "Best Model: 9-Ch ViT (From Scratch)", 11, True, EMERALD, PP_ALIGN.CENTER)
    _add_text(s2, 9.3, 2.34, 3.18, 0.4, "83.64% Test Accuracy", 18, True, NAVY, PP_ALIGN.CENTER)

    kpis = [
        ("0.6264", "Macro F1 Score (Built-up 0.860 / Agri 0.898)"),
        ("7.26 MB", "Checkpoint Size (1.81M Parameters)"),
        ("534.86 km²", "2026 Built-up Area (31.57% of Lahore)"),
        ("26.76 km²", "Newly Built-up 2018→2026 (SW: 14.90 km²)"),
    ]
    ky = 2.98
    for big, sub in kpis:
        _add_rect(s2, 9.22, ky, 3.34, 0.92, BG_LIGHT, BORDER)
        _add_text(s2, 9.32, ky + 0.06, 3.14, 0.42, big, 17, True, BLUE, PP_ALIGN.CENTER)
        _add_text(s2, 9.32, ky + 0.48, 3.14, 0.36, sub, 9.5, False, SLATE, PP_ALIGN.CENTER)
        ky += 1.04

    # ================= SLIDE 3: REFLECTIONS & INSIGHTS =================
    s3 = prs.slides.add_slide(blank)
    _add_rect(s3, 0, 0, 13.333, 7.5, BG_LIGHT, rounded=False)
    _add_rect(s3, 0, 0, 13.333, 0.12, EMERALD, rounded=False)

    _add_text(s3, 0.55, 0.3, 9.0, 0.45, "REFLECTIONS & INSIGHTS", 22, True, NAVY)

    # Course Feedback Banner
    _add_rect(s3, 0.55, 0.88, 12.23, 1.15, BLUE_SOFT, BLUE)
    _add_text(s3, 0.78, 0.98, 3.0, 0.3, "Course Feedback", 13, True, BLUE)
    _add_text(
        s3, 0.78, 1.3, 11.8, 0.65,
        "Overall, the Machine Learning Fundamentals (MLF) course gave me a solid foundation in core ML principles and built my confidence to design and evaluate a complete end-to-end project. Jazak Allah Khair.",
        12.5, False, NAVY,
    )

    cols_data = [
        (
            "What I Learned",
            BLUE,
            BLUE_SOFT,
            [
                "1. Preparing clean datasets, engineering meaningful features, and handling noisy labels and class imbalance.",
                "2. Using proper train/validation/test splits to prevent data leakage, control overfitting, and tune hyperparameters.",
                "3. Evaluating classifiers fairly using accuracy, precision, recall, Macro F1-score, and confusion matrices.",
            ],
        ),
        (
            "Strengths of Course",
            EMERALD,
            EMERALD_SOFT,
            [
                "1. Clear, structured coverage of Machine Learning Fundamentals bridging core theory with real problem solving.",
                "2. Strong emphasis on data quality, unbiased validation splits, and interpreting evaluation metrics correctly.",
                "3. Continuous encouragement and constructive guidance from our respected instructor, Dr. Rao Muhammad Adeel Nawab.",
            ],
        ),
        (
            "Humble Suggestions for Improvement",
            AMBER,
            AMBER_SOFT,
            [
                "1. Share anonymized top MLF semester projects from past batches as reference benchmarks.",
                "2. Include one brief orientation session on moving from core MLF concepts to end-to-end project implementation.",
                "3. Hold a short mid-project progress review to verify dataset framing and baseline metrics early.",
            ],
        ),
    ]

    cx = 0.55
    for col_title, accent, soft_bg, bullets in cols_data:
        _add_rect(s3, cx, 2.3, 3.9, 4.7, WHITE, BORDER)
        _add_rect(s3, cx, 2.3, 3.9, 0.58, soft_bg, accent)
        _add_text(s3, cx + 0.15, 2.35, 3.6, 0.48, col_title, 13, True, accent, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)

        by = 3.08
        for b in bullets:
            _add_rect(s3, cx + 0.18, by, 3.54, 1.15, BG_LIGHT, BORDER)
            _add_text(s3, cx + 0.28, by + 0.1, 3.34, 0.98, b, 10.8, False, NAVY)
            by += 1.28
        cx += 4.16

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    return out_path


def build_pdf(out_path: Path) -> Path:
    """Create matching 3-page 16:9 landscape PDF version of the slides."""
    W, H = 13.333 * inch, 7.5 * inch
    c = canvas.Canvas(str(out_path), pagesize=(W, H))

    def _bg():
        c.setFillColor(rl_colors.HexColor("#F8FAFC"))
        c.rect(0, 0, W, H, fill=1, stroke=0)

    def _draw_wrapped(x, y_top, max_w, text, font="Helvetica", size=10.5, color="#0F172A", leading=14):
        c.setFont(font, size)
        c.setFillColor(rl_colors.HexColor(color))
        words = text.split()
        lines, cur = [], ""
        for w in words:
            cand = (cur + " " + w).strip()
            if c.stringWidth(cand, font, size) <= max_w:
                cur = cand
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        y = y_top
        for ln in lines:
            c.drawString(x, y, ln)
            y -= leading
        return y

    # Page 1
    _bg()
    c.setFillColor(rl_colors.HexColor("#1D4ED8"))
    c.rect(0, H - 0.14 * inch, W, 0.14 * inch, fill=1, stroke=0)
    c.setFillColor(rl_colors.HexColor("#EFF6FF"))
    c.setStrokeColor(rl_colors.HexColor("#1D4ED8"))
    c.roundRect(5.75 * inch, H - 1.27 * inch, 1.83 * inch, 0.42 * inch, 6, fill=1, stroke=1)
    c.setFont("Helvetica-Bold", 10.5)
    c.setFillColor(rl_colors.HexColor("#1D4ED8"))
    c.drawCentredString(W / 2, H - 1.1 * inch, "SEMESTER PROJECT")

    c.setFont("Helvetica-Bold", 30)
    c.setFillColor(rl_colors.HexColor("#0F172A"))
    c.drawCentredString(W / 2, H - 2.0 * inch, "LandWatch AI: Urban Expansion Monitoring Platform")
    _draw_wrapped(
        1.6 * inch, H - 2.65 * inch, 10.1 * inch,
        "An end-to-end geospatial AI platform monitoring urban growth and land-cover transitions across Lahore District (2018-2026) using Sentinel-2 imagery, a Vision Transformer trained from scratch, and cloud deployment.",
        size=13.5, color="#475569", leading=19,
    )

    c.setFillColor(rl_colors.white)
    c.setStrokeColor(rl_colors.HexColor("#CBD5E1"))
    c.roundRect(2.35 * inch, 1.1 * inch, 8.63 * inch, 2.55 * inch, 8, fill=1, stroke=1)
    c.setFillColor(rl_colors.HexColor("#059669"))
    c.rect(2.35 * inch, 1.1 * inch, 0.12 * inch, 2.55 * inch, fill=1, stroke=0)

    rows = [
        ("Presented by:", "Muhammad Hassan Jamil"),
        ("Instructor:", "Dr. Rao Muhammad Adeel Nawab"),
        ("Department:", "Department of Computer Science, COMSATS University Islamabad, Lahore Campus"),
        ("Tech Stack:", "PyTorch | Hugging Face ViT | FastAPI | GEE & ESA WorldCover | Streamlit"),
    ]
    ry = 3.25 * inch
    for k, v in rows:
        c.setFont("Helvetica-Bold", 12)
        c.setFillColor(rl_colors.HexColor("#1D4ED8"))
        c.drawString(2.7 * inch, ry, k)
        c.setFont("Helvetica", 12)
        c.setFillColor(rl_colors.HexColor("#0F172A"))
        c.drawString(4.0 * inch, ry, v)
        ry -= 0.52 * inch
    c.showPage()

    # Page 2
    _bg()
    c.setFillColor(rl_colors.HexColor("#1D4ED8"))
    c.rect(0, H - 0.12 * inch, W, 0.12 * inch, fill=1, stroke=0)
    c.setFont("Helvetica-Bold", 21)
    c.drawString(0.55 * inch, H - 0.62 * inch, "TECHNICAL SPECIFICATION")
    c.setFont("Helvetica", 12)
    c.setFillColor(rl_colors.HexColor("#475569"))
    c.drawString(0.55 * inch, H - 0.92 * inch, "LandWatch AI - Lahore District Urban Expansion & Land-Cover System")

    specs = [
        ("Dataset & Study Area:", "Sentinel-2 L2A (COPERNICUS/S2_SR_HARMONIZED, Oct-Nov 2018-2026) over Lahore District (1,675.57 km2, EPSG:4326/32643) + ESA WorldCover 10m (2021) weak labels; 16x16 tiles (320m); 5 classes; spatial test set = 4,914 samples."),
        ("Input & Output:", "Input: (9, 16, 16) tensor - 6 Sentinel-2 bands (B2, B3, B4, B8, B11, B12) + 3 rescaled indices (NDVI, NDBI, MNDWI) in [0, 1]. Output: 5-class probabilities, confidence raster, 5x5 transition matrix (km2), & PDF report."),
        ("Algorithm & Comparison:", "ViTForImageClassification trained FROM SCRATCH (1.81M params, patch=4, dim=192, 4 layers, 3 heads): (1) 6-ch 64x64 spectral rules (139 tiles, 0 Water), (2) 6-ch 16x16 WorldCover (74.07% Acc / 0.5469 F1), (3) Best 9-ch 16x16 + Purity + TTA (83.64% Acc / 0.6264 F1)."),
        ("Training Regime:", "AdamW (lr=5e-4, wd=0.01), 5-epoch linear warmup + cosine decay, label_smoothing=0.05, inverse-sqrt class weights (max=3.5), flips + 90-deg rotations, batch=64, AMP (Colab T4), early stopping (patience=10, best epoch 19/29), train purity >= 0.68."),
        ("Evaluation & Measures:", "Spatial-block train/val/test split (no tile leakage); Accuracy (83.64%), Macro Precision (64.52%), Macro Recall (61.57%), Macro F1 (62.64%), Confusion Matrix, & Confidence-thresholded (>=0.55) Change Detection."),
    ]
    cy_top = H - 1.15 * inch
    for k, v in specs:
        box_h = 1.12 * inch
        c.setFillColor(rl_colors.white)
        c.setStrokeColor(rl_colors.HexColor("#CBD5E1"))
        c.roundRect(0.55 * inch, cy_top - box_h, 8.2 * inch, box_h, 6, fill=1, stroke=1)
        c.setFillColor(rl_colors.HexColor("#1D4ED8"))
        c.rect(0.55 * inch, cy_top - box_h, 0.08 * inch, box_h, fill=1, stroke=0)
        _draw_wrapped(0.75 * inch, cy_top - 0.24 * inch, 7.8 * inch, f"{k} {v}", font="Helvetica", size=9.8, leading=13.5)
        cy_top -= 1.22 * inch

    # Right KPI Panel
    c.setFillColor(rl_colors.white)
    c.setStrokeColor(rl_colors.HexColor("#1D4ED8"))
    c.roundRect(9.0 * inch, 0.35 * inch, 3.78 * inch, 6.0 * inch, 8, fill=1, stroke=1)
    c.setFillColor(rl_colors.HexColor("#1D4ED8"))
    c.rect(9.0 * inch, 5.7 * inch, 3.78 * inch, 0.65 * inch, fill=1, stroke=0)
    c.setFont("Helvetica-Bold", 15)
    c.setFillColor(rl_colors.white)
    c.drawCentredString(10.89 * inch, 5.95 * inch, "BEST RESULTS")

    c.setFillColor(rl_colors.HexColor("#ECFDF5"))
    c.setStrokeColor(rl_colors.HexColor("#059669"))
    c.roundRect(9.22 * inch, 4.7 * inch, 3.34 * inch, 0.85 * inch, 6, fill=1, stroke=1)
    c.setFont("Helvetica-Bold", 10.5)
    c.setFillColor(rl_colors.HexColor("#059669"))
    c.drawCentredString(10.89 * inch, 5.26 * inch, "Best Model: 9-Ch ViT (From Scratch)")
    c.setFont("Helvetica-Bold", 17)
    c.setFillColor(rl_colors.HexColor("#0F172A"))
    c.drawCentredString(10.89 * inch, 4.88 * inch, "83.64% Test Accuracy")

    kpis = [
        ("0.6264", "Macro F1 (Built-up 0.860 / Agri 0.898)"),
        ("7.26 MB", "Checkpoint Size (1.81M Parameters)"),
        ("534.86 km2", "2026 Built-up (31.57% of Lahore)"),
        ("26.76 km2", "Newly Built-up 2018-2026 (SW: 14.90 km2)"),
    ]
    ky = 3.55 * inch
    for big, sub in kpis:
        c.setFillColor(rl_colors.HexColor("#F8FAFC"))
        c.setStrokeColor(rl_colors.HexColor("#CBD5E1"))
        c.roundRect(9.22 * inch, ky, 3.34 * inch, 0.92 * inch, 6, fill=1, stroke=1)
        c.setFont("Helvetica-Bold", 16)
        c.setFillColor(rl_colors.HexColor("#1D4ED8"))
        c.drawCentredString(10.89 * inch, ky + 0.52 * inch, big)
        c.setFont("Helvetica", 9)
        c.setFillColor(rl_colors.HexColor("#475569"))
        c.drawCentredString(10.89 * inch, ky + 0.2 * inch, sub)
        ky -= 1.04 * inch
    c.showPage()

    # Page 3
    _bg()
    c.setFillColor(rl_colors.HexColor("#059669"))
    c.rect(0, H - 0.12 * inch, W, 0.12 * inch, fill=1, stroke=0)
    c.setFont("Helvetica-Bold", 21)
    c.setFillColor(rl_colors.HexColor("#0F172A"))
    c.drawString(0.55 * inch, H - 0.62 * inch, "REFLECTIONS & INSIGHTS")

    c.setFillColor(rl_colors.HexColor("#EFF6FF"))
    c.setStrokeColor(rl_colors.HexColor("#1D4ED8"))
    c.roundRect(0.55 * inch, H - 2.03 * inch, 12.23 * inch, 1.15 * inch, 6, fill=1, stroke=1)
    c.setFont("Helvetica-Bold", 12)
    c.setFillColor(rl_colors.HexColor("#1D4ED8"))
    c.drawString(0.78 * inch, H - 1.2 * inch, "Course Feedback")
    _draw_wrapped(
        0.78 * inch, H - 1.48 * inch, 11.7 * inch,
        "Overall, the Machine Learning Fundamentals (MLF) course gave me a solid foundation in core ML principles and built my confidence to design and evaluate a complete end-to-end project. Jazak Allah Khair.",
        size=11.5, color="#0F172A", leading=16,
    )

    cols = [
        ("What I Learned", "#1D4ED8", "#EFF6FF", [
            "1. Preparing clean datasets, engineering meaningful features, and handling noisy labels and class imbalance.",
            "2. Using proper train/validation/test splits to prevent data leakage, control overfitting, and tune hyperparameters.",
            "3. Evaluating classifiers fairly using accuracy, precision, recall, Macro F1-score, and confusion matrices.",
        ]),
        ("Strengths of Course", "#059669", "#ECFDF5", [
            "1. Clear, structured coverage of Machine Learning Fundamentals bridging core theory with real problem solving.",
            "2. Strong emphasis on data quality, unbiased validation splits, and interpreting evaluation metrics correctly.",
            "3. Continuous encouragement and constructive guidance from our respected instructor, Dr. Rao Muhammad Adeel Nawab.",
        ]),
        ("Humble Suggestions for Improvement", "#B45309", "#FFFBEB", [
            "1. Share anonymized top MLF semester projects from past batches as reference benchmarks.",
            "2. Include one brief orientation session on moving from core MLF concepts to end-to-end project implementation.",
            "3. Hold a short mid-project progress review to verify dataset framing and baseline metrics early.",
        ]),
    ]
    cx = 0.55 * inch
    for title, col_hex, soft_hex, items in cols:
        c.setFillColor(rl_colors.white)
        c.setStrokeColor(rl_colors.HexColor("#CBD5E1"))
        c.roundRect(cx, 0.5 * inch, 3.9 * inch, 4.7 * inch, 6, fill=1, stroke=1)
        c.setFillColor(rl_colors.HexColor(soft_hex))
        c.setStrokeColor(rl_colors.HexColor(col_hex))
        c.roundRect(cx, 4.62 * inch, 3.9 * inch, 0.58 * inch, 6, fill=1, stroke=1)
        c.setFont("Helvetica-Bold", 11.5)
        c.setFillColor(rl_colors.HexColor(col_hex))
        c.drawCentredString(cx + 1.95 * inch, 4.85 * inch, title)

        by = 3.3 * inch
        for it in items:
            c.setFillColor(rl_colors.HexColor("#F8FAFC"))
            c.setStrokeColor(rl_colors.HexColor("#CBD5E1"))
            c.roundRect(cx + 0.18 * inch, by, 3.54 * inch, 1.15 * inch, 6, fill=1, stroke=1)
            _draw_wrapped(cx + 0.28 * inch, by + 0.9 * inch, 3.34 * inch, it, size=10, leading=14)
            by -= 1.28 * inch
        cx += 4.16 * inch

    c.showPage()
    c.save()
    return out_path


if __name__ == "__main__":
    pptx_p = build_pptx(Path("reports/LandWatch_AI_Presentation.pptx"))
    pdf_p = build_pdf(Path("reports/LandWatch_AI_Presentation.pdf"))
    print("Generated:", pptx_p, pdf_p)
