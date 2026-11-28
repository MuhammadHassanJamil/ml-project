"""PDF Report generation service using ReportLab."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def generate_urban_expansion_pdf(
    output_path: str | Path,
    study_area_name: str,
    year_t1: int,
    year_t2: int,
    satellite_sources: list[dict[str, Any]],
    change_summary: Optional[dict[str, Any]],
    model_eval: Optional[dict[str, Any]],
) -> Path:
    """Generate a scientific PDF report for LandWatch AI."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(str(out), pagesize=A4, rightMargin=1.8 * cm, leftMargin=1.8 * cm)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "LandWatchTitle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=10,
    )
    h2_style = ParagraphStyle(
        "LandWatchH2",
        parent=styles["Heading2"],
        fontSize=13,
        textColor=colors.HexColor("#1E3A8A"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body = styles["BodyText"]

    elements: list[Any] = []
    elements.append(Paragraph(f"LandWatch AI — Urban Expansion Report", title_style))
    elements.append(
        Paragraph(
            f"<b>Study Area:</b> {study_area_name} | <b>Comparison Period:</b> {year_t1} to {year_t2} | "
            f"<b>Generated:</b> {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
            body,
        )
    )
    elements.append(Spacer(1, 10))

    # 1. Satellite Data Sources
    elements.append(Paragraph("1. Satellite Data Sources", h2_style))
    if satellite_sources:
        sat_rows = [["Year", "Sensor / Collection", "Scenes", "Missing %"]]
        for s in satellite_sources:
            sat_rows.append(
                [
                    str(s.get("year", "")),
                    str(s.get("collection", s.get("sensor", ""))),
                    str(s.get("scene_count", 0)),
                    f"{s.get('missing_percent', 0)}%",
                ]
            )
        t = Table(sat_rows, hAlign="LEFT")
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                ]
            )
        )
        elements.append(t)
    else:
        elements.append(Paragraph("No satellite composites registered for the selected period.", body))

    # 2. Urban Expansion Summary
    elements.append(Paragraph("2. Statistical Summary & Urban Expansion", h2_style))
    if change_summary:
        summary_rows = [
            ["Metric", "Value"],
            ["Total Monitored Area", f"{change_summary.get('total_monitored_km2', 0)} km²"],
            ["Existing Built-up (Both Years)", f"{change_summary.get('existing_built_up_km2', 0)} km²"],
            ["Newly Built-up Area", f"{change_summary.get('newly_built_up_km2', 0)} km²"],
            ["Urban Growth Percentage", f"{change_summary.get('urban_growth_percentage', 'N/A')}%"],
            ["Built-up % of District", f"{change_summary.get('built_up_percentage_of_district', 0)}%"],
            ["Agricultural Net Change", f"{change_summary.get('agricultural_net_change_km2', 0)} km²"],
            ["Vegetation Net Change", f"{change_summary.get('vegetation_net_change_km2', 0)} km²"],
            ["Water Net Change", f"{change_summary.get('water_net_change_km2', 0)} km²"],
            ["Uncertain Area (Below Threshold)", f"{change_summary.get('uncertain_area_km2', 0)} km²"],
        ]
        st = Table(summary_rows, hAlign="LEFT")
        st.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F766E")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                ]
            )
        )
        elements.append(st)

        # 3. Transition Matrix
        tm = change_summary.get("transition_matrix_km2")
        labels = change_summary.get("class_labels", [])
        if tm and labels:
            elements.append(Paragraph("3. Land-Cover Transition Matrix (km²)", h2_style))
            tm_rows = [[f"{year_t1} \\ {year_t2}"] + labels]
            for lbl, row_vals in zip(labels, tm):
                tm_rows.append([lbl] + [str(v) for v in row_vals])
            tmt = Table(tm_rows, hAlign="LEFT")
            tmt.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                        ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ]
                )
            )
            elements.append(tmt)
    else:
        elements.append(
            Paragraph(
                "No change-detection run found for these years. Run change detection first to populate statistics.",
                body,
            )
        )

    # 4. Model Performance
    elements.append(Paragraph("4. Model Performance (Vision Transformer From Scratch)", h2_style))
    if model_eval:
        elements.append(
            Paragraph(
                f"Dataset: {model_eval.get('dataset_name')} | "
                f"Accuracy: {model_eval.get('accuracy')} | "
                f"Macro Precision: {model_eval.get('macro_precision')} | "
                f"Macro Recall: {model_eval.get('macro_recall')} | "
                f"Macro F1: {model_eval.get('macro_f1')}",
                body,
            )
        )
    else:
        elements.append(Paragraph("No evaluated ViT model checkpoint recorded yet.", body))

    # 5. Methodology & Limitations
    elements.append(Paragraph("5. Methodology, Uncertainty & Limitations", h2_style))
    elements.append(
        Paragraph(
            "Classifications are generated by a Vision Transformer (ViTForImageClassification) trained from "
            "scratch on Sentinel-2 Surface Reflectance bands (B2, B3, B4, B8, B11, B12). B11 and B12 have native "
            "20m resolution and resampling to 10m does not add spatial detail. Pixels below the confidence threshold "
            "are assigned to an explicit Uncertain category and excluded from confirmed urban expansion totals. "
            "Satellite-derived land-cover transitions do not indicate legal authorization or zoning status.",
            body,
        )
    )

    doc.build(elements)
    return out
