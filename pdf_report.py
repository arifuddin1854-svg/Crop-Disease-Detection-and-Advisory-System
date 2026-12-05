"""
PDF Advisory Report Generator using ReportLab.

Creates a clean, farmer-friendly printable PDF containing:
- Scan metadata, crop & disease diagnosis, and confidence score
- Uploaded leaf image & Grad-CAM heatmap side-by-side
- Symptoms, causes, crop impact, treatments, pesticides, natural remedies,
  preventive measures, and watering/crop-care tips
"""

import io
from pathlib import Path
from typing import Any, Dict, Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def build_advisory_pdf(
    scan: Dict[str, Any],
    advisory: Dict[str, Any],
    leaf_image_path: Optional[Path] = None,
    gradcam_image_path: Optional[Path] = None,
) -> bytes:
    """Generate a formatted PDF advisory report and return raw PDF bytes."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=0.6 * inch,
        leftMargin=0.6 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title=f"CropGuard AI - {advisory['disease_name']}",
    )

    styles = getSampleStyleSheet()
    agri_green = colors.HexColor("#15803d")
    agri_dark = colors.HexColor("#14532d")
    agri_mint = colors.HexColor("#dcfce7")

    title_style = ParagraphStyle(
        "AgriTitle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=agri_dark,
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "AgriSub",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#4b5563"),
        spaceAfter=12,
    )
    section_style = ParagraphStyle(
        "AgriSection",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=agri_green,
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "AgriBody",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor("#1f2937"),
    )
    bullet_style = ParagraphStyle(
        "AgriBullet",
        parent=body_style,
        leftIndent=12,
        spaceAfter=3,
    )

    story = []
    story.append(Paragraph("CropGuard AI — Crop Disease Advisory Report", title_style))
    story.append(
        Paragraph(
            f"Generated from scan #{scan.get('id', 'N/A')} • Date: {scan.get('created_at', '')}",
            subtitle_style,
        )
    )

    # Summary Table
    status_label = "Healthy" if advisory["is_healthy"] else advisory["severity"]
    if scan.get("is_uncertain"):
        status_label += " (Uncertain / Low Confidence)"

    summary_rows = [
        ["Crop", advisory["crop"], "Confidence", f"{scan['confidence']}%"],
        ["Detected Condition", advisory["disease_name"], "Severity / Status", status_label],
        ["Pathogen / Agent", advisory["pathogen"], "Source File", scan.get("source_name", "")],
    ]
    summary_table = Table(summary_rows, colWidths=[1.35 * inch, 2.25 * inch, 1.3 * inch, 2.1 * inch])
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), agri_mint),
                ("BACKGROUND", (2, 0), (2, -1), agri_mint),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#1f2937")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#bbf7d0")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(summary_table)
    story.append(Spacer(1, 10))

    # Images row (Leaf + Grad-CAM if available)
    img_cells = []
    cap_cells = []
    if leaf_image_path and leaf_image_path.exists():
        img_cells.append(RLImage(str(leaf_image_path), width=2.4 * inch, height=2.0 * inch, kind="proportional"))
        cap_cells.append(Paragraph("<b>Uploaded Leaf Image</b>", body_style))
    if gradcam_image_path and gradcam_image_path.exists():
        img_cells.append(RLImage(str(gradcam_image_path), width=2.4 * inch, height=2.0 * inch, kind="proportional"))
        cap_cells.append(Paragraph("<b>AI Focus Heatmap (Grad-CAM)</b>", body_style))

    if img_cells:
        img_table = Table([img_cells, cap_cells], colWidths=[3.4 * inch] * len(img_cells))
        img_table.setStyle(
            TableStyle(
                [
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("BOTTOMPADDING", (0, 0), (-1, 0), 4),
                ]
            )
        )
        story.append(img_table)
        story.append(Spacer(1, 8))

    if scan.get("is_uncertain"):
        story.append(
            Paragraph(
                "<b>Reliability Notice:</b> Confidence is below 60% or the image may not show a clear supported leaf. "
                "Please retake a clear close-up leaf photo or consult an agricultural extension officer before spraying.",
                body_style,
            )
        )
        story.append(Spacer(1, 6))

    story.append(Paragraph("Summary", section_style))
    story.append(Paragraph(advisory["summary"], body_style))

    def add_bullet_section(heading: str, items: list) -> None:
        story.append(Paragraph(heading, section_style))
        for item in items:
            story.append(Paragraph(f"• {item}", bullet_style))

    add_bullet_section("Visible Symptoms", advisory["symptoms"])
    add_bullet_section("Causes & Spread", advisory["causes"])

    story.append(Paragraph("Effect on the Crop", section_style))
    story.append(Paragraph(advisory["effect_on_crop"], body_style))

    add_bullet_section("Treatment Methods", advisory["treatments"])
    add_bullet_section("Recommended Pesticides / Fungicides", advisory["pesticides"])
    add_bullet_section("Natural & Organic Remedies", advisory["natural_remedies"])
    add_bullet_section("Preventive Measures", advisory["preventive_measures"])
    add_bullet_section("Watering & Crop Care", advisory["watering_and_care"])

    story.append(Spacer(1, 10))
    story.append(
        Paragraph(
            "<i>Disclaimer: Always follow local agricultural extension advice, pesticide label dosages, "
            "protective gear guidelines, and pre-harvest safety intervals.</i>",
            subtitle_style,
        )
    )

    doc.build(story)
    return buffer.getvalue()
