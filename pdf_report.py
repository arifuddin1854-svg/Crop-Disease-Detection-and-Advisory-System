"""
PDF Advisory Report Generator using ReportLab with Unicode font support.

Creates a clean, farmer-friendly printable PDF containing:
- Scan metadata, crop & disease diagnosis, confidence score & leaf severity %
- Uploaded leaf image & Grad-CAM heatmap side-by-side
- Localized action summary & weather spray timing (when provided)
- Symptoms, causes, crop impact, treatments, pesticides, natural remedies,
  preventive measures, and watering/crop-care tips
"""

import io
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from translations import get_translations, localize_advisory

_REGISTERED_FONT_PAIR: Optional[Tuple[str, str]] = None


def _get_unicode_fonts() -> Tuple[str, str]:
    """Register Unicode TTF fonts (supporting Latin, Devanagari, Telugu) with safe fallback."""
    global _REGISTERED_FONT_PAIR
    if _REGISTERED_FONT_PAIR is not None:
        return _REGISTERED_FONT_PAIR

    candidates = [
        ("C:/Windows/Fonts/Nirmala.ttc", "C:/Windows/Fonts/NirmalaB.ttf"),
        ("C:/Windows/Fonts/Nirmala.ttc", "C:/Windows/Fonts/Nirmala.ttc"),
        ("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf", "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ]
    for reg_path, bold_path in candidates:
        if Path(reg_path).exists():
            try:
                if reg_path.lower().endswith(".ttc"):
                    pdfmetrics.registerFont(TTFont("CropUnicode", reg_path, subfontIndex=0))
                    bold_name = "CropUnicodeBold"
                    if Path(bold_path).exists() and bold_path.lower().endswith(".ttc"):
                        pdfmetrics.registerFont(TTFont(bold_name, bold_path, subfontIndex=1))
                    elif Path(bold_path).exists():
                        pdfmetrics.registerFont(TTFont(bold_name, bold_path))
                    else:
                        bold_name = "CropUnicode"
                else:
                    pdfmetrics.registerFont(TTFont("CropUnicode", reg_path))
                    bold_name = "CropUnicodeBold" if Path(bold_path).exists() else "CropUnicode"
                    if Path(bold_path).exists():
                        pdfmetrics.registerFont(TTFont(bold_name, bold_path))
                _REGISTERED_FONT_PAIR = ("CropUnicode", bold_name)
                return _REGISTERED_FONT_PAIR
            except Exception:
                continue

    _REGISTERED_FONT_PAIR = ("Helvetica", "Helvetica-Bold")
    return _REGISTERED_FONT_PAIR


def build_advisory_pdf(
    scan: Dict[str, Any],
    advisory: Dict[str, Any],
    leaf_image_path: Optional[Path] = None,
    gradcam_image_path: Optional[Path] = None,
    lang: str = "en",
) -> bytes:
    """Generate a formatted Unicode PDF advisory report and return raw PDF bytes."""
    font_reg, font_bold = _get_unicode_fonts()
    t = get_translations(lang)
    loc_adv = localize_advisory(advisory, lang)

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=0.55 * inch,
        leftMargin=0.55 * inch,
        topMargin=0.5 * inch,
        bottomMargin=0.5 * inch,
        title=f"CropGuard AI - {loc_adv['disease_name']}",
    )

    styles = getSampleStyleSheet()
    agri_green = colors.HexColor("#15803d")
    agri_dark = colors.HexColor("#14532d")
    agri_mint = colors.HexColor("#dcfce7")

    title_style = ParagraphStyle(
        "AgriTitle",
        parent=styles["Heading1"],
        fontName=font_bold,
        fontSize=16.5,
        textColor=agri_dark,
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "AgriSub",
        parent=styles["Normal"],
        fontName=font_reg,
        fontSize=9,
        textColor=colors.HexColor("#4b5563"),
        spaceAfter=10,
    )
    section_style = ParagraphStyle(
        "AgriSection",
        parent=styles["Heading2"],
        fontName=font_bold,
        fontSize=11.5,
        textColor=agri_green,
        spaceBefore=9,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "AgriBody",
        parent=styles["Normal"],
        fontName=font_reg,
        fontSize=9.3,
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
    story.append(Paragraph(f"CropGuard AI — {t['result_heading']}", title_style))
    story.append(
        Paragraph(
            f"Scan #{scan.get('id', 'N/A')} • {scan.get('created_at', '')}",
            subtitle_style,
        )
    )

    status_label = (
        loc_adv["localized_severity"]
        if loc_adv["is_healthy"]
        else loc_adv["localized_severity"]
    )
    if scan.get("is_uncertain"):
        status_label += " (Uncertain / Low Confidence)"

    image_meta = scan.get("image_meta") or {}
    infected_pct = image_meta.get("infected_pct", "N/A")
    severity_stage = image_meta.get("severity_stage", "N/A")
    area_text = f"{infected_pct}% ({severity_stage})" if infected_pct != "N/A" else "N/A"

    summary_rows = [
        ["Crop", loc_adv["localized_crop"], t["confidence_label"], f"{scan['confidence']}%"],
        ["Condition", loc_adv["disease_name"], "Severity / Status", status_label],
        ["Pathogen", loc_adv["pathogen"], "Symptomatic Area", area_text],
    ]
    summary_table = Table(
        summary_rows, colWidths=[1.15 * inch, 2.45 * inch, 1.3 * inch, 2.1 * inch]
    )
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), agri_mint),
                ("BACKGROUND", (2, 0), (2, -1), agri_mint),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#1f2937")),
                ("FONTNAME", (0, 0), (-1, -1), font_reg),
                ("FONTNAME", (0, 0), (0, -1), font_bold),
                ("FONTNAME", (2, 0), (2, -1), font_bold),
                ("FONTSIZE", (0, 0), (-1, -1), 8.8),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#bbf7d0")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("PADDING", (0, 0), (-1, -1), 5.5),
            ]
        )
    )
    story.append(summary_table)
    story.append(Spacer(1, 10))

    img_cells = []
    cap_cells = []
    if leaf_image_path and leaf_image_path.exists():
        img_cells.append(RLImage(str(leaf_image_path), width=2.4 * inch, height=2.0 * inch, kind="proportional"))
        cap_cells.append(Paragraph(t["uploaded_img"], body_style))
    if gradcam_image_path and gradcam_image_path.exists():
        img_cells.append(RLImage(str(gradcam_image_path), width=2.4 * inch, height=2.0 * inch, kind="proportional"))
        cap_cells.append(Paragraph(t["gradcam_img"], body_style))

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

    if loc_adv.get("localized_action_note"):
        story.append(Paragraph(loc_adv["localized_action_note"], body_style))
        story.append(Spacer(1, 6))

    if scan.get("is_uncertain"):
        story.append(
            Paragraph(
                "Reliability Notice: Confidence is below 60% or the image may not show a clear supported leaf. "
                "Please retake a clear close-up leaf photo or consult an agricultural extension officer before spraying.",
                body_style,
            )
        )
        story.append(Spacer(1, 6))

    story.append(Paragraph(loc_adv["summary"], body_style))

    def add_bullet_section(heading: str, items: list) -> None:
        story.append(Paragraph(heading, section_style))
        for item in items:
            story.append(Paragraph(f"• {item}", bullet_style))

    add_bullet_section(t["sec_symptoms"], loc_adv["symptoms"])
    add_bullet_section(t["sec_causes"], loc_adv["causes"])

    story.append(Paragraph(t["sec_effect"], section_style))
    story.append(Paragraph(loc_adv["effect_on_crop"], body_style))

    add_bullet_section(t["sec_treatments"], loc_adv["treatments"])
    add_bullet_section(t["sec_pesticides"], loc_adv["pesticides"])
    add_bullet_section(t["sec_natural"], loc_adv["natural_remedies"])
    add_bullet_section(t["sec_preventive"], loc_adv["preventive_measures"])
    add_bullet_section(t["sec_watering"], loc_adv["watering_and_care"])

    story.append(Spacer(1, 10))
    story.append(
        Paragraph(
            "Disclaimer: Always follow local agricultural extension advice, pesticide label dosages, "
            "protective gear guidelines, and pre-harvest safety intervals.",
            subtitle_style,
        )
    )

    doc.build(story)
    return buffer.getvalue()
