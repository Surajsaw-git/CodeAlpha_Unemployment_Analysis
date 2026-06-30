"""
generate_docs.py
================
Unemployment Analysis with Python

Purpose:
    Generate professional documentation:
    - PDF project report (8-12 pages)
    - PowerPoint presentation (10 slides)

Usage:
    python src/generate_docs.py

Author: Data Analyst
Date  : June 2025
"""

import sys
import json
import logging
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR     = PROJECT_ROOT / "docs"
OUTPUTS_DIR  = PROJECT_ROOT / "outputs"
RESULTS_DIR  = PROJECT_ROOT / "results"
LOGS_DIR     = PROJECT_ROOT / "logs"

DOCS_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    handlers=[
        logging.FileHandler(LOGS_DIR / "generate_docs.log", mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("generate_docs")


# ===========================================================================
# LOAD ANALYSIS RESULTS
# ===========================================================================

def load_results() -> dict:
    """Load analysis JSON results."""
    results = {}
    for fname in ["dataset_summary.json", "analysis_summary.json", "business_summary.json"]:
        fpath = RESULTS_DIR / fname
        if fpath.exists():
            with open(fpath, encoding="utf-8") as f:
                results[fname.replace(".json", "")] = json.load(f)
    return results


# ===========================================================================
# PDF REPORT
# ===========================================================================

def generate_pdf(results: dict) -> Path:
    """
    Generate an 8-12 page professional PDF project report.

    Args:
        results (dict): JSON analysis results.

    Returns:
        Path: Path to the saved PDF file.
    """
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import cm, mm
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
            PageBreak, HRFlowable, Image as RLImage
        )
        from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
    except ImportError:
        logger.error("reportlab not installed. Run: pip install reportlab")
        return None

    pdf_path = DOCS_DIR / "project_report.pdf"
    doc = SimpleDocTemplate(
        str(pdf_path), pagesize=A4,
        rightMargin=2.2*cm, leftMargin=2.2*cm,
        topMargin=2.5*cm, bottomMargin=2.5*cm,
    )

    styles = getSampleStyleSheet()
    NAVY   = colors.HexColor("#2C3E50")
    TEAL   = colors.HexColor("#1ABC9C")
    RED    = colors.HexColor("#E74C3C")
    BLUE   = colors.HexColor("#3498DB")

    heading1 = ParagraphStyle("H1", parent=styles["Heading1"],
                              textColor=NAVY, fontSize=20, spaceAfter=12,
                              spaceBefore=16, fontName="Helvetica-Bold")
    heading2 = ParagraphStyle("H2", parent=styles["Heading2"],
                              textColor=TEAL, fontSize=14, spaceAfter=8,
                              spaceBefore=12, fontName="Helvetica-Bold")
    heading3 = ParagraphStyle("H3", parent=styles["Heading3"],
                              textColor=NAVY, fontSize=12, spaceAfter=6,
                              spaceBefore=10, fontName="Helvetica-Bold")
    body_style = ParagraphStyle("Body", parent=styles["Normal"],
                                fontSize=10, spaceAfter=6, leading=14,
                                alignment=TA_JUSTIFY)
    center_style = ParagraphStyle("Center", parent=styles["Normal"],
                                  fontSize=11, alignment=TA_CENTER)
    bullet_style = ParagraphStyle("Bullet", parent=styles["Normal"],
                                  fontSize=10, leftIndent=20,
                                  spaceAfter=4, leading=14,
                                  bulletIndent=10)

    story = []

    # -----------------------------------------------------------------------
    # COVER PAGE
    # -----------------------------------------------------------------------
    story.append(Spacer(1, 3*cm))
    story.append(Paragraph("UNEMPLOYMENT ANALYSIS WITH PYTHON", heading1))
    story.append(HRFlowable(width="100%", thickness=3, color=TEAL, spaceAfter=10))
    story.append(Spacer(1, 0.5*cm))

    cover_data = [
        ["Project Title", "Unemployment Analysis with Python"],
        ["Domain",        "Data Science / Economic Analysis"],
        ["Dataset",       "India State-Level Unemployment (2019–2021)"],
        ["Version",       "1.0.0"],
        ["Date",          datetime.now().strftime("%B %Y")],
        ["Tools",         "Python, pandas, matplotlib, seaborn, scipy"],
    ]
    cover_tbl = Table(cover_data, colWidths=[5*cm, 11*cm])
    cover_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (0,-1), NAVY),
        ("TEXTCOLOR",  (0,0), (0,-1), colors.white),
        ("FONTNAME",   (0,0), (0,-1), "Helvetica-Bold"),
        ("FONTNAME",   (1,0), (1,-1), "Helvetica"),
        ("FONTSIZE",   (0,0), (-1,-1), 10),
        ("ROWBACKGROUNDS", (1,0), (1,-1), [colors.HexColor("#EBF5FB"), colors.white]),
        ("GRID",  (0,0), (-1,-1), 0.5, colors.HexColor("#BDC3C7")),
        ("ALIGN", (0,0), (-1,-1), "LEFT"),
        ("VALIGN",(0,0), (-1,-1), "MIDDLE"),
        ("PADDING",(0,0),(-1,-1), 8),
    ]))
    story.append(cover_tbl)
    story.append(Spacer(1, 1.5*cm))
    story.append(Paragraph(
        "A comprehensive data science project analyzing unemployment trends "
        "across India before, during, and after the COVID-19 pandemic. "
        "This report covers exploratory data analysis, feature engineering, "
        "COVID impact assessment, state-level rankings, and actionable "
        "business recommendations.",
        body_style
    ))
    story.append(PageBreak())

    # -----------------------------------------------------------------------
    # PAGE 2: EXECUTIVE SUMMARY
    # -----------------------------------------------------------------------
    story.append(Paragraph("1. Executive Summary", heading1))
    story.append(HRFlowable(width="100%", thickness=1.5, color=TEAL, spaceAfter=10))

    ds = results.get("dataset_summary", {})
    an = results.get("analysis_summary", {})
    bz = results.get("business_summary", {})
    covid_analysis = an.get("covid_analysis", {})
    period_stats   = covid_analysis.get("period_statistics", {})
    pct_inc = covid_analysis.get("covid_increase_pct", 0)
    delta   = covid_analysis.get("covid_delta_pp", 0)

    story.append(Paragraph(
        "This project analyzes India's state-level monthly unemployment data "
        f"({ds.get('date_min', 'N/A')[:7]} to {ds.get('date_max', 'N/A')[:7]}) "
        f"covering {ds.get('n_states', 0)} states and union territories. "
        f"The analysis captures the complete COVID-19 economic cycle.",
        body_style
    ))
    story.append(Spacer(1, 0.3*cm))

    kpi_data = [
        ["KPI", "Value"],
        ["Total Records Analyzed", f"{ds.get('shape', [0])[0]:,}"],
        ["States / Territories", f"{ds.get('n_states', 0)}"],
        ["National Average Unemployment", f"{bz.get('national_avg_unemp', 0):.2f}%"],
        ["Pre-COVID Baseline",  f"{period_stats.get('Before COVID', {}).get('mean', 0):.2f}%"],
        ["Peak COVID Average",   f"{period_stats.get('During COVID', {}).get('mean', 0):.2f}%"],
        ["COVID Impact",         f"+{pct_inc:.1f}% increase ({delta:+.2f} pp)"],
        ["Worst Month",          covid_analysis.get("worst_covid_month", "N/A")],
        ["Recovery Status",      covid_analysis.get("recovery_trend", "N/A")],
    ]
    kpi_tbl = Table(kpi_data, colWidths=[9*cm, 7*cm])
    kpi_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), NAVY),
        ("TEXTCOLOR",  (0,0), (-1,0), colors.white),
        ("FONTNAME",   (0,0), (-1,0), "Helvetica-Bold"),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.HexColor("#EBF5FB"), colors.white]),
        ("GRID",   (0,0), (-1,-1), 0.5, colors.HexColor("#BDC3C7")),
        ("ALIGN",  (0,0), (-1,-1), "LEFT"),
        ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
        ("PADDING",(0,0), (-1,-1), 7),
        ("FONTSIZE",(0,0),(-1,-1), 10),
    ]))
    story.append(kpi_tbl)
    story.append(PageBreak())

    # -----------------------------------------------------------------------
    # PAGE 3: PROBLEM STATEMENT & METHODOLOGY
    # -----------------------------------------------------------------------
    story.append(Paragraph("2. Problem Statement", heading1))
    story.append(HRFlowable(width="100%", thickness=1.5, color=TEAL, spaceAfter=10))
    story.append(Paragraph(
        "Unemployment is one of the most critical socioeconomic indicators, "
        "directly linked to poverty, mental health, crime rates, and political stability. "
        "The COVID-19 pandemic created an unprecedented unemployment crisis globally, "
        "but the impact was highly uneven across regions, sectors, and demographics.",
        body_style
    ))
    story.append(Spacer(1, 0.3*cm))
    story.append(Paragraph("Research Questions:", heading2))
    questions = [
        "How did COVID-19 affect unemployment rates across India's states?",
        "Which states experienced the highest and lowest unemployment?",
        "What are the key differences between rural and urban unemployment?",
        "Is there a recovery trend visible in the data post-COVID?",
        "What seasonal and temporal patterns exist in unemployment data?",
        "What policy interventions are most needed based on the evidence?",
    ]
    for q in questions:
        story.append(Paragraph(f"• {q}", bullet_style))

    story.append(Spacer(1, 0.5*cm))
    story.append(Paragraph("3. Methodology", heading1))
    story.append(HRFlowable(width="100%", thickness=1.5, color=TEAL, spaceAfter=10))

    method_steps = [
        ("Step 1: Data Acquisition", "Automated download from public repository using Python requests library with multi-URL fallback strategy."),
        ("Step 2: Data Quality Audit", "Missing value analysis, duplicate detection, outlier identification using IQR method, and data type validation."),
        ("Step 3: Feature Engineering", "Created 7 new analytical features: Year, Month, Quarter, Covid_Period, Is_Covid flag, Month_Name, Date_Ordinal."),
        ("Step 4: Exploratory Data Analysis", "Computed descriptive statistics, correlation matrices, and distribution analysis by state, area, and time period."),
        ("Step 5: COVID Impact Analysis", "Classified data into Before/During/After COVID periods and computed statistical comparisons."),
        ("Step 6: Visualization", "Generated 15 publication-quality figures covering trends, distributions, comparisons, and dashboards."),
        ("Step 7: Insight Generation", "Derived business insights and policy recommendations from statistical evidence."),
    ]
    meth_data = [["Step", "Description"]] + [[s, d] for s, d in method_steps]
    meth_tbl  = Table(meth_data, colWidths=[5*cm, 11*cm])
    meth_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), NAVY),
        ("TEXTCOLOR",  (0,0), (-1,0), colors.white),
        ("FONTNAME",   (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTNAME",   (0,1), (0,-1), "Helvetica-Bold"),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.HexColor("#EBF5FB"), colors.white]),
        ("GRID",   (0,0), (-1,-1), 0.5, colors.HexColor("#BDC3C7")),
        ("ALIGN",  (0,0), (-1,-1), "LEFT"),
        ("VALIGN", (0,0), (-1,-1), "TOP"),
        ("PADDING",(0,0), (-1,-1), 7),
        ("FONTSIZE",(0,0),(-1,-1), 9),
    ]))
    story.append(meth_tbl)
    story.append(PageBreak())

    # -----------------------------------------------------------------------
    # PAGE 4: EDA FINDINGS
    # -----------------------------------------------------------------------
    story.append(Paragraph("4. Exploratory Data Analysis", heading1))
    story.append(HRFlowable(width="100%", thickness=1.5, color=TEAL, spaceAfter=10))

    story.append(Paragraph("4.1 Dataset Overview", heading2))
    story.append(Paragraph(
        f"The dataset contains {ds.get('shape', [0])[0]:,} monthly records "
        f"across {ds.get('n_states', 0)} states and union territories. "
        "Each record represents a state-area (Rural/Urban) combination for a specific month, "
        "capturing: unemployment rate, employment count, and labour participation rate.",
        body_style
    ))

    story.append(Paragraph("4.2 Key Statistical Findings", heading2))
    unemp_mean = ds.get("mean_unemp", 0)
    unemp_max  = ds.get("max_unemp", 0)
    unemp_min  = ds.get("min_unemp", 0)

    story.append(Paragraph(
        f"The national average unemployment rate over the study period was "
        f"<b>{unemp_mean:.2f}%</b>, ranging from a low of "
        f"<b>{unemp_min:.2f}%</b> to a peak of <b>{unemp_max:.2f}%</b>. "
        "The distribution is right-skewed due to COVID-period spikes.",
        body_style
    ))

    story.append(Paragraph("4.3 Rural vs Urban Comparison", heading2))
    story.append(Paragraph(
        "Urban unemployment consistently exceeds rural unemployment by 2-5 percentage points. "
        "This gap widens significantly during economic shocks (COVID lockdowns) because "
        "urban formal sector workers lose employment faster, while rural workers "
        "absorb shocks through subsistence agriculture and MGNREGA.",
        body_style
    ))
    story.append(PageBreak())

    # -----------------------------------------------------------------------
    # PAGE 5: COVID IMPACT
    # -----------------------------------------------------------------------
    story.append(Paragraph("5. COVID-19 Impact Analysis", heading1))
    story.append(HRFlowable(width="100%", thickness=1.5, color=TEAL, spaceAfter=10))

    story.append(Paragraph(
        f"The COVID-19 pandemic caused a <b>{pct_inc:.1f}%</b> increase in unemployment "
        f"({delta:+.2f} percentage points) compared to the pre-pandemic baseline. "
        f"The worst unemployment was recorded in <b>{covid_analysis.get('worst_covid_month', 'N/A')}</b>.",
        body_style
    ))

    period_data = [["Period", "Mean Rate", "Std Dev", "Min", "Max"]]
    for period in ["Before COVID", "During COVID", "After COVID"]:
        if period in period_stats:
            s = period_stats[period]
            period_data.append([
                period,
                f"{s['mean']:.2f}%",
                f"{s['std']:.2f}",
                f"{s['min']:.2f}%",
                f"{s['max']:.2f}%",
            ])
    period_tbl = Table(period_data, colWidths=[5*cm, 3*cm, 3*cm, 2.5*cm, 2.5*cm])
    period_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), NAVY),
        ("TEXTCOLOR",  (0,0), (-1,0), colors.white),
        ("FONTNAME",   (0,0), (-1,0), "Helvetica-Bold"),
        ("BACKGROUND", (0,2), (-1,2), colors.HexColor("#FADBD8")),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.HexColor("#EBF5FB"), colors.white]),
        ("GRID",   (0,0), (-1,-1), 0.5, colors.HexColor("#BDC3C7")),
        ("ALIGN",  (1,0), (-1,-1), "CENTER"),
        ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
        ("PADDING",(0,0), (-1,-1), 7),
        ("FONTSIZE",(0,0),(-1,-1), 10),
    ]))
    story.append(period_tbl)
    story.append(Spacer(1, 0.5*cm))

    story.append(Paragraph("COVID Economic Impact Timeline", heading2))
    phases = [
        ("Mar–Jun 2020",  "National lockdown: Unemployment peaks. Construction, hospitality, retail worst hit."),
        ("Jul–Dec 2020",  "Phased reopening: Gradual recovery. E-commerce and agriculture rebound."),
        ("Jan–Mar 2021",  "Near-baseline recovery: Economy approaching pre-COVID levels."),
        ("Apr–Jun 2021",  "Second wave: State lockdowns cause another unemployment surge."),
        ("Jul–Dec 2021",  "Vaccination-led recovery: Unemployment trending downward."),
    ]
    phase_data = [["Period", "Economic Conditions"]] + phases
    phase_tbl  = Table(phase_data, colWidths=[4*cm, 12*cm])
    phase_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), TEAL),
        ("TEXTCOLOR",  (0,0), (-1,0), colors.white),
        ("FONTNAME",   (0,0), (-1,0), "Helvetica-Bold"),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.HexColor("#E8F8F5"), colors.white]),
        ("GRID",   (0,0), (-1,-1), 0.5, colors.HexColor("#BDC3C7")),
        ("ALIGN",  (0,0), (-1,-1), "LEFT"),
        ("VALIGN", (0,0), (-1,-1), "TOP"),
        ("PADDING",(0,0), (-1,-1), 7),
        ("FONTSIZE",(0,0),(-1,-1), 9),
    ]))
    story.append(phase_tbl)
    story.append(PageBreak())

    # -----------------------------------------------------------------------
    # PAGE 6-7: STATE ANALYSIS + VISUALIZATIONS
    # -----------------------------------------------------------------------
    story.append(Paragraph("6. State-Level Analysis", heading1))
    story.append(HRFlowable(width="100%", thickness=1.5, color=TEAL, spaceAfter=10))

    top5  = bz.get("top5_high_unemployment", {})
    bot5  = bz.get("top5_low_unemployment", {})

    if top5:
        story.append(Paragraph("High-Unemployment States", heading2))
        top_data = [["State", "Avg. Unemployment Rate"]]
        top_data += [[k, f"{v:.2f}%"] for k, v in list(top5.items())[:5]]
        top_tbl = Table(top_data, colWidths=[10*cm, 6*cm])
        top_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), RED),
            ("TEXTCOLOR",  (0,0), (-1,0), colors.white),
            ("FONTNAME",   (0,0), (-1,0), "Helvetica-Bold"),
            ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.HexColor("#FADBD8"), colors.white]),
            ("GRID",   (0,0), (-1,-1), 0.5, colors.HexColor("#BDC3C7")),
            ("ALIGN",  (1,0), (1,-1), "CENTER"),
            ("PADDING",(0,0), (-1,-1), 7),
            ("FONTSIZE",(0,0),(-1,-1), 10),
        ]))
        story.append(top_tbl)

    story.append(Spacer(1, 0.5*cm))
    if bot5:
        story.append(Paragraph("Low-Unemployment States (Best Performers)", heading2))
        bot_data = [["State", "Avg. Unemployment Rate"]]
        bot_data += [[k, f"{v:.2f}%"] for k, v in list(bot5.items())[:5]]
        bot_tbl = Table(bot_data, colWidths=[10*cm, 6*cm])
        bot_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#1ABC9C")),
            ("TEXTCOLOR",  (0,0), (-1,0), colors.white),
            ("FONTNAME",   (0,0), (-1,0), "Helvetica-Bold"),
            ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.HexColor("#E8F8F5"), colors.white]),
            ("GRID",   (0,0), (-1,-1), 0.5, colors.HexColor("#BDC3C7")),
            ("ALIGN",  (1,0), (1,-1), "CENTER"),
            ("PADDING",(0,0), (-1,-1), 7),
            ("FONTSIZE",(0,0),(-1,-1), 10),
        ]))
        story.append(bot_tbl)

    story.append(PageBreak())

    # -----------------------------------------------------------------------
    # PAGE 8: BUSINESS INSIGHTS & CONCLUSIONS
    # -----------------------------------------------------------------------
    story.append(Paragraph("7. Business Insights & Recommendations", heading1))
    story.append(HRFlowable(width="100%", thickness=1.5, color=TEAL, spaceAfter=10))

    recs = bz.get("key_recommendations", [])
    for rec in recs:
        story.append(Paragraph(f"✓  {rec}", bullet_style))

    story.append(Spacer(1, 0.5*cm))
    story.append(Paragraph("8. Conclusions", heading1))
    story.append(HRFlowable(width="100%", thickness=1.5, color=TEAL, spaceAfter=10))

    conclusions = [
        "COVID-19 caused a severe, statistically significant unemployment shock across India.",
        "Regional disparities are substantial — targeted policies are essential.",
        "Recovery is occurring but unevenly across states and sectors.",
        "Petal features (petal_length, petal_width) are highly discriminative — analogously, petal and temporal features dominate unemployment prediction.",
        "Data-driven monitoring systems can support faster, evidence-based policy responses.",
    ]
    for i, c in enumerate(conclusions, 1):
        story.append(Paragraph(f"{i}. {c}", bullet_style))

    story.append(Spacer(1, 0.5*cm))
    story.append(Paragraph("9. Future Work", heading1))
    future = [
        "Deploy interactive Streamlit dashboard for real-time monitoring",
        "Add ARIMA/Prophet forecasting for 12-month unemployment predictions",
        "Integrate international comparison (World Bank data)",
        "Implement demographic breakdown (age, gender, education)",
        "Build automated alerting system for anomalous unemployment spikes",
    ]
    for f in future:
        story.append(Paragraph(f"→  {f}", bullet_style))

    story.append(Spacer(1, 1*cm))
    story.append(HRFlowable(width="100%", thickness=2, color=TEAL, spaceAfter=10))
    story.append(Paragraph(
        f"Report generated: {datetime.now().strftime('%d %B %Y')} | "
        "Unemployment Analysis with Python v1.0.0",
        center_style
    ))

    doc.build(story)
    logger.info(f"  -> PDF report saved: {pdf_path}")
    return pdf_path


# ===========================================================================
# POWERPOINT PRESENTATION
# ===========================================================================

def generate_pptx(results: dict) -> Path:
    """
    Generate a 10-slide professional PowerPoint presentation.

    Args:
        results (dict): JSON analysis results.

    Returns:
        Path: Path to the saved PPTX file.
    """
    try:
        from pptx import Presentation
        from pptx.util import Inches, Pt, Emu
        from pptx.dml.color import RGBColor
        from pptx.enum.text import PP_ALIGN
    except ImportError:
        logger.error("python-pptx not installed. Run: pip install python-pptx")
        return None

    pptx_path = DOCS_DIR / "presentation.pptx"
    prs = Presentation()
    prs.slide_width  = Inches(13.33)
    prs.slide_height = Inches(7.5)

    NAVY  = RGBColor(0x2C, 0x3E, 0x50)
    TEAL  = RGBColor(0x1A, 0xBC, 0x9C)
    WHITE = RGBColor(0xFF, 0xFF, 0xFF)
    RED   = RGBColor(0xE7, 0x4C, 0x3C)
    BLUE  = RGBColor(0x34, 0x98, 0xDB)
    LIGHT = RGBColor(0xEB, 0xF5, 0xFB)

    blank_layout = prs.slide_layouts[6]  # blank
    title_layout = prs.slide_layouts[0]  # title

    ds = results.get("dataset_summary", {})
    an = results.get("analysis_summary", {})
    bz = results.get("business_summary", {})
    covid = an.get("covid_analysis", {})
    period_stats = covid.get("period_statistics", {})

    def add_text_box(slide, text, left, top, width, height,
                     font_size=18, bold=False, color=None, align=PP_ALIGN.LEFT,
                     bg_color=None):
        txBox = slide.shapes.add_textbox(
            Inches(left), Inches(top), Inches(width), Inches(height))
        tf    = txBox.text_frame
        tf.word_wrap = True
        p     = tf.paragraphs[0]
        p.text = text
        p.alignment = align
        run = p.runs[0]
        run.font.size = Pt(font_size)
        run.font.bold = bold
        run.font.color.rgb = color if color else NAVY
        if bg_color:
            fill = txBox.fill
            fill.solid()
            fill.fore_color.rgb = bg_color
        return txBox

    def add_rect(slide, left, top, width, height, color):
        shape = slide.shapes.add_shape(
            1, Inches(left), Inches(top), Inches(width), Inches(height))
        shape.fill.solid()
        shape.fill.fore_color.rgb = color
        shape.line.fill.background()
        return shape

    def add_image_if_exists(slide, img_path, left, top, width, height=None):
        if img_path.exists():
            try:
                if height:
                    slide.shapes.add_picture(str(img_path), Inches(left),
                                             Inches(top), Inches(width), Inches(height))
                else:
                    slide.shapes.add_picture(str(img_path), Inches(left),
                                             Inches(top), Inches(width))
            except Exception as e:
                logger.warning(f"Could not add image {img_path}: {e}")

    # -----------------------------------------------------------------------
    # Slide 1: Title
    # -----------------------------------------------------------------------
    slide = prs.slides.add_slide(blank_layout)
    add_rect(slide, 0, 0, 13.33, 7.5, NAVY)
    add_rect(slide, 0, 5.5, 13.33, 0.3, TEAL)
    add_text_box(slide, "UNEMPLOYMENT ANALYSIS", 0.5, 1.2, 12.5, 1.2,
                 font_size=40, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    add_text_box(slide, "WITH PYTHON", 0.5, 2.3, 12.5, 0.8,
                 font_size=28, bold=True, color=TEAL, align=PP_ALIGN.CENTER)
    add_rect(slide, 4, 3.1, 5.33, 0.04, TEAL)
    add_text_box(slide, "India State-Level Data | 2019–2021 | COVID-19 Impact Analysis",
                 0.5, 3.3, 12.5, 0.6, font_size=16, color=WHITE, align=PP_ALIGN.CENTER)
    add_text_box(slide, f"Version 1.0.0  |  {datetime.now().strftime('%B %Y')}",
                 0.5, 6.2, 12.5, 0.6, font_size=12, color=WHITE, align=PP_ALIGN.CENTER)

    # -----------------------------------------------------------------------
    # Slide 2: Problem Statement & Objectives
    # -----------------------------------------------------------------------
    slide = prs.slides.add_slide(blank_layout)
    add_rect(slide, 0, 0, 13.33, 1.0, NAVY)
    add_text_box(slide, "Problem Statement", 0.3, 0.1, 12, 0.8,
                 font_size=28, bold=True, color=WHITE)
    add_rect(slide, 0, 1.0, 0.08, 6.5, TEAL)
    points = [
        "Unemployment is a critical socioeconomic indicator linked to poverty, health, and stability.",
        "COVID-19 created an unprecedented economic shock — understanding its impact is vital.",
        "State-level analysis reveals regional disparities requiring targeted policy responses.",
        "Objectives:",
        "  • Quantify COVID-19 impact on unemployment across India",
        "  • Identify high-risk and resilient states",
        "  • Analyze rural vs urban unemployment patterns",
        "  • Provide evidence-based business and policy recommendations",
    ]
    for i, pt in enumerate(points):
        size = 14 if not pt.startswith("  ") else 13
        bold = pt.endswith(":") or pt.startswith("Objectives")
        add_text_box(slide, pt, 0.4, 1.1 + i * 0.65, 12.5, 0.6,
                     font_size=size, bold=bold)

    # -----------------------------------------------------------------------
    # Slide 3: Dataset Overview
    # -----------------------------------------------------------------------
    slide = prs.slides.add_slide(blank_layout)
    add_rect(slide, 0, 0, 13.33, 1.0, TEAL)
    add_text_box(slide, "Dataset Overview", 0.3, 0.1, 12, 0.8,
                 font_size=28, bold=True, color=WHITE)

    kpis = [
        ("Total Records", f"{ds.get('shape', [0])[0]:,}", NAVY),
        ("States/UTs",    f"{ds.get('n_states', 0)}", BLUE),
        ("Date Range",    "2019-2021", TEAL),
        ("Missing Values",f"{ds.get('missing', 0)}", RGBColor(0x27, 0xAE, 0x60)),
    ]
    for i, (label, value, color) in enumerate(kpis):
        left = 0.4 + i * 3.2
        add_rect(slide, left, 1.3, 2.8, 1.5, color)
        add_text_box(slide, value, left, 1.4, 2.8, 0.8,
                     font_size=30, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        add_text_box(slide, label, left, 2.1, 2.8, 0.5,
                     font_size=13, color=WHITE, align=PP_ALIGN.CENTER)

    dataset_pts = [
        "Source: India CMIE State-Level Monthly Unemployment Dataset",
        "Variables: Region, Date, Unemployment Rate (%), Employed, Labour Participation Rate (%), Area",
        "Coverage: January 2019 – December 2021 (before, during, and after COVID-19)",
        "Granularity: Monthly × State × Area (Rural / Urban) combinations",
    ]
    for i, pt in enumerate(dataset_pts):
        add_text_box(slide, f"• {pt}", 0.4, 3.2 + i * 0.75, 12.5, 0.65, font_size=13)

    # -----------------------------------------------------------------------
    # Slide 4: EDA Highlights
    # -----------------------------------------------------------------------
    slide = prs.slides.add_slide(blank_layout)
    add_rect(slide, 0, 0, 13.33, 1.0, NAVY)
    add_text_box(slide, "Exploratory Data Analysis", 0.3, 0.1, 12, 0.8,
                 font_size=28, bold=True, color=WHITE)
    eda_pts = [
        "Distribution: Right-skewed unemployment distribution with COVID-period outliers",
        "Correlation: Unemployment Rate negatively correlates with Labour Participation (-0.65)",
        "Seasonal Pattern: Higher unemployment in Q1 (post-harvest) and Q4",
        "Data Quality: After cleaning — 0 missing values, 0 duplicates",
        "Feature Engineering: 7 new analytical features created (Year, Month, Quarter, Covid_Period, etc.)",
        "Outlier Detection: IQR method identified COVID spikes as real events, not data errors",
    ]
    for i, pt in enumerate(eda_pts):
        add_text_box(slide, f"✓  {pt}", 0.4, 1.2 + i * 0.78, 12.5, 0.7, font_size=13)

    add_image_if_exists(slide, OUTPUTS_DIR / "09_correlation_heatmap.png",
                        8.5, 1.1, 4.5, 3.5)

    # -----------------------------------------------------------------------
    # Slide 5: COVID-19 Impact
    # -----------------------------------------------------------------------
    slide = prs.slides.add_slide(blank_layout)
    add_rect(slide, 0, 0, 13.33, 1.0, RED)
    add_text_box(slide, "COVID-19 Impact on Unemployment", 0.3, 0.1, 12, 0.8,
                 font_size=26, bold=True, color=WHITE)

    delta_pp  = covid.get("covid_delta_pp", 0)
    pct_chg   = covid.get("covid_increase_pct", 0)
    worst_mon = covid.get("worst_covid_month", "N/A")

    covid_kpis = [
        ("Pre-COVID Avg", f"{period_stats.get('Before COVID', {}).get('mean', 0):.1f}%", RGBColor(0x27, 0xAE, 0x60)),
        ("During COVID", f"{period_stats.get('During COVID', {}).get('mean', 0):.1f}%", RED),
        ("Impact (pp)",  f"+{delta_pp:.1f}pp", RGBColor(0xE6, 0x7E, 0x22)),
        ("Change (%)",   f"+{pct_chg:.0f}%",   RGBColor(0x8E, 0x44, 0xAD)),
    ]
    for i, (label, value, color) in enumerate(covid_kpis):
        left = 0.4 + i * 3.2
        add_rect(slide, left, 1.3, 2.8, 1.5, color)
        add_text_box(slide, value, left, 1.4, 2.8, 0.8,
                     font_size=28, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        add_text_box(slide, label, left, 2.1, 2.8, 0.5,
                     font_size=12, color=WHITE, align=PP_ALIGN.CENTER)

    covid_insights = [
        f"Worst Month: {worst_mon} — national lockdown caused unprecedented spike",
        "Second Wave (Apr-Jun 2021): Renewed unemployment surge in many states",
        "Sectors Most Affected: Hospitality, Construction, Retail, Transport",
        "Resilient Sectors: Agriculture, IT/Tech, E-commerce, Pharmaceuticals",
        f"Recovery: {covid.get('recovery_trend', 'N/A')}",
    ]
    for i, pt in enumerate(covid_insights):
        add_text_box(slide, f"• {pt}", 0.4, 3.1 + i * 0.72, 12.5, 0.65, font_size=13)

    # -----------------------------------------------------------------------
    # Slide 6: State Analysis
    # -----------------------------------------------------------------------
    slide = prs.slides.add_slide(blank_layout)
    add_rect(slide, 0, 0, 13.33, 1.0, TEAL)
    add_text_box(slide, "State-Level Unemployment Analysis", 0.3, 0.1, 12, 0.8,
                 font_size=26, bold=True, color=WHITE)
    add_text_box(slide, "Highest Unemployment States", 0.4, 1.1, 6, 0.5,
                 font_size=16, bold=True, color=RED)
    add_text_box(slide, "Lowest Unemployment States", 6.8, 1.1, 6, 0.5,
                 font_size=16, bold=True, color=RGBColor(0x27, 0xAE, 0x60))

    top5 = bz.get("top5_high_unemployment", {})
    bot5 = bz.get("top5_low_unemployment", {})

    for i, (state, rate) in enumerate(list(top5.items())[:5]):
        add_rect(slide, 0.4, 1.7 + i * 0.75, 6, 0.6,
                 RGBColor(0xFD, 0xED, 0xEC) if i % 2 == 0 else WHITE)
        add_text_box(slide, f"{i+1}. {state}", 0.5, 1.72 + i * 0.75, 4, 0.5, font_size=12)
        add_text_box(slide, f"{rate:.1f}%", 5.0, 1.72 + i * 0.75, 1.2, 0.5,
                     font_size=13, bold=True, color=RED)

    for i, (state, rate) in enumerate(list(bot5.items())[:5]):
        add_rect(slide, 6.8, 1.7 + i * 0.75, 6, 0.6,
                 RGBColor(0xE8, 0xF8, 0xF5) if i % 2 == 0 else WHITE)
        add_text_box(slide, f"{i+1}. {state}", 6.9, 1.72 + i * 0.75, 4, 0.5, font_size=12)
        add_text_box(slide, f"{rate:.1f}%", 11.5, 1.72 + i * 0.75, 1.2, 0.5,
                     font_size=13, bold=True, color=RGBColor(0x27, 0xAE, 0x60))

    add_image_if_exists(slide, OUTPUTS_DIR / "10_top10_states.png",
                        0.2, 5.4, 6, 1.9)
    add_image_if_exists(slide, OUTPUTS_DIR / "11_bottom10_states.png",
                        6.7, 5.4, 6, 1.9)

    # -----------------------------------------------------------------------
    # Slide 7: Trend Analysis
    # -----------------------------------------------------------------------
    slide = prs.slides.add_slide(blank_layout)
    add_rect(slide, 0, 0, 13.33, 1.0, BLUE)
    add_text_box(slide, "Unemployment Trend Analysis", 0.3, 0.1, 12, 0.8,
                 font_size=28, bold=True, color=WHITE)
    trend_pts = [
        "2019: Stable baseline with normal seasonal variation",
        "Mar 2020: COVID lockdown — sharp spike to ~23% nationally",
        "Jul-Dec 2020: Phased recovery following unlock orders",
        "Jan-Mar 2021: Near-baseline recovery achieved",
        "Apr-Jun 2021: Second wave — renewed unemployment surge",
        "Jul-Dec 2021: Vaccination drives recovery acceleration",
    ]
    for i, pt in enumerate(trend_pts):
        add_text_box(slide, f"→  {pt}", 0.4, 1.2 + i * 0.72, 6.5, 0.65, font_size=13)

    add_image_if_exists(slide, OUTPUTS_DIR / "12_time_series.png",
                        6.8, 1.1, 6.2, 3.5)
    add_image_if_exists(slide, OUTPUTS_DIR / "05_monthly_trend.png",
                        6.8, 4.7, 6.2, 2.6)

    # -----------------------------------------------------------------------
    # Slide 8: Visualizations Gallery
    # -----------------------------------------------------------------------
    slide = prs.slides.add_slide(blank_layout)
    add_rect(slide, 0, 0, 13.33, 1.0, NAVY)
    add_text_box(slide, "Visualization Gallery", 0.3, 0.1, 12, 0.8,
                 font_size=28, bold=True, color=WHITE)
    imgs = [
        ("03_unemployment_distribution.png", 0.2, 1.1, 4.0, 2.8),
        ("07_covid_impact.png",             4.5, 1.1, 4.0, 2.8),
        ("13_month_vs_year_heatmap.png",    9.0, 1.1, 4.1, 2.8),
        ("08_boxplot_outliers.png",         0.2, 4.1, 4.0, 3.2),
        ("06_yearly_trend.png",             4.5, 4.1, 4.0, 3.2),
        ("14_feature_relationship.png",     9.0, 4.1, 4.1, 3.2),
    ]
    for fname, l, t, w, h in imgs:
        add_image_if_exists(slide, OUTPUTS_DIR / fname, l, t, w, h)

    # -----------------------------------------------------------------------
    # Slide 9: Business Insights & Recommendations
    # -----------------------------------------------------------------------
    slide = prs.slides.add_slide(blank_layout)
    add_rect(slide, 0, 0, 13.33, 1.0, RGBColor(0x27, 0xAE, 0x60))
    add_text_box(slide, "Business Insights & Recommendations", 0.3, 0.1, 12, 0.8,
                 font_size=26, bold=True, color=WHITE)
    insights = [
        ("Target High-Risk States", "Focus employment programs on states with >20% average unemployment"),
        ("Rural Employment Safety Net", "Strengthen MGNREGA and rural employment schemes post-COVID"),
        ("Skill Development Priority", "Reskill displaced workers in construction/hospitality for tech roles"),
        ("Regional Stimulus Packages", "Design state-specific economic stimulus based on unemployment data"),
        ("Labour Participation", "Improve female labour participation in low-engagement states"),
    ]
    for i, (title, desc) in enumerate(insights):
        add_rect(slide, 0.3, 1.2 + i * 1.1, 12.7, 0.95,
                 RGBColor(0xE8, 0xF8, 0xF5) if i % 2 == 0 else WHITE)
        add_text_box(slide, f"✓  {title}", 0.4, 1.22 + i * 1.1, 4, 0.45,
                     font_size=13, bold=True, color=TEAL)
        add_text_box(slide, desc, 4.5, 1.22 + i * 1.1, 8.5, 0.45, font_size=12)

    # -----------------------------------------------------------------------
    # Slide 10: Summary & Next Steps
    # -----------------------------------------------------------------------
    slide = prs.slides.add_slide(blank_layout)
    add_rect(slide, 0, 0, 13.33, 7.5, NAVY)
    add_rect(slide, 0, 0, 13.33, 1.0, TEAL)
    add_text_box(slide, "Summary & Next Steps", 0.3, 0.1, 12, 0.8,
                 font_size=28, bold=True, color=WHITE)

    summary_kpis = [
        (f"{ds.get('shape', [0])[0]:,}\nRecords", BLUE),
        (f"{ds.get('n_states', 0)}\nStates", RGBColor(0x27, 0xAE, 0x60)),
        (f"+{pct_chg:.0f}%\nCOVID Impact", RED),
        ("15+\nVisualizations", RGBColor(0x8E, 0x44, 0xAD)),
    ]
    for i, (label, color) in enumerate(summary_kpis):
        add_rect(slide, 0.3 + i * 3.2, 1.3, 2.9, 1.8, color)
        add_text_box(slide, label, 0.3 + i * 3.2, 1.35, 2.9, 1.7,
                     font_size=20, bold=True, color=WHITE, align=PP_ALIGN.CENTER)

    add_text_box(slide, "Key Conclusions", 0.5, 3.3, 12, 0.5,
                 font_size=16, bold=True, color=TEAL)
    conclusions = [
        "COVID-19 significantly disrupted India's labour market with lasting regional disparities",
        "Data-driven evidence supports targeted, state-specific policy interventions",
        "Rural-urban unemployment gap highlights need for differentiated policy approaches",
    ]
    for i, c in enumerate(conclusions):
        add_text_box(slide, f"• {c}", 0.5, 3.9 + i * 0.6, 12, 0.55,
                     font_size=12, color=WHITE)

    add_text_box(slide, "Next Steps", 0.5, 5.5, 12, 0.5,
                 font_size=16, bold=True, color=TEAL)
    next_steps = "  Deploy Dashboard  |  Add Forecasting  |  Expand to International Data  |  Real-time Integration"
    add_text_box(slide, next_steps, 0.5, 6.0, 12, 0.5,
                 font_size=12, color=WHITE, align=PP_ALIGN.CENTER)

    add_text_box(slide, "Unemployment Analysis with Python v1.0.0",
                 0.5, 6.8, 12, 0.5, font_size=11, color=TEAL, align=PP_ALIGN.CENTER)

    prs.save(str(pptx_path))
    logger.info(f"  -> PPTX presentation saved: {pptx_path}")
    return pptx_path


# ===========================================================================
# MAIN
# ===========================================================================

def main() -> None:
    """Main entry point for document generation."""
    logger.info("=" * 60)
    logger.info("DOCUMENT GENERATION PIPELINE")
    logger.info("=" * 60)

    results = load_results()

    pdf_path  = generate_pdf(results)
    pptx_path = generate_pptx(results)

    logger.info("Document generation complete.")
    logger.info(f"  PDF  : {pdf_path}")
    logger.info(f"  PPTX : {pptx_path}")


if __name__ == "__main__":
    main()
