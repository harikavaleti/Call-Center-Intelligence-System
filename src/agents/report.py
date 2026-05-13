"""
Report Agent — Pipeline Stage 7: Compile, Generate, and Persist.

Assembles all upstream results into a CallReport, generates downloadable
PDF and JSON artifacts, and persists everything to SQLite.

WHY BOTH PDF AND JSON?
- PDF: Human-readable report for managers, printable, shareable
- JSON: Machine-readable for integrations, dashboards, further analysis
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from io import BytesIO
from typing import Any

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors

from sqlalchemy.engine import Engine

from src.database.connection import session_scope
from src.database.models import CallRecord
from src.graph.state import (
    IntakeResult,
    TranscriptionResult,
    SummaryResult,
    QAScoreResult,
    CallReport,
)

logger = logging.getLogger(__name__)


def compile_report(
    call_id: str,
    intake: IntakeResult,
    transcription: TranscriptionResult,
    summary: SummaryResult | None,
    qa_scores: QAScoreResult | None,
    status: str = "completed",
) -> CallReport:
    """
    Assemble a CallReport from all upstream pipeline results.
    
    This is the final data model that combines everything:
    intake validation, transcript, summary, and QA scores.
    """
    return CallReport(
        call_id=call_id,
        status=status,
        intake=intake,
        transcription=transcription,
        summary=summary,
        qa_scores=qa_scores,
        processed_at=datetime.now(timezone.utc),
    )


def persist_report(report: CallReport, engine: Engine) -> None:
    """
    Write a CallRecord row to the database.
    
    Uses session_scope for automatic commit/rollback.
    """
    with session_scope(engine) as session:
        record = CallRecord(
            call_id=report.call_id,
            status=report.status,
            audio_filename=report.audio_filename or (report.intake.detected_format if report.intake else None),
            input_source=getattr(report, 'input_source', None) or "upload",
            transcript_text=report.transcription.full_text if report.transcription else None,
            summary_json=report.summary.model_dump_json() if report.summary else None,
            qa_scores_json=report.qa_scores.model_dump_json() if report.qa_scores else None,
            report_json=report.model_dump_json(),
            processed_at=report.processed_at,
        )
        session.add(record)
    
    logger.info(f"Report persisted for call {report.call_id}")


def generate_report_json(report: CallReport) -> str:
    """
    Serialize the full CallReport to formatted JSON.
    
    Uses Pydantic's model_dump_json for type-safe serialization.
    """
    return report.model_dump_json(indent=2)


def generate_report_pdf(report: CallReport) -> bytes:
    """
    Generate a PDF report using ReportLab.
    
    Sections:
    1. Title with call ID and timestamp
    2. Summary (purpose, resolution, sentiment)
    3. QA Scores per dimension
    4. Compliance flags (if any)
    
    Returns raw PDF bytes.
    """
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
    )
    
    styles = getSampleStyleSheet()
    title_style = styles["Title"]
    heading_style = styles["Heading2"]
    body_style = styles["BodyText"]
    
    elements = []
    
    # --- Title ---
    elements.append(Paragraph("Call Center Intelligence Report", title_style))
    elements.append(Spacer(1, 12))
    
    timestamp = report.processed_at.strftime("%Y-%m-%d %H:%M UTC") if report.processed_at else "N/A"
    elements.append(Paragraph(f"<b>Call ID:</b> {report.call_id}", body_style))
    elements.append(Paragraph(f"<b>Status:</b> {report.status}", body_style))
    elements.append(Paragraph(f"<b>Processed:</b> {timestamp}", body_style))
    elements.append(Spacer(1, 20))
    
    # --- Summary Section ---
    if report.summary:
        elements.append(Paragraph("Call Summary", heading_style))
        elements.append(Paragraph(f"<b>Purpose:</b> {report.summary.call_purpose}", body_style))
        elements.append(Paragraph(
            f"<b>Resolution:</b> {report.summary.resolution_status}", body_style
        ))
        elements.append(Paragraph(
            f"<b>Sentiment:</b> {report.summary.sentiment_trajectory}", body_style
        ))
        
        if report.summary.key_discussion_points:
            elements.append(Spacer(1, 8))
            elements.append(Paragraph("<b>Key Discussion Points:</b>", body_style))
            for point in report.summary.key_discussion_points:
                elements.append(Paragraph(f"• {point}", body_style))
        
        elements.append(Spacer(1, 20))
    
    # --- QA Scores Section ---
    if report.qa_scores:
        elements.append(Paragraph("QA Scores", heading_style))
        elements.append(Paragraph(
            f"<b>Overall Score: {report.qa_scores.overall_score:.2f} / 5.00</b>",
            body_style,
        ))
        elements.append(Spacer(1, 8))
        
        # Dimension scores table
        table_data = [["Dimension", "Score", "Justification"]]
        for dim in report.qa_scores.dimensions:
            table_data.append([
                dim.dimension.replace("_", " ").title(),
                f"{dim.score}/5",
                dim.justification[:80] + "..." if len(dim.justification) > 80 else dim.justification,
            ])
        
        table = Table(table_data, colWidths=[1.5 * inch, 0.7 * inch, 4.3 * inch])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.grey),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
            ("ALIGN", (1, 0), (1, -1), "CENTER"),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))
        elements.append(table)
        elements.append(Spacer(1, 20))
        
        # Compliance flags
        if report.qa_scores.compliance_flags:
            elements.append(Paragraph("Compliance Flags", heading_style))
            for flag in report.qa_scores.compliance_flags:
                severity = flag.severity.upper()
                elements.append(Paragraph(
                    f"<b>[{severity}]</b> {flag.description} "
                    f"(at {flag.timestamp_ref})",
                    body_style,
                ))
        else:
            elements.append(Paragraph("No compliance issues detected.", body_style))
    
    doc.build(elements)
    return buffer.getvalue()
