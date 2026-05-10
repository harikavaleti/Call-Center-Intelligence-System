"""
Analyze Call Tab — Two-column layout matching the mock design.

LEFT PANEL: Upload audio, caller ID, department, Analyze button, pipeline progress
RIGHT PANEL: 5 result sub-tabs (Transcript, Summary, QA Scorecard, Compliance, Download)
"""

from __future__ import annotations

import re
import logging
from typing import Any, Callable

import gradio as gr

from src.ui.html_formatters import (
    format_transcript_html,
    format_pipeline_progress_html,
    format_qa_html,
    format_compliance_html,
    format_summary_html,
)

logger = logging.getLogger(__name__)


def build_analyze_tab(process_fn: Callable) -> dict[str, Any]:
    """Build the Analyze Call tab with two-column layout and 5 result sub-tabs."""
    
    with gr.Tab("🎙️ Analyze Call"):
        with gr.Row(equal_height=False):
            # ============================================================
            # LEFT PANEL — Upload & Controls
            # ============================================================
            with gr.Column(scale=1, min_width=320):
                gr.HTML('<div class="panel-title">UPLOAD AUDIO</div>')
                
                audio_input = gr.Audio(
                    label="Call Recording",
                    type="numpy",
                    sources=["upload", "microphone"],
                )
                
                with gr.Row():
                    caller_id = gr.Textbox(
                        label="Caller ID (optional)",
                        placeholder="CUST-48291",
                        scale=1,
                    )
                    department = gr.Textbox(
                        label="Department (optional)",
                        placeholder="Billing Support",
                        scale=1,
                    )
                
                analyze_btn = gr.Button(
                    "🔍 Analyze Call",
                    variant="primary",
                    size="lg",
                )
                
                # Pipeline progress (shown after analysis)
                pipeline_html = gr.HTML(
                    value=format_pipeline_progress_html(None, "waiting"),
                    label="Pipeline Progress",
                )
            
            # ============================================================
            # RIGHT PANEL — Results with 5 sub-tabs
            # ============================================================
            with gr.Column(scale=2, min_width=500):
                results_header = gr.HTML(
                    value='<div class="panel-title">ANALYSIS RESULTS</div>'
                )
                
                with gr.Tabs():
                    # Sub-tab 1: Transcript
                    with gr.Tab("📝 Transcript"):
                        transcript_html = gr.HTML(
                            value='<div style="text-align:center;color:var(--text-muted);padding:60px;">Upload audio and click Analyze to see the transcript</div>',
                        )
                    
                    # Sub-tab 2: Summary
                    with gr.Tab("📋 Summary"):
                        summary_html = gr.HTML(
                            value='<div style="text-align:center;color:var(--text-muted);padding:60px;">Summary will appear here after analysis</div>',
                        )
                    
                    # Sub-tab 3: QA Scorecard
                    with gr.Tab("📊 QA Scorecard"):
                        qa_html = gr.HTML(
                            value='<div style="text-align:center;color:var(--text-muted);padding:60px;">QA scores will appear here after analysis</div>',
                        )
                    
                    # Sub-tab 4: Compliance
                    with gr.Tab("🛡️ Compliance"):
                        compliance_html = gr.HTML(
                            value='<div style="text-align:center;color:var(--text-muted);padding:60px;">Compliance flags will appear here after analysis</div>',
                        )
                    
                    # Sub-tab 5: Download
                    with gr.Tab("⬇️ Download"):
                        with gr.Row():
                            pdf_download = gr.File(label="📄 PDF Report", interactive=False)
                            json_download = gr.File(label="📋 JSON Report", interactive=False)
        
        # ============================================================
        # WIRING
        # ============================================================
        def run_analysis(audio, cid, dept):
            """Run the pipeline and return all formatted outputs."""
            result = process_fn(audio, cid, dept)
            
            # Build call ID header
            call_id = ""
            if hasattr(result, '_call_id'):
                call_id = result._call_id
            header = f'<div class="panel-title">ANALYSIS RESULTS — {call_id}</div>' if call_id else '<div class="panel-title">ANALYSIS RESULTS</div>'
            
            # Build transcript HTML from raw segments if available
            transcript_out = '<div style="text-align:center;color:var(--text-muted);padding:40px;">No transcript available</div>'
            if hasattr(result, '_segments') and result._segments:
                duration = getattr(result, '_duration', 0)
                pii_count = getattr(result, '_pii_count', 0)
                transcript_out = format_transcript_html(result._segments, duration, pii_count)
            elif result.transcript:
                # Fallback: wrap plain text
                transcript_out = f'<div class="panel" style="white-space:pre-wrap;font-family:monospace;font-size:0.85em;">{result.transcript}</div>'
            
            # Build summary HTML
            summary_out = '<div style="text-align:center;color:var(--text-muted);padding:40px;">No summary available</div>'
            if hasattr(result, '_summary_obj') and result._summary_obj:
                summary_out = format_summary_html(result._summary_obj)
            elif result.summary_md:
                summary_out = f'<div class="panel">{result.summary_md}</div>'
            
            # Build QA HTML
            qa_out = '<div style="text-align:center;color:var(--text-muted);padding:40px;">No QA scores available</div>'
            if hasattr(result, '_qa_obj') and result._qa_obj:
                qa_out = format_qa_html(result._qa_obj)
            elif result.qa_md:
                qa_out = f'<div class="panel">{result.qa_md}</div>'
            
            # Build compliance HTML
            compliance_out = '<div style="text-align:center;color:var(--text-muted);padding:40px;">No compliance data available</div>'
            if hasattr(result, '_qa_obj') and result._qa_obj:
                compliance_out = format_compliance_html(result._qa_obj)
            
            # Build pipeline progress HTML
            stage_timings = getattr(result, '_stage_timings', None)
            pipeline_out = format_pipeline_progress_html(stage_timings, result.status)
            
            # Error handling
            if result.status == "failed" and result.error:
                error_html = f'''<div class="compliance-flag critical">
                    <span class="severity-label">ERROR</span>
                    {result.error}
                </div>'''
                summary_out = error_html
            
            return (
                header,
                transcript_out,
                summary_out,
                qa_out,
                compliance_out,
                result.pdf_path,
                result.json_path,
                pipeline_out,
            )
        
        analyze_btn.click(
            fn=run_analysis,
            inputs=[audio_input, caller_id, department],
            outputs=[
                results_header,
                transcript_html,
                summary_html,
                qa_html,
                compliance_html,
                pdf_download,
                json_download,
                pipeline_html,
            ],
        )
    
    return {
        "audio_input": audio_input,
        "caller_id": caller_id,
        "department": department,
        "analyze_btn": analyze_btn,
    }
