"""
Analyze Call Tab — Gradio UI for uploading and analyzing call recordings.

Components:
- Audio upload (file or microphone)
- Optional caller ID and department fields
- Analyze button with processing status
- Transcript display with speaker labels
- Summary and QA scorecard in side-by-side layout
- PDF and JSON download buttons
"""

from __future__ import annotations

import logging
from typing import Any, Callable

import gradio as gr

logger = logging.getLogger(__name__)


def build_analyze_tab(process_fn: Callable) -> dict[str, Any]:
    """
    Build the Analyze Call tab components.
    
    Args:
        process_fn: Function that takes (audio, caller_id, department) 
                   and returns (status, transcript, summary, qa, pdf, json)
    
    Returns:
        Dict of component references for wiring
    """
    with gr.Tab("🎙️ Analyze Call"):
        gr.Markdown("## Upload or record a call for AI-powered analysis")
        
        with gr.Row():
            with gr.Column(scale=2):
                audio_input = gr.Audio(
                    label="Call Recording",
                    type="numpy",
                    sources=["upload", "microphone"],
                )
            with gr.Column(scale=1):
                caller_id = gr.Textbox(
                    label="Caller ID (optional)",
                    placeholder="e.g., CUST-12345",
                )
                department = gr.Textbox(
                    label="Department (optional)",
                    placeholder="e.g., Billing, Support",
                )
        
        analyze_btn = gr.Button("🔍 Analyze Call", variant="primary", size="lg")
        
        status_md = gr.Markdown(
            visible=False,
            value="",
        )
        
        with gr.Row():
            transcript_box = gr.Textbox(
                label="📝 Transcript",
                lines=15,
                show_copy_button=True,
                interactive=False,
            )
        
        with gr.Row():
            with gr.Column():
                summary_md = gr.Markdown(
                    label="📋 Summary",
                    value="*Upload audio and click Analyze to see results*",
                )
            with gr.Column():
                qa_md = gr.Markdown(
                    label="📊 QA Scorecard",
                    value="*QA scores will appear here after analysis*",
                )
        
        with gr.Row():
            pdf_download = gr.File(label="📄 PDF Report", interactive=False)
            json_download = gr.File(label="📋 JSON Report", interactive=False)
        
        # Wire the button
        def show_processing():
            return gr.update(
                visible=True,
                value="⏳ **Processing call...** Estimated time: 1-5 minutes depending on audio length. "
                      "Please do not refresh the page.",
            )
        
        def hide_processing():
            return gr.update(visible=False, value="")
        
        def run_analysis(audio, cid, dept):
            result = process_fn(audio, cid, dept)
            return (
                result.transcript or "No transcript available.",
                result.summary_md or "No summary available.",
                result.qa_md or "No QA scores available.",
                result.pdf_path,
                result.json_path,
            )
        
        analyze_btn.click(
            fn=show_processing,
            inputs=None,
            outputs=status_md,
        ).then(
            fn=run_analysis,
            inputs=[audio_input, caller_id, department],
            outputs=[transcript_box, summary_md, qa_md, pdf_download, json_download],
        ).then(
            fn=hide_processing,
            inputs=None,
            outputs=status_md,
        )
    
    return {
        "audio_input": audio_input,
        "caller_id": caller_id,
        "department": department,
        "analyze_btn": analyze_btn,
        "transcript_box": transcript_box,
        "summary_md": summary_md,
        "qa_md": qa_md,
        "pdf_download": pdf_download,
        "json_download": json_download,
    }
