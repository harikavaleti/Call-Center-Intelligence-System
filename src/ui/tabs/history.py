"""
All MP3 History Tab — Browse all analyzed calls with search, filters, and detail view.

LEFT: Paginated call list with search and filters
RIGHT: Detail panel showing QA scorecard, compliance flags, and downloads
"""

from __future__ import annotations

import json
import html as html_lib
import logging
from typing import Any, Callable

import gradio as gr

logger = logging.getLogger(__name__)


def _render_call_list(calls: list[dict], total: int, page: int, per_page: int) -> str:
    """Render the call list as HTML."""
    if not calls:
        return '<div style="text-align:center;color:var(--text-muted);padding:40px;">No calls found</div>'
    
    items = []
    for c in calls:
        call_id = c.get("call_id", "N/A")
        status = c.get("status", "N/A")
        filename = c.get("audio_filename", "")
        qa_score = c.get("qa_score")
        processed = c.get("processed_at", "")
        
        # Status pill
        pill_class = "completed" if status == "completed" else "failed" if status == "failed" else "flagged"
        pill_label = "Report generated" if status == "completed" else "Error" if status == "failed" else "Supervisor review"
        
        # Score display
        score_html = f'<span class="call-score">{qa_score:.1f}<span class="max">/5</span></span>' if qa_score else '<span style="color:var(--text-muted);">N/A</span>'
        
        items.append(f'''<div class="history-item" data-callid="{html_lib.escape(call_id)}">
            <div style="font-size:1.2em;margin-right:8px;">🎵</div>
            <div class="call-info">
                <div class="call-id">{html_lib.escape(call_id[:20])}</div>
                <div class="call-meta">{html_lib.escape(filename or "")} · {html_lib.escape(processed[:16] if processed else "")}</div>
                <div style="margin-top:4px;"><span class="status-pill {pill_class}">{pill_label}</span></div>
            </div>
            {score_html}
        </div>''')
    
    # Pagination info
    start = (page - 1) * per_page + 1
    end = min(page * per_page, total)
    total_pages = max(1, (total + per_page - 1) // per_page)
    
    pagination = f'<div style="text-align:center;color:var(--text-muted);font-size:0.8em;padding:8px;">Showing {start}-{end} of {total} · Page {page}/{total_pages}</div>'
    
    return f'<div>{"".join(items)}{pagination}</div>'


def _render_detail(call_data: dict | None) -> str:
    """Render the detail panel for a selected call."""
    if not call_data:
        return '<div style="text-align:center;color:var(--text-muted);padding:60px;">Select a call to view details</div>'
    
    call_id = call_data.get("call_id", "N/A")
    status = call_data.get("status", "N/A")
    filename = call_data.get("audio_filename", "N/A")
    processed = call_data.get("processed_at", "N/A")
    
    pill_class = "completed" if status == "completed" else "failed" if status == "failed" else "flagged"
    
    # QA Scorecard
    qa_html = ""
    qa_data = call_data.get("qa_scores")
    if isinstance(qa_data, str):
        try:
            qa_data = json.loads(qa_data)
        except (json.JSONDecodeError, TypeError):
            qa_data = None
    
    if qa_data:
        overall = qa_data.get("overall_score", 0)
        dims = qa_data.get("dimensions", [])
        
        dim_config = {
            "problem_resolution": ("Resolution (30%)", 0.30),
            "empathy": ("Empathy (20%)", 0.20),
            "compliance": ("Compliance (20%)", 0.20),
            "professionalism": ("Professionalism (15%)", 0.15),
            "communication_clarity": ("Clarity (15%)", 0.15),
        }
        
        dim_rows = []
        for d in dims:
            name = d.get("dimension", "")
            score = d.get("score", 0)
            label = dim_config.get(name, (name.replace("_", " ").title(), 0))[0]
            color = "var(--bar-green)" if score >= 4 else "var(--bar-amber)" if score >= 3 else "var(--bar-red)"
            width = (score / 5) * 100
            dim_rows.append(f'''<div class="qa-dimension">
                <div class="dim-label">{html_lib.escape(label)}</div>
                <div class="dim-bar-container">
                    <div class="dim-bar" style="width:{width}%;background:{color};"></div>
                </div>
                <div class="dim-score">{score}</div>
            </div>''')
        
        qa_html = f'''<div class="panel">
            <div class="panel-title">QA Scorecard</div>
            <div class="qa-overall">
                <span class="score">{overall:.1f}</span>
                <span class="max">/ 5.0</span>
                <span class="formula">weighted formula</span>
            </div>
            {"".join(dim_rows)}
        </div>'''
        
        # Compliance flags
        flags = qa_data.get("compliance_flags", [])
        if flags:
            flag_cards = []
            for f in flags:
                sev = f.get("severity", "low")
                desc = f.get("description", "")
                flag_cards.append(f'''<div class="compliance-flag {sev}">
                    <span class="severity-label">{sev.upper()}</span>
                    {html_lib.escape(desc)}
                </div>''')
            qa_html += f'''<div class="panel">
                <div class="panel-title">Compliance Flags</div>
                {"".join(flag_cards)}
            </div>'''
    
    return f'''<div class="panel">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
            <span style="font-weight:700;font-size:1.1em;">{html_lib.escape(call_id)}</span>
            <span class="status-pill {pill_class}">{html_lib.escape(status)}</span>
        </div>
        <div style="font-size:0.85em;color:var(--text-muted);margin-bottom:16px;">
            {html_lib.escape(str(filename))} · {html_lib.escape(str(processed))}
        </div>
    </div>
    {qa_html}'''


def build_history_tab(get_calls_fn: Callable, get_detail_fn: Callable) -> dict[str, Any]:
    """Build the All MP3 History tab."""
    
    with gr.Tab("📋 All MP3 History"):
        with gr.Row():
            search_box = gr.Textbox(
                label="Search",
                placeholder="Search call ID, agent, department...",
                scale=3,
            )
            outcome_filter = gr.Dropdown(
                label="Outcome",
                choices=["All outcomes", "Completed", "Failed", "Flagged for review"],
                value="All outcomes",
                scale=1,
            )
        
        with gr.Row(equal_height=False):
            # LEFT: Call list
            with gr.Column(scale=1, min_width=320):
                call_list_html = gr.HTML(
                    value='<div style="text-align:center;color:var(--text-muted);padding:40px;">Click Refresh to load call history</div>',
                )
                with gr.Row():
                    prev_btn = gr.Button("← Prev", size="sm", scale=1)
                    page_display = gr.Textbox(value="1", label="Page", scale=1, interactive=True)
                    next_btn = gr.Button("Next →", size="sm", scale=1)
                
                refresh_btn = gr.Button("🔄 Refresh List", variant="secondary")
            
            # RIGHT: Detail panel
            with gr.Column(scale=2, min_width=400):
                call_selector = gr.Dropdown(
                    label="Select Call ID to view details",
                    choices=[],
                    interactive=True,
                )
                detail_html = gr.HTML(
                    value='<div style="text-align:center;color:var(--text-muted);padding:60px;">Select a call to view details</div>',
                )
        
        # State
        current_page = gr.State(1)
        current_calls = gr.State([])
        
        def load_calls(search, outcome, page_num):
            page = max(1, int(page_num) if page_num else 1)
            calls, total = get_calls_fn(search, outcome, page)
            list_html = _render_call_list(calls, total, page, 10)
            call_ids = [c["call_id"] for c in calls]
            return list_html, gr.update(choices=call_ids, value=None), str(page), page, calls
        
        def go_prev(search, outcome, page_num):
            page = max(1, int(page_num) - 1) if page_num else 1
            return load_calls(search, outcome, page)
        
        def go_next(search, outcome, page_num):
            page = int(page_num) + 1 if page_num else 2
            return load_calls(search, outcome, page)
        
        def show_detail(call_id):
            if not call_id:
                return '<div style="text-align:center;color:var(--text-muted);padding:60px;">Select a call to view details</div>'
            detail = get_detail_fn(call_id)
            return _render_detail(detail)
        
        # Wire events
        refresh_btn.click(
            fn=load_calls,
            inputs=[search_box, outcome_filter, page_display],
            outputs=[call_list_html, call_selector, page_display, current_page, current_calls],
        )
        
        prev_btn.click(
            fn=go_prev,
            inputs=[search_box, outcome_filter, page_display],
            outputs=[call_list_html, call_selector, page_display, current_page, current_calls],
        )
        
        next_btn.click(
            fn=go_next,
            inputs=[search_box, outcome_filter, page_display],
            outputs=[call_list_html, call_selector, page_display, current_page, current_calls],
        )
        
        call_selector.change(
            fn=show_detail,
            inputs=[call_selector],
            outputs=[detail_html],
        )
    
    return {}
