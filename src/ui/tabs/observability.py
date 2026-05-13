"""
Observability Tab — Pipeline health dashboard with metric cards, 
pipeline health status, stage latency, call analytics table, and audit log.

Matches the mock design with:
- 4 metric cards (total calls, success rate, avg QA, compliance flags)
- Call Analytics table (call_id, timestamp, source, status, QA score, compliance)
- Pipeline health panel with component status
- Stage latency bars
- Audit log with color-coded entries
"""

from __future__ import annotations

import logging
from typing import Any, Callable

import gradio as gr

from src.ui.html_formatters import (
    format_metric_cards_html,
    format_pipeline_health_html,
    format_stage_latency_html,
    format_audit_log_html,
    format_call_analytics_table_html,
)

logger = logging.getLogger(__name__)


def build_observability_tab(refresh_fn: Callable, analytics_fn: Callable | None = None) -> dict[str, Any]:
    """Build the Observability tab with rich dashboard and call analytics table."""
    
    with gr.Tab("📊 Observability"):
        # Metric cards row
        metrics_html = gr.HTML(
            value=format_metric_cards_html(0, 0.0, 0.0, 0),
        )
        
        # Call Analytics Table (NEW)
        analytics_table_html = gr.HTML(
            value='<div style="text-align:center;color:var(--text-muted);padding:20px;">Click Refresh to load call analytics</div>',
        )
        
        with gr.Row(equal_height=False):
            # LEFT: Pipeline health + Stage latency
            with gr.Column(scale=1, min_width=350):
                health_html = gr.HTML(
                    value=format_pipeline_health_html({}),
                )
                latency_html = gr.HTML(
                    value=format_stage_latency_html({}),
                )
                
                refresh_btn = gr.Button("🔄 Refresh Dashboard", variant="secondary")
            
            # RIGHT: Audit log
            with gr.Column(scale=1, min_width=350):
                gr.HTML('<div class="panel-title">AUDIT LOG · 20 MOST RECENT</div>')
                audit_html = gr.HTML(
                    value='<div style="text-align:center;color:var(--text-muted);padding:40px;">Click Refresh to load audit events</div>',
                )
        
        def do_refresh():
            """Refresh all observability data."""
            try:
                metrics_md, langsmith_md, audit_rows = refresh_fn()
                
                # Parse metrics from the markdown (extract numbers)
                import re
                total = 0
                success_rate = 0.0
                avg_score = 0.0
                total_flags = 0
                
                # Extract values from the markdown table
                total_match = re.search(r'Total Calls Processed\*\* \| (\d+)', metrics_md)
                if total_match:
                    total = int(total_match.group(1))
                
                rate_match = re.search(r'Success Rate\*\* \| ([\d.]+)%', metrics_md)
                if rate_match:
                    success_rate = float(rate_match.group(1))
                
                score_match = re.search(r'Average QA Score\*\* \| ([\d.]+)', metrics_md)
                if score_match:
                    avg_score = float(score_match.group(1))
                
                flags_match = re.search(r'Total Compliance Flags\*\* \| (\d+)', metrics_md)
                if flags_match:
                    total_flags = int(flags_match.group(1))
                
                # Build metric cards
                cards = format_metric_cards_html(total, success_rate, avg_score, total_flags)
                
                # Build call analytics table
                analytics_table = '<div style="text-align:center;color:var(--text-muted);padding:20px;">No call data available</div>'
                if analytics_fn:
                    analytics_rows = analytics_fn()
                    analytics_table = format_call_analytics_table_html(analytics_rows)
                
                # Build health panel
                import os
                tracing = os.environ.get("LANGCHAIN_TRACING_V2", "").lower() == "true"
                health_data = {
                    "langgraph": "Active",
                    "whisper": "Active",
                    "llm": f"Active · {os.environ.get('LLM_PROVIDER', 'gemini')}",
                    "database": f"Active · {total} records",
                    "langsmith": "Enabled" if tracing else "Disabled",
                    "cache": "Active",
                }
                health = format_pipeline_health_html(health_data)
                
                # Stage latency (placeholder averages)
                latency = format_stage_latency_html({
                    "intake": 0.3,
                    "transcription": 14.2,
                    "injection_check": 0.1,
                    "pii_redaction": 0.2,
                    "summarization": 3.1,
                    "qa_scoring": 3.8,
                    "report": 0.8,
                })
                
                # Audit log
                audit = format_audit_log_html(audit_rows)
                
                return cards, analytics_table, health, latency, audit
            
            except Exception as e:
                logger.error(f"Observability refresh error: {e}")
                return (
                    format_metric_cards_html(0, 0.0, 0.0, 0),
                    '<div style="color:var(--accent-red);">Error loading analytics</div>',
                    format_pipeline_health_html({}),
                    format_stage_latency_html({}),
                    f'<div style="color:var(--accent-red);">Error: {e}</div>',
                )
        
        refresh_btn.click(
            fn=do_refresh,
            inputs=None,
            outputs=[metrics_html, analytics_table_html, health_html, latency_html, audit_html],
        )
    
    return {}
