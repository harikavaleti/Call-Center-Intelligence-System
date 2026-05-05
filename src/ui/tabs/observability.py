"""
Observability Tab — Pipeline health dashboard.

Shows:
- Pipeline metrics (total calls, success rate, avg QA score)
- LangSmith integration status
- Recent audit log events table
- Manual refresh button
"""

from __future__ import annotations

import logging
from typing import Any, Callable

import gradio as gr

logger = logging.getLogger(__name__)


def build_observability_tab(refresh_fn: Callable) -> dict[str, Any]:
    """
    Build the Observability tab components.
    
    Args:
        refresh_fn: Function that returns (metrics_md, langsmith_md, audit_rows)
    
    Returns:
        Dict of component references
    """
    with gr.Tab("📊 Observability") as obs_tab:
        gr.Markdown("## Pipeline Health & Audit Log")
        
        refresh_btn = gr.Button("🔄 Refresh Dashboard", variant="secondary")
        
        with gr.Row():
            with gr.Column():
                metrics_md = gr.Markdown(value="*Loading metrics...*")
            with gr.Column():
                langsmith_md = gr.Markdown(value="*Loading LangSmith status...*")
        
        gr.Markdown("### 📜 Recent Audit Events (Last 20)")
        audit_table = gr.Dataframe(
            headers=["Timestamp", "Call ID", "Action", "Details"],
            datatype=["str", "str", "str", "str"],
            value=[],
            interactive=False,
        )
        
        def do_refresh():
            m, l, rows = refresh_fn()
            return m, l, rows
        
        # Auto-refresh on tab select
        obs_tab.select(
            fn=do_refresh,
            inputs=None,
            outputs=[metrics_md, langsmith_md, audit_table],
        )
        
        # Manual refresh button
        refresh_btn.click(
            fn=do_refresh,
            inputs=None,
            outputs=[metrics_md, langsmith_md, audit_table],
        )
    
    return {
        "metrics_md": metrics_md,
        "langsmith_md": langsmith_md,
        "audit_table": audit_table,
        "refresh_btn": refresh_btn,
    }
