"""Gradio application factory — wires services to UI tabs and returns the demo."""

import gradio as gr

from src.services.pipeline import process_call
from src.services.observability import get_observability_dashboard, get_call_analytics_table
from src.services.history import get_all_calls, get_call_detail
from src.ui.tabs.analyze import build_analyze_tab
from src.ui.tabs.history import build_history_tab
from src.ui.tabs.observability import build_observability_tab


def build_app(workflow, db_engine) -> gr.Blocks:
    """Build and return the fully wired Gradio Blocks application."""

    def _process(audio, caller_id, department):
        return process_call(audio, caller_id, department, workflow, db_engine)

    def _refresh():
        return get_observability_dashboard(db_engine)

    def _get_calls(search="", outcome="All outcomes", page=1):
        return get_all_calls(db_engine, search, outcome, page)

    def _get_detail(call_id):
        return get_call_detail(db_engine, call_id)

    with gr.Blocks(title="Call Center Intelligence System", fill_height=True) as demo:
        gr.HTML("""
        <div class="app-header">
            <div>
                <h1>🎯 Call Center Intelligence System</h1>
                <p class="subtitle">AI-powered call quality analysis</p>
            </div>
            <button class="theme-toggle"
                onclick="document.body.classList.toggle('light');document.body.classList.toggle('dark');">
                🌙 / ☀️
            </button>
        </div>
        """)
        build_analyze_tab(_process)
        build_history_tab(_get_calls, _get_detail)
        build_observability_tab(_refresh, analytics_fn=lambda: get_call_analytics_table(db_engine))

    return demo
