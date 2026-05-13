"""
Call Center Intelligence System — Application Entrypoint.

Thin entrypoint that:
1. Loads configuration from environment
2. Initializes the database
3. Pre-loads the Whisper model singleton
4. Compiles the LangGraph workflow
5. Builds and launches the Gradio interface with themed UI
"""

import logging
import os

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

from src.utils.config import load_config
from src.database.connection import get_engine, init_db
from src.graph.workflow import compile_workflow
from src.security.audit import AuditLogger
from src.services.pipeline import process_call
from src.services.observability import get_observability_dashboard, get_call_analytics_table
from src.services.history import get_all_calls, get_call_detail

import gradio as gr
from src.ui.theme import THEME_CSS
from src.ui.tabs.analyze import build_analyze_tab
from src.ui.tabs.history import build_history_tab
from src.ui.tabs.observability import build_observability_tab

config = load_config()
db_engine = get_engine(config.db_path)
init_db(db_engine)

logger.info(f"Whisper model size: {config.whisper_model_size}")
workflow = compile_workflow(db_engine)
audit_logger = AuditLogger(db_engine)


def _process(audio, caller_id, department):
    return process_call(audio, caller_id, department, workflow, db_engine)


def _refresh():
    return get_observability_dashboard(db_engine)


def _get_calls(search="", outcome="All outcomes", page=1):
    return get_all_calls(db_engine, search, outcome, page)


def _get_detail(call_id):
    return get_call_detail(db_engine, call_id)


with gr.Blocks(title="Call Center Intelligence System") as demo:
    # Header with theme toggle
    gr.HTML("""
    <div class="app-header">
        <div>
            <h1>🎯 Call Center Intelligence System</h1>
            <p class="subtitle">AI-powered call quality analysis</p>
        </div>
        <button class="theme-toggle" onclick="document.body.classList.toggle('light');document.body.classList.toggle('dark');">🌙 / ☀️</button>
    </div>
    """)
    
    build_analyze_tab(_process)
    build_history_tab(_get_calls, _get_detail)
    build_observability_tab(_refresh, analytics_fn=lambda: get_call_analytics_table(db_engine))

if __name__ == "__main__":
    server = "0.0.0.0" if os.environ.get("SPACE_ID") else "127.0.0.1"
    demo.launch(server_name=server, server_port=7860, share=False, css=THEME_CSS)
