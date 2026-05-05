"""
Call Center Intelligence System — Application Entrypoint.

Thin ~36-line entrypoint that:
1. Loads configuration from environment
2. Initializes the database
3. Pre-loads the Whisper model singleton
4. Compiles the LangGraph workflow
5. Builds and launches the Gradio interface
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
from src.services.observability import get_observability_dashboard

import gradio as gr
from src.ui.tabs.analyze import build_analyze_tab
from src.ui.tabs.observability import build_observability_tab

config = load_config()
db_engine = get_engine(config.db_path)
init_db(db_engine)

logger.info(f"Whisper model size: {config.whisper_model_size}")
workflow = compile_workflow(config, db_engine)
audit_logger = AuditLogger(db_engine)

def _process(audio, caller_id, department):
    return process_call(audio, caller_id, department, workflow, db_engine)

def _refresh():
    return get_observability_dashboard(db_engine)

with gr.Blocks(title="Call Center Intelligence System", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🎯 Call Center Intelligence System\n*AI-Powered Multi-Agent Analysis Pipeline*")
    build_analyze_tab(_process)
    build_observability_tab(_refresh)

if __name__ == "__main__":
    server = "0.0.0.0" if os.environ.get("SPACE_ID") else "127.0.0.1"
    demo.launch(server_name=server, server_port=7860, share=False)
