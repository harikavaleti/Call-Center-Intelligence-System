"""
Call Center Intelligence System — Application Entrypoint.

Loads config, initializes the database, pre-loads the Whisper singleton,
compiles the LangGraph workflow, and launches the Gradio interface.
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
from src.ui.app_builder import build_app
from src.ui.theme import THEME_CSS

config = load_config()
db_engine = get_engine(config.db_path)
init_db(db_engine)

logger.info(f"Whisper model size: {config.whisper_model_size}")
workflow = compile_workflow(db_engine)
audit_logger = AuditLogger(db_engine)

demo = build_app(workflow, db_engine)

if __name__ == "__main__":
    server = "0.0.0.0" if os.environ.get("SPACE_ID") else "127.0.0.1"
    demo.launch(server_name=server, server_port=7860, share=False, css=THEME_CSS)
