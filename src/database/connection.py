"""
Database Connection Management — Engine, session factory, and session_scope.

WHY CONNECTION POOLING?
Opening a raw SQLite connection per request is wasteful and can cause
locking issues. Using a cached sessionmaker factory ensures sessions
are reused efficiently. The session_scope context manager handles
commit/rollback/close automatically.

WHY session_scope?
Without it, every database operation needs try/except/finally for
commit and rollback. session_scope centralizes this pattern so
callers just use `with session_scope(engine) as session:`.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from typing import Generator

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from src.database.models import Base

logger = logging.getLogger(__name__)

# Cache session factories by engine id to avoid creating duplicates
_session_factories: dict[int, sessionmaker] = {}


def get_engine(db_path: str | None = None) -> Engine:
    """
    Create a SQLAlchemy engine for SQLite.
    
    Args:
        db_path: Path to SQLite database file. Defaults to DB_PATH env var
                 or "data/calls.db".
    
    Returns:
        SQLAlchemy Engine instance.
    """
    db_path = db_path or os.getenv("DB_PATH", "data/calls.db")
    
    # Ensure the directory exists
    db_dir = os.path.dirname(db_path)
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)
    
    url = f"sqlite:///{db_path}"
    engine = create_engine(url, echo=False)
    
    # Optional: Add encryption key pragma if configured
    encryption_key = os.getenv("DB_ENCRYPTION_KEY")
    if encryption_key:
        @event.listens_for(engine, "connect")
        def set_pragma_key(dbapi_conn, connection_record):
            cursor = dbapi_conn.cursor()
            cursor.execute(f"PRAGMA key='{encryption_key}'")
            cursor.close()
    
    logger.info(f"Database engine created: {url}")
    return engine


def init_db(engine: Engine) -> None:
    """
    Create all tables if they don't exist.
    
    Safe to call multiple times — SQLAlchemy's create_all() is idempotent.
    """
    Base.metadata.create_all(engine)
    logger.info("Database tables initialized")


def get_session(engine: Engine) -> Session:
    """
    Get a session from the cached session factory.
    
    Uses a dict keyed by engine id to avoid creating duplicate factories.
    """
    engine_id = id(engine)
    if engine_id not in _session_factories:
        _session_factories[engine_id] = sessionmaker(bind=engine)
    return _session_factories[engine_id]()


@contextmanager
def session_scope(engine: Engine) -> Generator[Session, None, None]:
    """
    Context manager for database sessions.
    
    Auto-commits on success, rolls back on exception, always closes.
    
    Usage:
        with session_scope(engine) as session:
            session.add(record)
            # auto-commits when block exits normally
            # auto-rolls-back on exception
    """
    session = get_session(engine)
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
