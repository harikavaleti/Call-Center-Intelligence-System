"""
History Service — Query call records for the All MP3 History tab.

Provides paginated, filterable access to all analyzed calls.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from sqlalchemy.engine import Engine
from sqlalchemy import func, desc

from src.database.connection import session_scope
from src.database.models import CallRecord

logger = logging.getLogger(__name__)


def get_all_calls(
    engine: Engine,
    search: str = "",
    outcome: str = "All outcomes",
    page: int = 1,
    per_page: int = 10,
) -> tuple[list[dict], int]:
    """
    Query call records with optional filters.
    
    Returns:
        Tuple of (list of call dicts, total count)
    """
    try:
        with session_scope(engine) as session:
            query = session.query(CallRecord)
            
            # Search filter
            if search and search.strip():
                search_term = f"%{search.strip()}%"
                query = query.filter(
                    CallRecord.call_id.like(search_term)
                    | CallRecord.audio_filename.like(search_term)
                )
            
            # Outcome filter
            if outcome and outcome != "All outcomes":
                status_map = {
                    "Completed": "completed",
                    "Failed": "failed",
                    "Flagged for review": "flagged_for_review",
                }
                status = status_map.get(outcome)
                if status:
                    query = query.filter(CallRecord.status == status)
            
            # Total count
            total = query.count()
            
            # Paginate
            offset = (page - 1) * per_page
            records = query.order_by(desc(CallRecord.processed_at)).offset(offset).limit(per_page).all()
            
            calls = []
            for r in records:
                qa_score = None
                compliance_count = 0
                if r.qa_scores_json:
                    try:
                        qa_data = json.loads(r.qa_scores_json)
                        qa_score = qa_data.get("overall_score")
                        compliance_count = len(qa_data.get("compliance_flags", []))
                    except (json.JSONDecodeError, TypeError):
                        pass
                
                calls.append({
                    "call_id": r.call_id,
                    "status": r.status,
                    "audio_filename": r.audio_filename,
                    "input_source": getattr(r, 'input_source', None) or "upload",
                    "processed_at": str(r.processed_at) if r.processed_at else "N/A",
                    "qa_score": qa_score,
                    "compliance_count": compliance_count,
                    "transcript_text": r.transcript_text,
                    "summary_json": r.summary_json,
                    "qa_scores_json": r.qa_scores_json,
                })
            
            return calls, total
    
    except Exception as e:
        logger.error(f"Error querying call history: {e}")
        return [], 0


def get_call_detail(engine: Engine, call_id: str) -> dict | None:
    """Get full detail for a single call."""
    try:
        with session_scope(engine) as session:
            record = session.query(CallRecord).filter(
                CallRecord.call_id == call_id
            ).first()
            
            if not record:
                return None
            
            result = {
                "call_id": record.call_id,
                "status": record.status,
                "audio_filename": record.audio_filename,
                "processed_at": str(record.processed_at) if record.processed_at else "N/A",
                "transcript_text": record.transcript_text,
            }
            
            # Parse summary
            if record.summary_json:
                try:
                    result["summary"] = json.loads(record.summary_json)
                except (json.JSONDecodeError, TypeError):
                    result["summary"] = None
            
            # Parse QA scores
            if record.qa_scores_json:
                try:
                    result["qa_scores"] = json.loads(record.qa_scores_json)
                except (json.JSONDecodeError, TypeError):
                    result["qa_scores"] = None
            
            return result
    
    except Exception as e:
        logger.error(f"Error getting call detail: {e}")
        return None
