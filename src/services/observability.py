"""
Observability Service — Dashboard metrics and audit log queries.

Provides pipeline health metrics for the Observability tab:
- Total calls processed (completed, failed, flagged)
- Success rate and average QA score
- Total compliance flags
- Recent audit log events
- LangSmith integration status
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from sqlalchemy.engine import Engine
from sqlalchemy import func

from src.database.connection import session_scope
from src.database.models import CallRecord, AuditLogEntry

logger = logging.getLogger(__name__)


def get_observability_dashboard(engine: Engine) -> tuple[str, str, list[list[str]]]:
    """
    Query all metrics in a single session and return formatted data.
    
    Returns:
        Tuple of (metrics_markdown, langsmith_markdown, audit_rows_list)
    """
    try:
        with session_scope(engine) as session:
            # Total calls by status
            total = session.query(func.count(CallRecord.id)).scalar() or 0
            completed = session.query(func.count(CallRecord.id)).filter(
                CallRecord.status == "completed"
            ).scalar() or 0
            failed = session.query(func.count(CallRecord.id)).filter(
                CallRecord.status == "failed"
            ).scalar() or 0
            flagged = session.query(func.count(CallRecord.id)).filter(
                CallRecord.status == "flagged_for_review"
            ).scalar() or 0
            
            # Success rate
            success_rate = (completed / total * 100) if total > 0 else 0.0
            
            # Average QA score
            avg_score = 0.0
            completed_records = session.query(CallRecord).filter(
                CallRecord.status == "completed",
                CallRecord.qa_scores_json.isnot(None),
            ).all()
            
            if completed_records:
                scores = []
                for record in completed_records:
                    try:
                        qa_data = json.loads(record.qa_scores_json)
                        score = qa_data.get("overall_score", 0)
                        if score > 0:
                            scores.append(score)
                    except (json.JSONDecodeError, TypeError):
                        pass
                if scores:
                    avg_score = sum(scores) / len(scores)
            
            # Total compliance flags
            total_flags = 0
            for record in completed_records:
                try:
                    qa_data = json.loads(record.qa_scores_json)
                    flags = qa_data.get("compliance_flags", [])
                    total_flags += len(flags)
                except (json.JSONDecodeError, TypeError):
                    pass
            
            # Total audit events
            total_audit = session.query(func.count(AuditLogEntry.id)).scalar() or 0
            
            # Recent audit events (20 most recent)
            recent_audits = session.query(AuditLogEntry).order_by(
                AuditLogEntry.timestamp.desc()
            ).limit(20).all()
            
            audit_rows = []
            for entry in recent_audits:
                ts = entry.timestamp.strftime("%Y-%m-%d %H:%M:%S") if entry.timestamp else "N/A"
                call_id = entry.call_id or "N/A"
                action = entry.action or "N/A"
                details = entry.details or ""
                if len(details) > 100:
                    details = details[:100] + "..."
                audit_rows.append([ts, call_id, action, details])
    
    except Exception as e:
        logger.error(f"Error querying observability data: {e}")
        total = completed = failed = flagged = 0
        success_rate = avg_score = 0.0
        total_flags = total_audit = 0
        audit_rows = []
    
    # Format metrics markdown
    metrics_md = f"""## 📊 Pipeline Health Dashboard

| Metric | Value |
|--------|-------|
| **Total Calls Processed** | {total} |
| **Completed** | ✅ {completed} |
| **Failed** | ❌ {failed} |
| **Flagged for Review** | ⚠️ {flagged} |
| **Success Rate** | {success_rate:.1f}% |
| **Average QA Score** | {avg_score:.2f} / 5.00 |
| **Total Compliance Flags** | {total_flags} |
| **Total Audit Events** | {total_audit} |
"""
    
    # LangSmith status
    tracing_enabled = os.environ.get("LANGCHAIN_TRACING_V2", "").lower() == "true"
    api_key_set = bool(os.environ.get("LANGCHAIN_API_KEY", ""))
    project = os.environ.get("LANGCHAIN_PROJECT", "call-center-intelligence")
    
    if tracing_enabled and api_key_set:
        langsmith_md = f"""## 🔍 LangSmith Tracing: **Enabled** ✅

**Project:** {project}

[Open LangSmith Dashboard →](https://smith.langchain.com/project/{project})

All pipeline invocations are being traced with full input/output logging,
token counts, and per-node latency metrics.
"""
    else:
        reasons = []
        if not tracing_enabled:
            reasons.append("LANGCHAIN_TRACING_V2 is not set to 'true'")
        if not api_key_set:
            reasons.append("LANGCHAIN_API_KEY is not set")
        
        langsmith_md = f"""## 🔍 LangSmith Tracing: **Disabled** ❌

{chr(10).join(f'- {r}' for r in reasons)}

To enable tracing, set these environment variables:
```
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your-key-here
LANGCHAIN_PROJECT={project}
```
"""
    
    return metrics_md, langsmith_md, audit_rows


def get_call_analytics_table(engine: Engine, limit: int = 20) -> list[dict]:
    """
    Query the most recent call records for the Call Analytics table.
    
    Returns a list of dicts with: call_id, processed_at, status, qa_score,
    compliance_count, max_severity, input_source.
    """
    try:
        with session_scope(engine) as session:
            records = session.query(CallRecord).order_by(
                CallRecord.processed_at.desc()
            ).limit(limit).all()
            
            rows = []
            for r in records:
                qa_score = None
                compliance_count = 0
                max_severity = ""
                
                if r.qa_scores_json:
                    try:
                        qa_data = json.loads(r.qa_scores_json)
                        qa_score = qa_data.get("overall_score")
                        flags = qa_data.get("compliance_flags", [])
                        compliance_count = len(flags)
                        if flags:
                            severity_order = {"critical": 4, "high": 3, "medium": 2, "low": 1}
                            max_severity = max(
                                (f.get("severity", "low") for f in flags),
                                key=lambda s: severity_order.get(s, 0),
                            )
                    except (json.JSONDecodeError, TypeError):
                        pass
                
                rows.append({
                    "call_id": r.call_id,
                    "processed_at": str(r.processed_at) if r.processed_at else "N/A",
                    "status": r.status,
                    "qa_score": qa_score,
                    "compliance_count": compliance_count,
                    "max_severity": max_severity,
                    "input_source": getattr(r, 'input_source', None) or "upload",
                })
            
            return rows
    
    except Exception as e:
        logger.error(f"Error querying call analytics: {e}")
        return []
