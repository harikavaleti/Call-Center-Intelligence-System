"""
HTML Formatters — Rich HTML rendering for Gradio UI components.

Generates styled HTML for:
- Chat-bubble transcript (Agent green, Customer amber, PII yellow badges)
- Pipeline progress tracker (7 stages with timing)
- QA scorecard with horizontal bars
- Compliance flag cards
- Metric cards for observability
- Audit log entries
"""

from __future__ import annotations

import re
import html as html_lib
from typing import Any


def secs_to_mmss(seconds: float) -> str:
    """Convert seconds to MM:SS format."""
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


def _highlight_pii(text: str) -> str:
    """Wrap [REDACTED_*] placeholders in yellow PII badges."""
    escaped = html_lib.escape(text)
    return re.sub(
        r'\[REDACTED_(\w+)\]',
        r'<span class="pii-badge">[REDACTED_\1]</span>',
        escaped,
    )


def format_transcript_html(segments: list[Any], duration: float = 0, pii_count: int = 0) -> str:
    """
    Render transcript segments as chat bubbles.
    
    Agent = green bubble (left-aligned)
    Customer = amber bubble (right-aligned)
    PII placeholders = yellow badges
    """
    if not segments:
        return '<div style="text-align:center;color:var(--text-muted);padding:40px;">No transcript available</div>'
    
    bubbles = []
    for seg in segments:
        speaker = getattr(seg, 'speaker', 'Agent') or 'Agent'
        start = getattr(seg, 'start', 0)
        text = getattr(seg, 'text', '')
        confidence = getattr(seg, 'confidence', 1.0)
        
        css_class = 'agent' if speaker.lower() == 'agent' else 'customer'
        ts = secs_to_mmss(start)
        highlighted_text = _highlight_pii(text)
        
        conf_marker = ''
        if confidence < 0.5:
            conf_marker = ' <span style="opacity:0.5;font-size:0.8em;">[LOW CONF]</span>'
        
        bubble = f'''<div class="chat-bubble {css_class}">
            <div class="chat-speaker">{html_lib.escape(speaker)} <span class="timestamp">· {ts}</span></div>
            <div>{highlighted_text}{conf_marker}</div>
        </div>'''
        bubbles.append(bubble)
    
    # Stats footer
    seg_count = len(segments)
    dur_str = secs_to_mmss(duration) if duration > 0 else "N/A"
    stats = f'— {dur_str} · {seg_count} segments'
    if pii_count > 0:
        stats += f' · {pii_count} PII items redacted'
    stats += ' —'
    
    return f'''<div class="chat-container">
        {"".join(bubbles)}
    </div>
    <div class="transcript-stats">{stats}</div>'''


def format_pipeline_progress_html(stage_timings: dict[str, float] | None, status: str = "completed") -> str:
    """
    Render pipeline progress with stage names and timing.
    
    stage_timings: dict mapping stage name to seconds elapsed
    """
    stages = [
        ("Intake & Validation", "intake"),
        ("Transcription", "transcription"),
        ("Injection Detection", "injection_check"),
        ("PII Redaction", "pii_redaction"),
        ("Summarization", "summarization"),
        ("QA Scoring", "qa_scoring"),
        ("Report Generation", "report"),
    ]
    
    timings = stage_timings or {}
    completed_count = sum(1 for _, key in stages if key in timings)
    total = len(stages)
    
    # Track whether we've found the first failed stage
    found_failure = False
    
    rows = []
    for name, key in stages:
        if key in timings:
            dot_class = "green"
            val = timings[key]
            time_str = f"{val:.1f}s" if val > 0 else "✓"
        elif status == "failed" and not found_failure:
            dot_class = "red"
            time_str = "✗"
            found_failure = True  # Only mark the first missing stage as red
        elif status == "failed" and found_failure:
            dot_class = "gray"
            time_str = ""
        else:
            dot_class = "gray"
            time_str = ""
        
        rows.append(f'''<div class="pipeline-stage">
            <div class="dot {dot_class}"></div>
            <div class="name">{name}</div>
            <div class="time">{time_str}</div>
        </div>''')
    
    status_label = "Completed" if status == "completed" else "Processing" if status == "running" else status.replace("_", " ").title()
    
    return f'''<div class="pipeline-progress">
        <div class="pipeline-header">
            <span class="label">{status_label}</span>
            <span class="count">{completed_count} / {total} stages</span>
        </div>
        {"".join(rows)}
    </div>'''


def format_qa_html(qa_scores: Any) -> str:
    """
    Render QA scorecard with horizontal colored bars.
    
    Shows overall score prominently, then per-dimension bars.
    """
    if qa_scores is None:
        return '<div style="text-align:center;color:var(--text-muted);padding:40px;">No QA scores available</div>'
    
    overall = getattr(qa_scores, 'overall_score', 0)
    dimensions = getattr(qa_scores, 'dimensions', [])
    
    # Dimension display config: (label with weight, key)
    dim_config = {
        "problem_resolution": ("Resolution (30%)", 0.30),
        "empathy": ("Empathy (20%)", 0.20),
        "compliance": ("Compliance (20%)", 0.20),
        "professionalism": ("Professionalism (15%)", 0.15),
        "communication_clarity": ("Clarity (15%)", 0.15),
    }
    
    dim_rows = []
    for dim in dimensions:
        dim_name = getattr(dim, 'dimension', '')
        score = getattr(dim, 'score', 0)
        label_info = dim_config.get(dim_name, (dim_name.replace("_", " ").title(), 0))
        label = label_info[0]
        
        # Color based on score
        if score >= 4:
            bar_color = "var(--bar-green)"
        elif score >= 3:
            bar_color = "var(--bar-amber)"
        else:
            bar_color = "var(--bar-red)"
        
        width_pct = (score / 5) * 100
        
        dim_rows.append(f'''<div class="qa-dimension">
            <div class="dim-label">{html_lib.escape(label)}</div>
            <div class="dim-bar-container">
                <div class="dim-bar" style="width:{width_pct}%;background:{bar_color};"></div>
            </div>
            <div class="dim-score">{score}</div>
        </div>''')
    
    return f'''<div class="panel">
        <div class="panel-title">QA Scorecard</div>
        <div class="qa-overall">
            <span class="score">{overall:.1f}</span>
            <span class="max">/ 5.0</span>
            <span class="formula">weighted formula</span>
        </div>
        {"".join(dim_rows)}
    </div>'''


def format_compliance_html(qa_scores: Any) -> str:
    """Render compliance flags as color-coded cards."""
    if qa_scores is None:
        return '<div style="text-align:center;color:var(--text-muted);padding:40px;">No compliance data available</div>'
    
    flags = getattr(qa_scores, 'compliance_flags', [])
    
    if not flags:
        return '''<div class="panel">
            <div class="panel-title">Compliance Flags</div>
            <div style="color:var(--accent-green);padding:12px;">✅ No compliance issues detected</div>
        </div>'''
    
    flag_cards = []
    for flag in flags:
        severity = getattr(flag, 'severity', 'low')
        description = getattr(flag, 'description', '')
        ts_ref = getattr(flag, 'timestamp_ref', '')
        
        ts_str = f' — {html_lib.escape(ts_ref)}' if ts_ref else ''
        
        flag_cards.append(f'''<div class="compliance-flag {severity}">
            <span class="severity-label">{severity.upper()}</span>
            {html_lib.escape(description)}{ts_str}
        </div>''')
    
    return f'''<div class="panel">
        <div class="panel-title">Compliance Flags</div>
        {"".join(flag_cards)}
    </div>'''


def format_summary_html(summary: Any) -> str:
    """Render summary as structured HTML."""
    if summary is None:
        return '<div style="text-align:center;color:var(--text-muted);padding:40px;">No summary available</div>'
    
    purpose = html_lib.escape(getattr(summary, 'call_purpose', 'N/A'))
    resolution = getattr(summary, 'resolution_status', 'N/A')
    if hasattr(resolution, 'value'):
        resolution = resolution.value
    sentiment = html_lib.escape(getattr(summary, 'sentiment_trajectory', 'N/A'))
    
    # Key discussion points
    points = getattr(summary, 'key_discussion_points', [])
    points_html = ""
    if points:
        items = "".join(f"<li>{html_lib.escape(str(p))}</li>" for p in points)
        points_html = f'<div style="margin:10px 0;"><strong>Key Discussion Points:</strong><ul style="margin:4px 0;padding-left:20px;">{items}</ul></div>'
    
    # Action items
    actions = getattr(summary, 'action_items', [])
    actions_html = ""
    if actions:
        action_items = []
        for a in actions:
            if hasattr(a, 'description'):
                owner = getattr(a, 'owner', '')
                desc = html_lib.escape(a.description)
                owner_str = f' <span style="color:var(--text-muted);">({html_lib.escape(owner)})</span>' if owner else ''
                action_items.append(f"<li>{desc}{owner_str}</li>")
            else:
                action_items.append(f"<li>{html_lib.escape(str(a))}</li>")
        actions_html = f'<div style="margin:10px 0;"><strong>Action Items:</strong><ul style="margin:4px 0;padding-left:20px;">{"".join(action_items)}</ul></div>'
    
    # Entities
    entities = getattr(summary, 'entities', [])
    entities_html = ""
    if entities:
        ent_items = []
        for e in entities:
            if hasattr(e, 'name'):
                ent_items.append(f'<span class="status-pill completed">{html_lib.escape(e.name)}</span>')
            else:
                ent_items.append(f'<span class="status-pill completed">{html_lib.escape(str(e))}</span>')
        entities_html = f'<div style="margin:10px 0;"><strong>Entities:</strong> {"  ".join(ent_items)}</div>'
    
    # Resolution pill
    res_class = "completed" if resolution == "resolved" else "failed" if resolution == "escalated" else "flagged"
    
    return f'''<div class="panel">
        <div class="panel-title">Call Summary</div>
        <div style="margin-bottom:12px;">
            <strong>Purpose:</strong> {purpose}
        </div>
        <div style="margin-bottom:8px;">
            <strong>Resolution:</strong> <span class="status-pill {res_class}">{html_lib.escape(str(resolution))}</span>
        </div>
        <div style="margin-bottom:8px;">
            <strong>Sentiment:</strong> {sentiment}
        </div>
        {points_html}
        {actions_html}
        {entities_html}
    </div>'''


def format_call_detail_html(call_data: dict) -> str:
    """Render call detail panel for history tab."""
    call_id = call_data.get("call_id", "N/A")
    status = call_data.get("status", "N/A")
    filename = call_data.get("audio_filename", "N/A")
    processed_at = call_data.get("processed_at", "N/A")
    
    status_class = "completed" if status == "completed" else "failed" if status == "failed" else "flagged"
    
    return f'''<div class="panel">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;">
            <span style="font-weight:700;font-size:1.1em;">{html_lib.escape(call_id)}</span>
            <span class="status-pill {status_class}">{html_lib.escape(status)}</span>
        </div>
        <div style="font-size:0.85em;color:var(--text-muted);margin-bottom:12px;">
            {html_lib.escape(str(filename))} · {html_lib.escape(str(processed_at))}
        </div>
    </div>'''


def format_metric_cards_html(total: int, success_rate: float, avg_score: float, total_flags: int) -> str:
    """Render 4 metric cards for observability dashboard."""
    return f'''<div class="metric-cards">
        <div class="metric-card">
            <div class="metric-value">{total}</div>
            <div class="metric-label">Total calls processed</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{success_rate:.1f}%</div>
            <div class="metric-label">Success rate</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{avg_score:.2f}</div>
            <div class="metric-label">Avg QA score</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{total_flags}</div>
            <div class="metric-label">Compliance flags</div>
        </div>
    </div>'''


def format_audit_log_html(audit_rows: list[list[str]]) -> str:
    """Render audit log entries with color-coded borders."""
    if not audit_rows:
        return '<div style="color:var(--text-muted);padding:20px;text-align:center;">No audit events yet</div>'
    
    entries = []
    for row in audit_rows:
        ts = row[0] if len(row) > 0 else ""
        call_id = row[1] if len(row) > 1 else ""
        action = row[2] if len(row) > 2 else ""
        details = row[3] if len(row) > 3 else ""
        
        # Determine color class
        css_class = ""
        if "injection" in action.lower():
            css_class = "injection"
        elif "completed" in action.lower():
            css_class = "completed"
        elif "failed" in action.lower() or "error" in action.lower():
            css_class = "failed"
        elif "flagged" in action.lower() or "supervisor" in action.lower():
            css_class = "flagged"
        
        # Extract just time portion
        time_str = ts.split(" ")[-1] if " " in ts else ts
        
        entries.append(f'''<div class="audit-entry {css_class}">
            <div class="audit-time">{html_lib.escape(time_str)}</div>
            <div class="audit-desc">
                <strong>{html_lib.escape(action)}</strong><br>
                <span class="audit-detail">{html_lib.escape(call_id)}</span>
                {f'<br><span class="audit-detail">{html_lib.escape(details)}</span>' if details else ''}
            </div>
        </div>''')
    
    return f'''<div style="max-height:500px;overflow-y:auto;">{"".join(entries)}</div>'''


def format_pipeline_health_html(health_data: dict) -> str:
    """Render pipeline health status panel."""
    components = [
        ("LangGraph pipeline", health_data.get("langgraph", "Active")),
        ("faster-whisper", health_data.get("whisper", "Active")),
        ("LLM Provider", health_data.get("llm", "Active")),
        ("SQLite database", health_data.get("database", "Active")),
        ("LangSmith tracing", health_data.get("langsmith", "Disabled")),
        ("SHA-256 cache", health_data.get("cache", "Active")),
    ]
    
    rows = []
    for name, status in components:
        dot_class = "healthy" if "active" in status.lower() or "enabled" in status.lower() else "degraded" if "degraded" in status.lower() else "down" if "disabled" in status.lower() or "error" in status.lower() else "healthy"
        rows.append(f'''<div class="health-row">
            <div class="health-dot {dot_class}"></div>
            <div class="health-name">{html_lib.escape(name)}</div>
            <div class="health-status">{html_lib.escape(status)}</div>
        </div>''')
    
    return f'''<div class="panel">
        <div class="panel-title">Pipeline Health</div>
        {"".join(rows)}
    </div>'''


def format_call_analytics_table_html(rows: list[dict]) -> str:
    """
    Render a Call Analytics table for the Observability tab.
    
    Each row contains: call_id, timestamp, status, qa_score, compliance info, source.
    """
    if not rows:
        return '<div style="text-align:center;color:var(--text-muted);padding:20px;">No call records yet</div>'
    
    # Status pill helper
    status_labels = {
        "completed": ("Report generated", "completed"),
        "failed": ("Error", "failed"),
        "flagged_for_review": ("Supervisor review", "flagged"),
    }
    
    def _pill(status: str) -> str:
        label, css = status_labels.get(status, (status.replace("_", " ").title(), "flagged"))
        return f'<span class="status-pill {css}" style="font-size:0.75em;">{label}</span>'
    
    def _source_badge(source: str) -> str:
        if source == "microphone":
            return '<span title="Recorded" style="font-size:0.9em;">🎤</span>'
        return '<span title="Uploaded" style="font-size:0.9em;">📁</span>'
    
    def _compliance_badge(count: int, max_severity: str) -> str:
        if count == 0:
            return '<span style="color:var(--accent-green);font-size:0.85em;">✅ None</span>'
        sev_colors = {
            "critical": "var(--accent-red)",
            "high": "var(--bar-red)",
            "medium": "var(--bar-amber)",
            "low": "var(--text-muted)",
        }
        color = sev_colors.get(max_severity, "var(--text-muted)")
        return f'<span style="color:{color};font-weight:600;font-size:0.85em;">{count} ({max_severity})</span>'
    
    header = '''<tr>
        <th style="text-align:left;padding:8px 10px;border-bottom:2px solid var(--border);">Call ID</th>
        <th style="text-align:left;padding:8px 10px;border-bottom:2px solid var(--border);">Timestamp</th>
        <th style="text-align:center;padding:8px 10px;border-bottom:2px solid var(--border);">Source</th>
        <th style="text-align:center;padding:8px 10px;border-bottom:2px solid var(--border);">Status</th>
        <th style="text-align:center;padding:8px 10px;border-bottom:2px solid var(--border);">QA Score</th>
        <th style="text-align:center;padding:8px 10px;border-bottom:2px solid var(--border);">Compliance</th>
    </tr>'''
    
    body_rows = []
    for r in rows:
        call_id = r.get("call_id", "N/A")
        ts = r.get("processed_at", "N/A")
        # Truncate timestamp to date + time
        ts_short = ts[:19] if len(ts) >= 19 else ts
        status = r.get("status", "N/A")
        qa_score = r.get("qa_score")
        compliance_count = r.get("compliance_count", 0)
        max_severity = r.get("max_severity", "")
        source = r.get("input_source", "upload")
        
        # QA score with color
        if qa_score is not None:
            score_color = "var(--bar-green)" if qa_score >= 4 else "var(--bar-amber)" if qa_score >= 3 else "var(--bar-red)"
            score_html = f'<span style="color:{score_color};font-weight:700;">{qa_score:.1f}</span>'
        else:
            score_html = '<span style="color:var(--text-muted);">—</span>'
        
        body_rows.append(f'''<tr style="border-bottom:1px solid var(--border);">
            <td style="padding:6px 10px;font-family:monospace;font-size:0.82em;">{html_lib.escape(call_id[:16])}…</td>
            <td style="padding:6px 10px;font-size:0.82em;">{html_lib.escape(ts_short)}</td>
            <td style="padding:6px 10px;text-align:center;">{_source_badge(source)}</td>
            <td style="padding:6px 10px;text-align:center;">{_pill(status)}</td>
            <td style="padding:6px 10px;text-align:center;">{score_html}</td>
            <td style="padding:6px 10px;text-align:center;">{_compliance_badge(compliance_count, max_severity)}</td>
        </tr>''')
    
    return f'''<div class="panel">
        <div class="panel-title">CALL ANALYTICS · RECENT 20</div>
        <div style="overflow-x:auto;">
            <table style="width:100%;border-collapse:collapse;">
                {header}
                {"".join(body_rows)}
            </table>
        </div>
    </div>'''


def format_stage_latency_html(latency_data: dict[str, float]) -> str:
    """Render stage latency bars."""
    stages = [
        ("Intake & validation", "intake"),
        ("Transcription", "transcription"),
        ("Injection detection", "injection_check"),
        ("PII redaction", "pii_redaction"),
        ("Summarization", "summarization"),
        ("QA scoring", "qa_scoring"),
        ("Report generation", "report"),
    ]
    
    max_val = max(latency_data.values()) if latency_data else 1
    
    rows = []
    for label, key in stages:
        val = latency_data.get(key, 0)
        width_pct = (val / max_val * 100) if max_val > 0 else 0
        
        rows.append(f'''<div class="qa-dimension">
            <div class="dim-label">{label}</div>
            <div class="dim-bar-container">
                <div class="dim-bar" style="width:{width_pct}%;background:var(--bar-blue);"></div>
            </div>
            <div class="dim-score">{val:.1f}s</div>
        </div>''')
    
    return f'''<div class="panel">
        <div class="panel-title">Stage Latency — Avg Seconds</div>
        {"".join(rows)}
    </div>'''
