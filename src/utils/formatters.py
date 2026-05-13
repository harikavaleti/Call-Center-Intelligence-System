"""
Display Formatters — Convert data models to human-readable markdown.

These formatters produce the markdown that appears in the Gradio UI:
- secs_to_mmss(): Converts float seconds to "MM:SS" string
- format_summary(): Renders SummaryResult as markdown with sections
- format_qa(): Renders QAScoreResult as markdown with scores and flags

WHY SEPARATE FORMATTERS?
Keeps display logic out of the agents. Agents produce typed data;
formatters render it. This separation means we can change the UI
display without touching any pipeline logic.
"""

from __future__ import annotations

from typing import Any


def secs_to_mmss(seconds: float) -> str:
    """
    Convert float seconds to MM:SS string.
    
    Examples:
        secs_to_mmss(0.0)   → "00:00"
        secs_to_mmss(90.0)  → "01:30"
        secs_to_mmss(3661)  → "61:01"
    """
    if seconds < 0:
        seconds = 0.0
    total_secs = int(seconds)
    minutes = total_secs // 60
    secs = total_secs % 60
    return f"{minutes:02d}:{secs:02d}"


def format_summary(data: dict[str, Any] | Any) -> str:
    """
    Format a SummaryResult (or dict) as readable markdown.
    
    Sections:
    - Call Purpose
    - Key Discussion Points (bulleted list)
    - Action Items (with owner and deadline)
    - Resolution Status
    - Sentiment Trajectory
    - Entities (if any)
    """
    # Handle both Pydantic model and dict
    if hasattr(data, "model_dump"):
        d = data.model_dump()
    elif isinstance(data, dict):
        d = data
    else:
        return "⚠️ No summary data available."
    
    parts: list[str] = []
    
    # Call Purpose
    purpose = d.get("call_purpose", "N/A")
    parts.append(f"## 📞 Call Purpose\n{purpose}")
    
    # Key Discussion Points
    points = d.get("key_discussion_points", [])
    if points:
        items = "\n".join(f"- {p}" for p in points)
        parts.append(f"## 📋 Key Discussion Points\n{items}")
    
    # Action Items
    actions = d.get("action_items", [])
    if actions:
        items_list = []
        for a in actions:
            if isinstance(a, dict):
                desc = a.get("description", "N/A")
                owner = a.get("owner", "N/A")
                deadline = a.get("deadline")
                line = f"- **{owner}**: {desc}"
                if deadline:
                    line += f" *(by {deadline})*"
                items_list.append(line)
            else:
                items_list.append(f"- {a}")
        parts.append(f"## ✅ Action Items\n" + "\n".join(items_list))
    else:
        parts.append("## ✅ Action Items\nNo action items identified.")
    
    # Resolution Status
    status = d.get("resolution_status", "N/A")
    status_icon = {"resolved": "✅", "unresolved": "❌", "escalated": "⬆️"}.get(
        str(status).lower(), "❓"
    )
    parts.append(f"## {status_icon} Resolution Status\n**{str(status).title()}**")
    
    # Sentiment Trajectory
    sentiment = d.get("sentiment_trajectory", "N/A")
    parts.append(f"## 💭 Sentiment Trajectory\n{sentiment}")
    
    # Entities
    entities = d.get("entities", [])
    if entities:
        entity_items = []
        for e in entities:
            if isinstance(e, dict):
                name = e.get("name", "N/A")
                etype = e.get("entity_type", "N/A")
                entity_items.append(f"- **{name}** ({etype})")
            else:
                entity_items.append(f"- {e}")
        parts.append(f"## 🏷️ Entities\n" + "\n".join(entity_items))
    
    return "\n\n".join(parts)


def format_qa(data: dict[str, Any] | Any) -> str:
    """
    Format a QAScoreResult (or dict) as readable markdown.
    
    Sections:
    - Overall Score (with star rating)
    - Per-Dimension Scores with justifications
    - Compliance Flags with severity icons
    """
    # Handle both Pydantic model and dict
    if hasattr(data, "model_dump"):
        d = data.model_dump()
    elif isinstance(data, dict):
        d = data
    else:
        return "⚠️ No QA scoring data available."
    
    parts: list[str] = []
    
    # Overall Score
    overall = d.get("overall_score", 0)
    stars = "⭐" * int(round(overall))
    parts.append(f"## 📊 Overall QA Score: {overall:.2f} / 5.00\n{stars}")
    
    # Per-Dimension Scores
    dimensions = d.get("dimensions", [])
    if dimensions:
        dim_parts = []
        
        # Weight lookup for display
        weight_map = {
            "problem_resolution": "30%",
            "problem resolution": "30%",
            "empathy": "20%",
            "compliance": "20%",
            "professionalism": "15%",
            "communication_clarity": "15%",
            "communication clarity": "15%",
        }
        
        # Handle both list of dicts/objects and dict-keyed formats
        if isinstance(dimensions, list):
            # dimensions is a list of QADimensionScore dicts
            for dim_item in dimensions:
                if isinstance(dim_item, dict):
                    dim_name = dim_item.get("dimension", "Unknown")
                    score = dim_item.get("score", "N/A")
                    justification = dim_item.get("justification", "No justification provided.")
                elif hasattr(dim_item, "dimension"):
                    dim_name = dim_item.dimension
                    score = dim_item.score
                    justification = dim_item.justification
                else:
                    continue
                
                dim_key = dim_name.lower().replace(" ", "_")
                weight = weight_map.get(dim_key, weight_map.get(dim_name.lower(), ""))
                weight_str = f" ({weight})" if weight else ""
                
                score_bar = "█" * int(score) + "░" * (5 - int(score)) if isinstance(score, (int, float)) else "░" * 5
                dim_parts.append(
                    f"### {dim_name}{weight_str}: {score}/5\n"
                    f"`{score_bar}`\n\n"
                    f"{justification}"
                )
        elif isinstance(dimensions, dict):
            # Legacy dict format: {"professionalism": {"score": 4, ...}}
            dim_order = [
                ("problem_resolution", "Problem Resolution", "30%"),
                ("empathy", "Empathy", "20%"),
                ("compliance", "Compliance", "20%"),
                ("professionalism", "Professionalism", "15%"),
                ("communication_clarity", "Communication Clarity", "15%"),
            ]
            for dim_key, dim_label, weight in dim_order:
                dim_data = dimensions.get(dim_key, {})
                if isinstance(dim_data, dict):
                    score = dim_data.get("score", "N/A")
                    justification = dim_data.get("justification", "No justification provided.")
                else:
                    score = "N/A"
                    justification = "No data."
                
                score_bar = "█" * int(score) + "░" * (5 - int(score)) if isinstance(score, (int, float)) else "░" * 5
                dim_parts.append(
                    f"### {dim_label} ({weight}): {score}/5\n"
                    f"`{score_bar}`\n\n"
                    f"{justification}"
                )
        
        if dim_parts:
            parts.append("## 📈 Dimension Scores\n\n" + "\n\n---\n\n".join(dim_parts))
    
    # Compliance Flags
    flags = d.get("compliance_flags", [])
    if flags:
        severity_icons = {
            "low": "ℹ️",
            "medium": "⚠️",
            "high": "🔶",
            "critical": "🔴",
        }
        
        flag_items = []
        for f in flags:
            if isinstance(f, dict):
                severity = f.get("severity", "low")
                icon = severity_icons.get(severity, "❓")
                desc = f.get("description", "N/A")
                ref = f.get("timestamp_ref", "")
                line = f"- {icon} **{severity.upper()}**: {desc}"
                if ref:
                    line += f" *(at {ref})*"
                flag_items.append(line)
        
        parts.append(f"## 🚩 Compliance Flags ({len(flags)})\n" + "\n".join(flag_items))
    else:
        parts.append("## ✅ Compliance\nNo compliance issues detected.")
    
    return "\n\n".join(parts)
