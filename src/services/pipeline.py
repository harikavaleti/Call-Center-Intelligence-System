"""
Pipeline Service — Bridge between Gradio UI and LangGraph workflow.

Handles:
- Converting Gradio audio input (numpy tuple) to AudioInput
- Invoking the compiled workflow
- Formatting results for display
- Managing temp file lifecycle with rolling cleanup
"""

from __future__ import annotations

import logging
import os
import tempfile
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import soundfile as sf

from src.graph.state import AudioInput, PipelineState
from src.utils.formatters import secs_to_mmss, format_summary, format_qa

logger = logging.getLogger(__name__)

# Rolling temp file cleanup
_temp_files: list[str] = []
MAX_TEMP_FILES = 50


@dataclass
class PipelineResult:
    """Result container for the Gradio UI."""
    status: str = "failed"
    transcript: str = ""
    summary_md: str = ""
    qa_md: str = ""
    pdf_path: str | None = None
    json_path: str | None = None
    error: str | None = None
    # Rich data for HTML rendering
    _segments: list = field(default_factory=list)
    _summary_obj: Any = None
    _qa_obj: Any = None
    _call_id: str = ""
    _duration: float = 0.0
    _pii_count: int = 0
    _stage_timings: dict = field(default_factory=dict)


def _cleanup_temp_files() -> None:
    """Remove oldest temp files beyond the cap."""
    global _temp_files
    while len(_temp_files) > MAX_TEMP_FILES:
        old_file = _temp_files.pop(0)
        try:
            if os.path.exists(old_file):
                os.remove(old_file)
        except OSError:
            pass


def _register_temp_file(path: str) -> None:
    """Track a temp file for rolling cleanup."""
    _temp_files.append(path)
    _cleanup_temp_files()


def process_call(
    audio_input: tuple[int, np.ndarray] | None,
    caller_id: str | None,
    department: str | None,
    workflow: Any,
    db_engine: Any,
) -> PipelineResult:
    """
    Process a call through the full pipeline.
    
    Args:
        audio_input: Gradio audio tuple (sample_rate, numpy_array) or None
        caller_id: Optional caller ID string
        department: Optional department string
        workflow: Compiled LangGraph workflow
        db_engine: SQLAlchemy engine for persistence
    
    Returns:
        PipelineResult with formatted outputs for the UI
    """
    result = PipelineResult()
    
    if audio_input is None:
        result.error = "No audio provided. Please upload or record audio."
        return result
    
    try:
        # Convert Gradio numpy audio to WAV bytes
        sample_rate, audio_array = audio_input
        
        # Handle stereo → mono
        if len(audio_array.shape) > 1:
            audio_array = audio_array.mean(axis=1)
        
        # Normalize to float32
        if audio_array.dtype != np.float32:
            if np.issubdtype(audio_array.dtype, np.integer):
                max_val = np.iinfo(audio_array.dtype).max
                audio_array = audio_array.astype(np.float32) / max_val
            else:
                audio_array = audio_array.astype(np.float32)
        
        # Write to temp WAV file
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        sf.write(tmp.name, audio_array, sample_rate)
        _register_temp_file(tmp.name)
        
        # Read the WAV bytes
        with open(tmp.name, "rb") as f:
            audio_bytes = f.read()
        
        # Build a human-readable filename
        from datetime import datetime as _dt
        ts_label = _dt.now().strftime("%Y%m%d_%H%M%S")
        parts = []
        if caller_id and caller_id.strip():
            parts.append(caller_id.strip().replace(" ", "-"))
        if department and department.strip():
            parts.append(department.strip().replace(" ", "-"))
        parts.append(ts_label)
        friendly_name = "_".join(parts) + ".wav"
        
        # Build AudioInput
        audio = AudioInput(
            audio_data=audio_bytes,
            filename=friendly_name,
            caller_id=caller_id or None,
            department=department or None,
        )
        
        # Invoke the pipeline
        pipeline_state: PipelineState = {
            "audio_input": audio,
            "input_source": "microphone",
        }
        
        final_state = workflow.invoke(pipeline_state)
        
        # Extract results
        status = final_state.get("status", "failed")
        result.status = status
        
        # Extract call_id
        intake = final_state.get("intake")
        if intake:
            result._call_id = getattr(intake, 'call_id', '')
        
        # Format transcript
        transcription = final_state.get("transcription")
        if transcription:
            result._segments = transcription.segments
            result._duration = getattr(transcription, 'duration', 0) or 0
            # Count PII items
            import re
            full_text = getattr(transcription, 'full_text', '') or ''
            result._pii_count = len(re.findall(r'\[REDACTED_\w+\]', full_text))
            
            lines = []
            for seg in transcription.segments:
                ts = f"[{secs_to_mmss(seg.start)}-{secs_to_mmss(seg.end)}]"
                conf_marker = " [LOW CONF]" if seg.confidence < 0.5 else ""
                lines.append(f"{ts} {seg.speaker}: {seg.text}{conf_marker}")
            result.transcript = "\n".join(lines)
        
        # Format summary
        summary = final_state.get("summary")
        if summary:
            result._summary_obj = summary
            result.summary_md = format_summary(summary)
        elif status == "failed":
            error = final_state.get("error", "Unknown error")
            result.summary_md = f"⚠️ Pipeline failed: {error}"
            result.error = error
        
        # Format QA
        qa_scores = final_state.get("qa_scores")
        if qa_scores:
            result._qa_obj = qa_scores
            result.qa_md = format_qa(qa_scores)
        
        # Build stage timings from what completed in the pipeline state.
        # The workflow nodes don't track wall-clock per-stage, so we infer
        # which stages ran based on what data is present in the final state.
        inferred_timings: dict[str, float] = {}
        if final_state.get("intake"):
            inferred_timings["intake"] = 0.0
        if final_state.get("transcription"):
            inferred_timings["transcription"] = 0.0
            # If transcription exists, injection check ran (it's always after transcription)
            inferred_timings["injection_check"] = 0.0
            # PII redaction also ran if we got past injection check
            inferred_timings["pii_redaction"] = 0.0
        if final_state.get("summary"):
            inferred_timings["summarization"] = 0.0
        if final_state.get("qa_scores"):
            inferred_timings["qa_scoring"] = 0.0
        if final_state.get("report"):
            inferred_timings["report"] = 0.0
        
        # Use explicit stage_timings from workflow if available, else inferred
        result._stage_timings = final_state.get("stage_timings") or inferred_timings
        
        # Generate downloadable files
        report = final_state.get("report")
        if report:
            from src.agents.report import generate_report_pdf, generate_report_json
            
            # PDF
            try:
                pdf_bytes = generate_report_pdf(report)
                pdf_tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
                pdf_tmp.write(pdf_bytes)
                pdf_tmp.close()
                result.pdf_path = pdf_tmp.name
                _register_temp_file(pdf_tmp.name)
            except Exception as e:
                logger.error(f"PDF generation failed: {e}")
            
            # JSON
            try:
                json_str = generate_report_json(report)
                json_tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w")
                json_tmp.write(json_str)
                json_tmp.close()
                result.json_path = json_tmp.name
                _register_temp_file(json_tmp.name)
            except Exception as e:
                logger.error(f"JSON generation failed: {e}")
        
        if status == "failed" and not result.error:
            result.error = final_state.get("error", "Pipeline failed")
        
    except Exception as e:
        logger.exception("Pipeline processing error")
        result.error = str(e)
        result.status = "failed"
    
    return result
