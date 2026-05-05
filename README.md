# 🎯 Call Center Intelligence System

**AI-Powered Multi-Agent Analysis Pipeline** for automated call center quality assurance.

## Overview

This system processes raw call center audio recordings through a 7-stage LangGraph pipeline and produces:
- **Speaker-labeled transcripts** (Agent vs. Customer with timestamps)
- **Executive summaries** (call purpose, action items, sentiment trajectory)
- **Quality scorecards** (5-dimension weighted scoring)
- **Compliance reports** (flagging violations with severity levels)
- **Downloadable PDF & JSON reports**
- **Observability dashboard** (pipeline health, audit logs, metrics)

## Architecture

```
Audio Upload → [1] Intake Validation → [2] Transcription (faster-whisper)
    → [3] Injection Detection → [4] PII Redaction
    → [5] Summarization (LLM) → [6] QA Scoring (LLM)
    → [7] Report Generation → Download PDF/JSON

    ↘ Error Node (on any failure)
    ↘ Supervisor Review Node (on critical compliance flags)
```

### Five-Layer Architecture

```
src/
├── agents/          # Pipeline stage logic (intake, transcription, summarization, QA, report)
├── graph/           # LangGraph orchestration (state models, edges, workflow)
├── security/        # Injection detection, PII redaction, audit logging
├── services/        # Business logic (pipeline bridge, observability queries)
├── database/        # SQLAlchemy ORM models and connection management
├── ui/              # Gradio interface (analyze tab, observability tab)
└── utils/           # Config, audio utilities, LLM factory, formatters
```

### Key Design Decisions

| Decision | Why |
|----------|-----|
| **PII redacted before LLM** | GDPR/CCPA compliance — raw customer data never leaves the security perimeter |
| **Deterministic QA scoring** | LLM scores 5 dimensions; overall score is recomputed by formula, never trusted from LLM |
| **SHA-256 transcription cache** | Identical audio returns instantly — critical at 5,000 calls/day |
| **Magic-byte format detection** | Never trust file extensions; read first 12 bytes for actual format |
| **Multi-provider LLM factory** | Switch OpenAI/Gemini/Groq with one env var, zero code changes |
| **Whisper model singleton** | Loaded once at startup (5-30s), reused for all requests |

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Orchestration | LangGraph 0.4+ |
| Speech-to-Text | faster-whisper (CTranslate2, int8 quantization) |
| LLM (paid) | GPT-4o via langchain-openai |
| LLM (free) | Gemini 2.0 Flash, Groq Llama 3.3 70B |
| Data Models | Pydantic v2 (14 typed contracts) |
| Database | SQLite + SQLAlchemy |
| Web UI | Gradio 5.x |
| PDF Reports | ReportLab |
| Testing | pytest (335+ tests) |

## Setup

### 1. Clone and Install

```bash
git clone <repo-url>
cd call-center-intelligence
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env with your API keys
```

**Required:** At least one LLM provider API key:
- `OPENAI_API_KEY` for GPT-4o
- `GOOGLE_API_KEY` for Gemini 2.0 Flash (free tier: 1,500 req/day)
- `GROQ_API_KEY` for Groq Llama 3.3 70B (free tier: 30 RPM)

### 3. Run

```bash
python app.py
# Opens at http://localhost:7860
```

### 4. Run with Make

```bash
make install    # Install dependencies
make run        # Start the application
make test       # Run unit + security tests
make test-all   # Run all tests including integration
make lint       # Run ruff linter
make format     # Auto-format code
make clean      # Remove temp files and caches
```

## Testing

```bash
# Run all 335+ tests
pytest tests/ -v

# Run specific suites
pytest tests/unit/ -v          # Unit tests
pytest tests/security/ -v      # Security tests (PII, injection)
pytest tests/integration/ -v   # Integration tests (pipeline, database)
```

All tests run without API keys — LLM and Whisper calls are fully mocked.

## Docker

```bash
# Build
docker build -t call-center-intelligence .

# Run
docker run -p 7860:7860 --env-file .env call-center-intelligence
```

## GPU Deployment

The system auto-detects CUDA GPUs:
- **GPU available:** Uses `float16` precision for faster-whisper
- **CPU only:** Falls back to `int8` quantization (2-4x faster than vanilla Whisper)

For production accuracy on GPU:
```bash
WHISPER_MODEL_SIZE=large-v3  # Best accuracy, requires GPU
```

For development on CPU:
```bash
WHISPER_MODEL_SIZE=tiny      # Fast, 39MB, good enough for testing
```

## QA Scoring Dimensions

| Dimension | Weight | What It Measures |
|-----------|--------|-----------------|
| Problem Resolution | 30% | Root cause identification, solution quality |
| Empathy | 20% | Active listening, acknowledging feelings |
| Compliance | 20% | Required disclosures, identity verification |
| Professionalism | 15% | Language quality, composure |
| Communication Clarity | 15% | Clear explanations, minimal jargon |

## Environment Variables

See `.env.example` for the complete list with inline documentation.

## License

MIT
