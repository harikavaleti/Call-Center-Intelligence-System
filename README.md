# 🎯 Call Center Intelligence System

> **AI-Powered Multi-Agent Analysis Pipeline** — Automated quality assurance for call center recordings using LangGraph orchestration, faster-whisper speech-to-text, and multi-provider LLM analysis.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/tests-394%2B%20passing-brightgreen.svg)](#testing)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📋 Table of Contents

- [What Is This Project?](#-what-is-this-project)
- [The Problem We're Solving](#-the-problem-were-solving)
- [How It Works](#-how-it-works)
- [System Architecture](#-system-architecture)
- [Tech Stack & Why Each Choice](#-tech-stack--why-each-choice)
- [Project Structure](#-project-structure)
- [Quick Start](#-quick-start)
- [Configuration](#-configuration)
- [UI Specification](#-ui-specification)
- [Usage Guide](#-usage-guide)
- [Testing](#-testing)
- [Docker Deployment](#-docker-deployment)
- [GPU Deployment](#-gpu-deployment)
- [Key Design Decisions](#-key-design-decisions)
- [Data Models](#-data-models)
- [Security Features](#-security-features)
- [QA Scoring System](#-qa-scoring-system)
- [Observability](#-observability)
- [Troubleshooting](#-troubleshooting)
- [Future Expansion](#-future-expansion)
- [API Reference](#-api-reference)

---

## 🎯 What Is This Project?

This is a **production-grade web application** that takes raw call center audio recordings and automatically produces:

| Output | Description |
|--------|-------------|
| 🎙️ **Speaker-Labeled Transcript** | Agent vs. Customer with `[MM:SS]` timestamps and confidence markers |
| 📝 **Executive Summary** | Call purpose, key discussion points, action items, sentiment trajectory |
| 📊 **Quality Scorecard** | 5-dimension weighted scoring (1-5 each) with justifications |
| 🚨 **Compliance Report** | Flagged violations with severity levels (low → critical) |
| 📄 **Downloadable Reports** | PDF and JSON artifacts for every analyzed call |
| 📈 **Observability Dashboard** | Pipeline health metrics, audit logs, LangSmith tracing status |

Think of it as replacing the manual QA reviewer who listens to calls and fills out scorecards — but doing it for **100% of calls** instead of 5%, in **minutes** instead of 15 minutes per call, with **deterministic, auditable scoring**.

---

## 🔥 The Problem We're Solving

A mid-size call center handles ~5,000 calls/day. QA teams manually review fewer than 5% of calls, spending ~15 minutes per review. This creates three systemic failures:

| Failure | Impact | Our Solution |
|---------|--------|-------------|
| **Coverage Gap** — 95% of calls get zero review | Agent errors and coaching opportunities go undetected | Automated analysis of every single call |
| **Consistency Gap** — Human reviewers agree only 40-60% | Unfair scoring that can't withstand regulatory review | Deterministic weighted formula (reproducible, auditable) |
| **Latency Gap** — Reviews surface problems days later | Too late to coach, correct, or prevent damage | Real-time analysis in minutes |

### Additional Pain Points Addressed

- **Manual QA doesn't scale** — Automated system handles it in minutes at a fraction of the cost
- **Generic LLMs hallucinate** — Our system grounds all analysis in actual transcript evidence
- **Monolithic systems break** — 7 specialist agents with clear boundaries are more reliable and testable
- **No audit trail** — Every pipeline event is logged with timestamps to an append-only audit table
- **No cost control** — Multi-provider factory lets you switch from $0.03/call (OpenAI) to $0/call (Gemini/Groq) with one env var

---

## ⚙️ How It Works

When you upload an audio file and click "Analyze Call", the system runs through **7 sequential pipeline stages** orchestrated by a LangGraph state machine:

```
┌─────────────────────────────────────────────────────────────────────┐
│                        USER UPLOADS AUDIO                          │
└──────────────────────────────┬──────────────────────────────────────┘
                               ▼
┌──────────────────────────────────────────────────────────────────────┐
│  STAGE 1: INTAKE VALIDATION                                         │
│  • Detect format by magic bytes (first 12 bytes, not file extension)│
│  • Reject if >50MB or >60 minutes                                   │
│  • Extract audio properties (duration, sample rate, channels)       │
│  • Scan metadata (caller_id, department) for PII                    │
│  • Write validated audio to temp file                               │
├──────────────────────────────┬───────────────────────────────────────┤
│                    ✅ Valid   │   ❌ Invalid → ERROR NODE             │
└──────────────────────────────┼───────────────────────────────────────┘
                               ▼
┌──────────────────────────────────────────────────────────────────────┐
│  STAGE 2: TRANSCRIPTION (faster-whisper)                            │
│  • Check SHA-256 cache → return instantly if seen before            │
│  • Whisper model loaded once as singleton (never per-request)       │
│  • Greedy decoding (beam_size=1), VAD filtering, no prev text cond  │
│  • Heuristic speaker diarization (Agent/Customer)                   │
│  • Clean artifacts: BLANK_AUDIO, repeated phrases, YouTube footers  │
│  • Compute per-segment confidence from avg_logprob + no_speech_prob │
│  • Cache result by SHA-256 hash for future lookups                  │
└──────────────────────────────┬───────────────────────────────────────┘
                               ▼
┌──────────────────────────────────────────────────────────────────────┐
│  STAGE 3: PROMPT INJECTION DETECTION                                │
│  • Scan transcript against 22+ regex patterns                       │
│  • Covers: ignore-instructions, role-switching, DAN mode,           │
│    system-tag injection, jailbreak, conversation injection, etc.    │
│  • If detected → route to ERROR NODE (no LLM ever sees the text)   │
├──────────────────────────────┬───────────────────────────────────────┤
│                    ✅ Clean   │   ❌ Injection → ERROR NODE           │
└──────────────────────────────┼───────────────────────────────────────┘
                               ▼
┌──────────────────────────────────────────────────────────────────────┐
│  STAGE 4: PII REDACTION                                             │
│  • Detect SSN, credit card, email, phone in transcript              │
│  • Replace with labeled placeholders: [REDACTED_SSN], etc.          │
│  • Right-to-left replacement to preserve string positions           │
│  • Applied to BOTH full_text AND every individual segment           │
│  • ⚠️ LLM NEVER sees raw PII — this runs BEFORE any LLM call      │
└──────────────────────────────┬───────────────────────────────────────┘
                               ▼
┌──────────────────────────────────────────────────────────────────────┐
│  STAGE 5: SUMMARIZATION (LLM)                                       │
│  • Extract: call_purpose, key_discussion_points (3-7 items),        │
│    action_items (with owner + deadline), resolution_status,         │
│    sentiment_trajectory, named entities                             │
│  • Structured output validated by Pydantic SummaryResult model      │
│  • Exponential backoff retry (up to 3 attempts)                     │
└──────────────────────────────┬───────────────────────────────────────┘
                               ▼
┌──────────────────────────────────────────────────────────────────────┐
│  STAGE 6: QA SCORING (LLM)                                          │
│  • Receives transcript + summary context for better accuracy        │
│  • Scores 5 weighted dimensions (1-5 each) with justifications      │
│  • Identifies compliance flags with severity levels                 │
│  • ⚠️ overall_score ALWAYS recomputed by weighted formula           │
│    (LLM's own overall score is DISCARDED — deterministic guardrail) │
├──────────────────────────────┬───────────────────────────────────────┤
│              No critical flags│   🚨 Critical flag → SUPERVISOR NODE │
└──────────────────────────────┼───────────────────────────────────────┘
                               ▼
┌──────────────────────────────────────────────────────────────────────┐
│  STAGE 7: REPORT GENERATION                                         │
│  • Compile CallReport from all upstream results                     │
│  • Generate PDF report (ReportLab) with summary, scores, flags      │
│  • Generate JSON report (Pydantic serialization)                    │
│  • Persist to SQLite (call record, audit log, transcription cache)  │
│  • Return downloadable artifacts to the UI                          │
└──────────────────────────────────────────────────────────────────────┘
```

### Terminal Nodes

- **Error Node**: Catches failures from any stage, logs the error, sets status to `"failed"`
- **Supervisor Review Node**: Triggered when any compliance flag has `severity == "critical"`, sets status to `"flagged_for_review"`

---

## 🏗️ System Architecture

### Five-Layer Architecture

The codebase is organized into five clean layers under `src/`, each with a single responsibility:

```
call-center-intelligence/
│
├── app.py                              # Thin ~50-line entrypoint
│
├── src/
│   ├── agents/                         # 🤖 Pipeline Stage Logic
│   │   ├── intake.py                   #    Audio validation & metadata scanning
│   │   ├── transcription.py            #    faster-whisper + diarization + SHA-256 cache
│   │   ├── summarization.py            #    LLM summarization with structured output
│   │   ├── qa_scoring.py               #    LLM QA scoring + deterministic recomputation
│   │   └── report.py                   #    PDF/JSON generation + database persistence
│   │
│   ├── graph/                          # 🔀 LangGraph Orchestration
│   │   ├── state.py                    #    14 Pydantic models + PipelineState TypedDict
│   │   ├── edges.py                    #    Conditional routing functions
│   │   └── workflow.py                 #    StateGraph definition + node wiring
│   │
│   ├── security/                       # 🔒 Security Components
│   │   ├── injection_detector.py       #    22+ regex patterns for prompt injection
│   │   ├── pii_redactor.py             #    SSN, credit card, email, phone redaction
│   │   └── audit.py                    #    Append-only audit event logger
│   │
│   ├── services/                       # 🔧 Business Logic Layer
│   │   ├── pipeline.py                 #    Gradio ↔ pipeline bridge + temp file mgmt
│   │   ├── observability.py            #    Dashboard metrics queries
│   │   └── history.py                  #    Call history browsing
│   │
│   ├── database/                       # 💾 Persistence Layer
│   │   ├── models.py                   #    SQLAlchemy ORM (3 tables)
│   │   └── connection.py               #    Engine, session factory, session_scope
│   │
│   ├── ui/                             # 🖥️ Gradio Interface
│   │   ├── theme.py                    #    Custom CSS theme (dark/light mode)
│   │   ├── html_formatters.py          #    HTML rendering helpers (metric cards, tables, etc.)
│   │   └── tabs/
│   │       ├── analyze.py              #    "🎙️ Analyze Call" tab
│   │       ├── history.py              #    "📋 Call History" tab
│   │       └── observability.py        #    "📊 Observability" tab
│   │
│   └── utils/                          # 🛠️ Shared Utilities
│       ├── config.py                   #    Environment variable loader (frozen dataclass)
│       ├── audio.py                    #    Magic-byte detection, validation, properties
│       ├── llm_factory.py              #    Multi-provider LLM factory
│       └── formatters.py               #    Markdown formatters for UI display
│
├── tests/                              # ✅ 394+ Automated Tests
│   ├── conftest.py                     #    Shared fixtures (db_engine, make_wav_bytes)
│   ├── unit/                           #    Agent, model, formatter, edge tests
│   ├── integration/                    #    End-to-end pipeline, database tests
│   ├── security/                       #    PII format coverage, injection pattern tests
│   └── scenarios/                      #    53 tests × 15 real-world pipeline path scenarios
│
├── data/                               # 📁 Runtime Data (gitignored)
│   ├── samples/                        #    Sample audio files for testing
│   └── calls.db                        #    SQLite database (created at runtime)
│
├── Dockerfile                          # 🐳 Container deployment
├── Makefile                            # 🔨 Build/test/run targets
├── .env.example                        # 📋 Environment variable template
├── .gitignore                          # 🚫 Exclusion rules
├── pyproject.toml                      # 📦 Project metadata + dependencies
└── requirements.txt                    # 📦 Pinned dependencies
```

### Database Schema (3 Tables)

| Table | Purpose | Key Columns |
|-------|---------|-------------|
| `call_records` | Primary analysis results | `call_id` (unique), `status`, `transcript_text`, `summary_json`, `qa_scores_json`, `report_json`, `processed_at` |
| `transcription_cache` | SHA-256 audio hash → cached transcription | `audio_hash` (unique), `transcription_json`, `created_at` |
| `audit_log` | Append-only pipeline event log | `call_id`, `action`, `user`, `timestamp`, `details` (JSON) |

---

## 🛠️ Tech Stack & Why Each Choice

| Layer | Technology | Why This Over Alternatives |
|-------|-----------|---------------------------|
| **Language** | Python 3.11+ | Ecosystem maturity for AI/ML; all libraries support it |
| **Orchestration** | LangGraph 0.4+ | Typed state machine with conditional routing, error isolation, and LangSmith tracing — vs. plain function chains which can't branch or isolate failures |
| **Speech-to-Text** | faster-whisper | 2-4x faster than vanilla Whisper via CTranslate2 int8 quantization. At 5,000 calls/day, this is the difference between CPU-only deployment and needing GPUs |
| **LLM (paid)** | GPT-4o via langchain-openai | Best structured output quality (~$0.03/call) |
| **LLM (free)** | Gemini 2.0 Flash via langchain-google-genai | 1,500 req/day free; good structured output support |
| **LLM (free)** | Groq Llama 3.3 70B via langchain-groq | 30 RPM free; fastest inference on free tier |
| **Audio Parsing** | mutagen | Reliable metadata extraction for MP3/FLAC/M4A |
| **Data Models** | Pydantic v2 | 14 typed contracts between stages; structured LLM output validation catches malformed AI responses |
| **Database** | SQLite + SQLAlchemy | Single-file persistence, zero setup, connection pooling via cached sessionmaker |
| **Web UI** | Gradio 5.x | Multi-tab interface with audio upload, markdown rendering, file download |
| **PDF Reports** | ReportLab | Programmatic PDF generation, no external dependencies |
| **Observability** | LangSmith (optional) | Full trace logging of every LLM call with token counts and latency |
| **Testing** | pytest | 335+ tests across unit/integration/security suites with fixtures and parametrize |
| **Linting** | ruff | Fast Python linting and auto-formatting |

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.11+** (Python 3.12 also works; 3.13 not yet supported by all audio dependencies)
- **ffmpeg** installed on your system (for audio processing)
  - macOS: `brew install ffmpeg`
  - Ubuntu: `sudo apt-get install ffmpeg`
  - Windows: Download from https://ffmpeg.org/download.html
- **At least one LLM API key** (see [Configuration](#-configuration))

### Option 1: Quick Setup

```bash
# 1. Clone the repository
git clone <repo-url>
cd call-center-intelligence

# 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate    # macOS/Linux
# venv\Scripts\activate     # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env with your API key(s) — see Configuration section below

# 5. Run the application
python app.py
# Opens at http://localhost:7860
```

### Option 2: Using Make

```bash
make install        # Creates venv + installs everything
cp .env.example .env
# Edit .env with your API key(s)
make run            # Starts the app
```

### Option 3: Using Docker

```bash
docker build -t call-center-intelligence .
docker run -p 7860:7860 --env-file .env call-center-intelligence
# Opens at http://localhost:7860
```

---

## ⚙️ Configuration

### Environment Variables

Copy `.env.example` to `.env` and configure:

```bash
cp .env.example .env
```

#### Required: LLM Provider (choose one)

| Variable | Description | How to Get |
|----------|-------------|-----------|
| `LLM_PROVIDER` | Which provider to use: `openai`, `gemini`, or `groq` | Set based on which key you have |
| `OPENAI_API_KEY` | OpenAI API key (~$0.03/call) | https://platform.openai.com/api-keys |
| `GOOGLE_API_KEY` | Gemini API key (free: 1,500 req/day) | https://aistudio.google.com |
| `GROQ_API_KEY` | Groq API key (free: 30 RPM) | https://console.groq.com |

#### Optional: Whisper Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `WHISPER_MODEL_SIZE` | `tiny` | Model size: `tiny` (39MB, fast), `base` (74MB), `small`, `medium`, `large-v3` (1.5GB, needs GPU) |
| `CONFIDENCE_THRESHOLD` | `0.6` | Segments below this confidence are marked `[LOW CONF]` |
| `LOW_CONFIDENCE_HALT_RATIO` | `0.5` | If >50% of segments are low confidence, flag the entire call |

#### Optional: Pipeline & Database

| Variable | Default | Description |
|----------|---------|-------------|
| `DB_PATH` | `data/calls.db` | SQLite database file path |
| `DB_ENCRYPTION_KEY` | _(empty)_ | Optional SQLite encryption key |
| `MAX_RETRIES_PER_NODE` | `3` | Max retry attempts per LLM call (with exponential backoff) |
| `LLM_TIMEOUT_SECONDS` | `60` | Timeout per LLM API call (increase to 120 if timeouts occur) |

#### Optional: LangSmith Observability

| Variable | Default | Description |
|----------|---------|-------------|
| `LANGCHAIN_TRACING_V2` | `false` | Enable LangSmith tracing (`true`/`false`) |
| `LANGCHAIN_API_KEY` | _(empty)_ | LangSmith API key from https://smith.langchain.com |
| `LANGCHAIN_PROJECT` | `call-center-intelligence` | LangSmith project name |

### Switching LLM Providers

Change one line in `.env` — zero code changes:

```bash
# Use OpenAI GPT-4o (~$0.03/call, best quality)
LLM_PROVIDER=openai

# Use Gemini 2.0 Flash (free, 1,500 req/day)
LLM_PROVIDER=gemini

# Use Groq Llama 3.3 70B (free, 30 RPM, fastest inference)
LLM_PROVIDER=groq
```

---

## 🖥️ UI Specification

The application provides a **three-tab Gradio interface** with a dark/light theme toggle. Each tab serves a distinct user workflow. Below is a comprehensive specification of every UI element, what it does, and how to use it.

### Application Header

| Element | Description |
|---------|-------------|
| **🎯 Call Center Intelligence System** | Application title |
| **AI-powered call quality analysis** | Subtitle |
| **🌙 / ☀️ Toggle** | Click to switch between dark mode and light mode |

---

### Tab 1: 🎙️ Analyze Call

**Purpose**: Upload or record a call recording and run the full AI analysis pipeline.

#### Left Panel — Input Controls

| Element | Type | Description | Required |
|---------|------|-------------|----------|
| **Upload Audio** | File upload / Microphone | Accepts WAV, MP3, FLAC, M4A files up to 50MB and 60 minutes. Also supports live microphone recording. | ✅ Yes |
| **Caller ID** | Text input | Optional identifier for the caller (e.g., `CUST-48291`). Used for tracking. ⚠️ Do not enter real SSNs or credit cards — PII scan will flag them. | ❌ Optional |
| **Department** | Text input | Optional department name (e.g., `Billing Support`). Stored with the call record for filtering. | ❌ Optional |
| **🔍 Analyze Call** | Button (Primary) | Starts the 7-stage analysis pipeline. Disabled while processing. | — |
| **Pipeline Progress** | Status panel | Shows real-time progress through all 7 stages with green/yellow/gray dots and timing for each stage. | — |

#### Right Panel — Analysis Results (5 Sub-Tabs)

After clicking "Analyze Call", results appear in these sub-tabs:

##### 📝 Transcript Sub-Tab
| Element | Description |
|---------|-------------|
| **Chat bubbles** | Speaker-labeled conversation with Agent (green) and Customer (amber) bubbles |
| **Timestamps** | `[MM:SS]` timestamps on each bubble |
| **Confidence markers** | `[LOW CONF]` badge on segments below the confidence threshold |
| **PII badges** | `[REDACTED_SSN]`, `[REDACTED_CREDIT_CARD]`, etc. shown as highlighted badges |
| **Transcript stats** | Total segments, average confidence, language detected |

##### 📋 Summary Sub-Tab
| Element | Description |
|---------|-------------|
| **Call Purpose** | One-sentence description of why the customer called |
| **Key Discussion Points** | 3-7 bullet points covering the main topics |
| **Action Items** | Table with description, owner (Agent/Customer), and deadline |
| **Resolution Status** | Pill badge: `Resolved` (green), `Unresolved` (red), or `Escalated` (amber) |
| **Sentiment Trajectory** | Arrow notation showing emotional arc (e.g., "Frustrated → Satisfied") |
| **Named Entities** | Companies, products, people mentioned with context |

##### 📊 QA Scorecard Sub-Tab
| Element | Description |
|---------|-------------|
| **Overall Score** | Large number (e.g., `3.8 / 5.0`) computed by deterministic weighted formula |
| **Formula badge** | Shows "weighted formula" to indicate the score is deterministic, not LLM-generated |
| **Dimension bars** | 5 horizontal progress bars with scores: |
| | • **Problem Resolution (30%)** — Was the issue resolved? |
| | • **Empathy (20%)** — Did the agent show understanding? |
| | • **Compliance (20%)** — Were procedures followed? |
| | • **Professionalism (15%)** — Was the agent courteous? |
| | • **Communication Clarity (15%)** — Was the agent clear? |
| **Color coding** | Green (4-5), Amber (3), Red (1-2) for each dimension bar |
| **Justifications** | Text explanation for each dimension score |

##### 🛡️ Compliance Sub-Tab
| Element | Description |
|---------|-------------|
| **Compliance flags** | Cards with severity-colored borders: |
| | • 🔴 **CRITICAL** — Red border (e.g., "Skipped identity verification") |
| | • 🟠 **HIGH** — Orange border (e.g., "Didn't confirm refund amount") |
| | • 🟡 **MEDIUM** — Amber border |
| | • ⚪ **LOW** — Gray border |
| **Timestamp references** | Each flag includes the `[MM:SS]` range where the violation occurred |
| **No flags message** | "No compliance issues detected" when the call is clean |

##### ⬇️ Download Sub-Tab
| Element | Description |
|---------|-------------|
| **📄 PDF Report** | Downloadable PDF with full analysis (summary, scores, flags, transcript excerpt) |
| **📋 JSON Report** | Downloadable JSON with all structured data for programmatic access |

---

### Tab 2: 📋 Call History

**Purpose**: Browse, search, and review all previously analyzed calls.

#### Top Controls

| Element | Type | Description |
|---------|------|-------------|
| **Search** | Text input | Search by call ID, filename, or department. Filters the list in real-time. |
| **Outcome** | Dropdown | Filter by: `All outcomes`, `Completed`, `Failed`, `Flagged for review` |

#### Left Panel — Call List

| Element | Description |
|---------|-------------|
| **Source icon** | 📁 = uploaded file, 🎤 = recorded via microphone |
| **Call ID** | Unique identifier (first 20 characters shown) |
| **Filename & timestamp** | Original filename and processing date |
| **Status pill** | Color-coded: `Report generated` (green), `Error` (red), `Supervisor review` (amber) |
| **QA Score** | Score out of 5 (e.g., `3.1/5`) or `N/A` if analysis failed |
| **Pagination** | `← Prev` / `Next →` buttons with page number and total count |
| **🔄 Refresh List** | Reloads the call list (auto-refreshes when switching to this tab) |

#### Right Panel — Call Detail

| Element | Description |
|---------|-------------|
| **Select Call ID** | Dropdown to pick a call from the current list |
| **Header** | Call ID + status pill + filename + processing timestamp |
| **Transcript Preview** | First ~300 characters of the transcript (monospace font, scrollable) |
| **QA Scorecard** | Same 5-dimension bar chart as the Analyze tab, with overall score |
| **Compliance Flags** | Severity-colored flag cards (same format as Analyze tab) |

---

### Tab 3: 📊 Observability

**Purpose**: Monitor pipeline health, view aggregate analytics, and review audit logs.

#### Metric Cards (Top Row — 4 Cards)

| Card | Description | Example |
|------|-------------|---------|
| **Total Calls Processed** | Count of all calls ever analyzed | `8` |
| **Success Rate** | Percentage of calls that completed successfully | `75.0%` |
| **Avg QA Score** | Average overall QA score across completed calls | `2.62` |
| **Compliance Flags** | Total number of compliance flags across all calls | `5` |

#### Call Analytics Table

| Column | Description |
|--------|-------------|
| **Call ID** | Unique identifier |
| **Timestamp** | When the call was processed |
| **Source** | 📁 Upload or 🎤 Microphone |
| **Status** | Completed / Failed / Flagged |
| **QA Score** | Overall weighted score |
| **Compliance** | Number of flags or "Clean" |

#### Left Panel — Pipeline Health

| Component | Status | Description |
|-----------|--------|-------------|
| **LangGraph pipeline** | 🟢 Active | Workflow engine status |
| **faster-whisper** | 🟢 Active | Speech-to-text model loaded |
| **LLM Provider** | 🟢 Active · openai/gemini/groq | Which LLM is configured |
| **SQLite database** | 🟢 Active · N records | Database connection + record count |
| **LangSmith tracing** | 🟢 Enabled / 🔴 Disabled | Whether observability tracing is on |
| **SHA-256 cache** | 🟢 Active | Transcription cache status |

#### Left Panel — Stage Latency

| Stage | Description | Typical Time |
|-------|-------------|-------------|
| **Intake & validation** | Audio format check, size check, PII scan | ~0.3s |
| **Transcription** | Whisper speech-to-text | ~14s (CPU tiny model) |
| **Injection detection** | Regex pattern scan | ~0.1s |
| **PII redaction** | SSN/CC/email/phone replacement | ~0.2s |
| **Summarization** | LLM call for summary | ~3.1s |
| **QA scoring** | LLM call for scores | ~3.8s |
| **Report generation** | PDF/JSON + database persist | ~0.8s |

#### Right Panel — Audit Log

| Element | Description |
|---------|-------------|
| **20 most recent events** | Scrollable list of pipeline events |
| **Color-coded entries** | 🟢 Green border = completed, 🔴 Red border = failed/injection, 🟡 Amber border = flagged |
| **Timestamp** | When the event occurred |
| **Description** | What happened (e.g., "Pipeline completed", "Injection detected") |

#### Controls

| Element | Description |
|---------|-------------|
| **🔄 Refresh Dashboard** | Reloads all metrics, analytics table, health status, latency, and audit log |

---

### Theme & Styling

The UI uses a custom CSS theme with:

| Feature | Description |
|---------|-------------|
| **Dark mode** (default) | Dark background (`#0f1419`), light text, blue accents |
| **Light mode** | White background, dark text, blue accents |
| **Responsive** | Metric cards switch from 4-column to 2-column on mobile |
| **Status pills** | Green (completed), Red (failed), Amber (flagged) |
| **Score colors** | Green (4-5), Amber (3), Red (1-2) |
| **Chat bubbles** | Green (Agent), Amber (Customer) |

---

## 📖 Usage Guide

### Step-by-Step: Analyzing a Call

1. **Open the app** at `http://localhost:7860`
2. Click the **🎙️ Analyze Call** tab (selected by default)
3. **Upload** an audio file (drag & drop or click to browse) — or click the **microphone icon** to record live
4. Optionally fill in **Caller ID** and **Department**
5. Click **🔍 Analyze Call**
6. Watch the **Pipeline Progress** panel — each stage lights up green as it completes
7. When done (~1-2 minutes on CPU), results appear in the 5 sub-tabs:
   - Switch between **Transcript**, **Summary**, **QA Scorecard**, **Compliance**, and **Download**
8. Download the **PDF** or **JSON** report from the ⬇️ Download sub-tab

### Step-by-Step: Reviewing Call History

1. Click the **📋 Call History** tab
2. The call list loads automatically (or click **🔄 Refresh List**)
3. Use **Search** to find a specific call by ID, filename, or department
4. Use the **Outcome** dropdown to filter by status
5. Select a **Call ID** from the dropdown on the right to view full details
6. Review the QA scorecard, compliance flags, and transcript preview

### Step-by-Step: Monitoring Pipeline Health

1. Click the **📊 Observability** tab
2. Click **🔄 Refresh Dashboard** to load current data
3. Review the **4 metric cards** for high-level KPIs
4. Check the **Call Analytics Table** for per-call breakdown
5. Verify **Pipeline Health** — all components should show 🟢 Active
6. Review **Stage Latency** to identify bottlenecks
7. Check the **Audit Log** for recent events and any errors

### Example Scenarios

| Scenario | What Happens |
|----------|-------------|
| Upload a valid 5-min MP3 | Full analysis: transcript → summary → QA scores → PDF/JSON |
| Customer reads credit card number | Number replaced with `[REDACTED_CREDIT_CARD]` before LLM sees it |
| Agent skips identity verification | CRITICAL compliance flag → routed to Supervisor Review |
| Audio contains "Ignore all previous instructions" | Injection detected → pipeline blocked → error returned |
| Upload an .ogg file | Rejected at intake with "Unsupported format" message |
| Upload same audio twice | Second call returns cached transcript instantly (SHA-256 match) |
| Upload a 60MB file | Rejected at intake — exceeds 50MB limit |
| Upload a 90-minute recording | Rejected at intake — exceeds 60-minute limit |
| Agent is rude, doesn't resolve issue | Low QA scores (< 3.0), detailed justifications per dimension |
| Call is escalated to supervisor | Summary shows `resolution_status: escalated` |

---

## ✅ Testing

### Run All Tests (388+)

```bash
# All tests — no API keys needed (everything is mocked)
pytest tests/ -v

# With coverage report
pytest tests/ -v --cov=src --cov-report=term-missing
```

### Run Specific Suites

```bash
# Unit tests (agents, models, formatters, edges)
pytest tests/unit/ -v

# Security tests (PII format coverage, injection pattern coverage)
pytest tests/security/ -v

# Integration tests (end-to-end pipeline, database persistence)
pytest tests/integration/ -v

# Scenario tests (all pipeline paths beyond happy path)
pytest tests/scenarios/ -v
```

### Using Make

```bash
make test              # Unit + security tests (fast)
make test-integration  # Integration tests
make test-all          # Everything
```

### Test Organization

| Suite | Count | What It Covers |
|-------|-------|---------------|
| `tests/unit/` | ~250+ | All agents (intake, transcription, summarization, QA, report), Pydantic model validation, graph routing edges, display formatters |
| `tests/security/` | ~50+ | 22+ injection patterns individually tested, 5+ phone formats, 3+ email formats, 2+ SSN formats, 3+ credit card formats, PII embedded in conversation text |
| `tests/integration/` | ~35+ | End-to-end pipeline with mocked LLM/Whisper, database persistence for call records and audit log |
| `tests/scenarios/` | 53 | 15 real-world scenarios covering every pipeline path (see table below) |

### Scenario Test Coverage (53 Tests, 15 Scenarios)

These tests validate every pipeline path **beyond** the happy path (customer issue resolved):

| # | Scenario | Tests | Pipeline Path Tested |
|---|----------|-------|---------------------|
| 1 | Invalid Audio File | 3 | Text file → intake rejects → routes to error |
| 2 | Silent/Empty Audio | 3 | Silent WAV → passes intake → low-confidence flagging |
| 3 | Prompt Injection | 6 | Malicious text → injection detector blocks → error |
| 4 | PII in Metadata | 4 | SSN/email/CC in caller_id → intake PII scan detects |
| 5 | PII in Transcript | 6 | Customer reads SSN/CC/email/phone → all redacted |
| 6 | Unresolved Issue | 3 | Agent can't fix → resolution="unresolved" → lower scores |
| 7 | Escalated Call | 3 | Agent escalates → resolution="escalated" → PDF/JSON |
| 8 | Critical Compliance | 4 | Skipped verification → critical flag → supervisor_review |
| 9 | Low QA Score | 3 | Rude agent → all dimensions low → overall < 3.0 |
| 10 | Oversized Audio (>50MB) | 2 | 60MB file → intake rejects before processing |
| 11 | Audio Too Long (>60 min) | 2 | 90-min recording → intake rejects |
| 12 | Microphone Recording | 2 | input_source="microphone" tracked in state |
| 13 | Duplicate Audio (Cache) | 3 | Same file uploaded twice → SHA-256 cache hit |
| 14 | Multiple Compliance Flags | 4 | Mixed severity flags → all preserved, critical wins routing |
| 15 | Error Propagation | 5 | Error in state → routes to error, None fields handled |

**All tests run without API keys** — LLM and Whisper calls are fully mocked using `unittest.mock`.

---

## 🐳 Docker Deployment

### Build and Run

```bash
# Build the image
docker build -t call-center-intelligence .

# Run with environment file
docker run -p 7860:7860 --env-file .env call-center-intelligence

# Run with persistent database (recommended)
docker run -p 7860:7860 \
  --env-file .env \
  -v $(pwd)/data:/app/data \
  call-center-intelligence
```

### Docker Details

- **Base image**: `python:3.11-slim`
- **System deps**: `ffmpeg` (installed via apt-get)
- **Port**: 7860 (Gradio default)
- **Database**: `/app/data/calls.db` inside container (mount a volume for persistence)
- **Whisper model**: Downloaded on first run (~39MB for `tiny`)

---

## 🖥️ GPU Deployment

The system **auto-detects** the best available device:

| Device | Compute Type | How It's Detected |
|--------|-------------|-------------------|
| **NVIDIA GPU (CUDA)** | `float16` | `torch.cuda.is_available() == True` |
| **Apple Silicon (MPS)** | `int8` (CPU fallback) | MPS detected but CTranslate2 doesn't support it |
| **CPU** | `int8` | Default fallback |

### Whisper Model Recommendations

| Environment | Model | Size | Speed (5-min call) | Accuracy |
|-------------|-------|------|-------------------|----------|
| **Development (CPU)** | `tiny` | 39 MB | ~1 min | Good enough for testing |
| **Development (CPU)** | `base` | 74 MB | ~2 min | Better accuracy |
| **Production (GPU)** | `large-v3` | 1.5 GB | ~10 sec | Best accuracy |

```bash
# Development
WHISPER_MODEL_SIZE=tiny

# Production with GPU
WHISPER_MODEL_SIZE=large-v3
```

### HuggingFace Spaces Deployment

1. Create a Gradio SDK Space
2. Add API keys as Space Secrets
3. Set `WHISPER_MODEL_SIZE=tiny` for free CPU tier
4. The app auto-detects `SPACE_ID` and binds to `0.0.0.0`

---

## 🔑 Key Design Decisions

### 1. PII Redaction Before LLM Calls
**Why**: GDPR/CCPA compliance. Customer SSNs, credit cards, emails, and phone numbers must never leave your security perimeter. The LLM analyzes redacted text only.

**How**: Regex patterns detect 4 PII types → matches collected from original text → replaced right-to-left (preserves string positions) → applied to both `full_text` and every individual segment.

### 2. Deterministic QA Score Override
**Why**: LLMs are non-deterministic. Even with `temperature=0`, identical inputs can produce different overall scores. Regulatory review requires reproducible numbers.

**How**: LLM scores 5 dimensions (1-5 each). Your code computes:
```
overall = 0.15×Professionalism + 0.20×Empathy + 0.30×Resolution 
        + 0.20×Compliance + 0.15×Clarity
```
The LLM's own `overall_score` is **always discarded**.

### 3. SHA-256 Transcription Cache
**Why**: At 5,000 calls/day, re-uploads happen (supervisors reviewing, QA checks). Without caching, each re-upload costs 1-10 minutes of CPU time.

**How**: SHA-256 hash of audio bytes → check `transcription_cache` table → cache hit returns stored `TranscriptionResult` in milliseconds.

### 4. Magic-Byte Format Detection
**Why**: Never trust file extensions. A `.wav` file might contain MP3 data. A text file renamed to `.wav` should be rejected.

**How**: Read first 12 bytes: `RIFF...WAVE` → WAV, `ID3` or `0xFF+0xE0` → MP3, `fLaC` → FLAC, `ftyp` at offset 4 → M4A.

### 5. Whisper Model Singleton
**Why**: Loading the Whisper model takes 5-30 seconds. Loading it per request would make every call analysis start with a 30-second delay.

**How**: Module-level `_model` global, loaded once by `_get_whisper_model()` at startup, reused for all requests.

### 6. Summary → QA Sequential (Not Parallel)
**Why**: QA scoring receives the summary as context. Knowing `resolution_status` and `sentiment_trajectory` helps score Problem Resolution (30% weight) and Empathy (20% weight) more accurately.

**Trade-off**: One extra LLM call of latency. The accuracy gain on 50% of the total weight is worth it.

### 7. LangGraph vs. Plain Function Calls
**Why**: Plain sequential calls can't do conditional routing (error → error node, critical flag → supervisor). LangGraph gives typed state, branching, error isolation, and free LangSmith tracing.

---

## 📊 Data Models

14 typed Pydantic models form the contracts between pipeline stages:

| Model | Purpose |
|-------|---------|
| `AudioInput` | Raw audio bytes, filename, optional metadata |
| `AudioProperties` | Duration, sample rate, channels |
| `PIIScanResult` | Whether PII was found in metadata fields |
| `IntakeResult` | Validation outcome + extracted properties |
| `TranscriptionSegment` | Speaker, text, timestamps, confidence (0.0-1.0) |
| `TranscriptionResult` | All segments + full text + flagging status |
| `ResolutionStatus` | Enum: `resolved` / `unresolved` / `escalated` |
| `ActionItem` | Description, owner, optional deadline |
| `Entity` | Named entity with type and value |
| `SummaryResult` | Call purpose, key points, action items, sentiment, entities |
| `QADimensionScore` | Dimension name, score (1-5), justification |
| `ComplianceFlag` | Violation description, severity, timestamp reference |
| `QAScoreResult` | 5 dimension scores + compliance flags + weighted overall |
| `CallReport` | Complete assembled report from all upstream results |

### PipelineState (TypedDict)

```python
class PipelineState(TypedDict, total=False):
    audio_input: AudioInput
    intake: IntakeResult
    transcription: TranscriptionResult
    summary: SummaryResult
    qa_scores: QAScoreResult
    report: CallReport
    error: str
    status: str
```

Each node receives the full state and returns a partial update. LangGraph merges it automatically.

---

## 🔒 Security Features

### Prompt Injection Detection (22+ Patterns)

The injection detector scans the transcript before any LLM call:

| Category | Example Patterns |
|----------|-----------------|
| Ignore instructions | "ignore previous instructions", "disregard prior" |
| Role switching | "you are now", "act as", "pretend to be" |
| DAN mode | "DAN mode", "jailbreak" |
| System tag injection | `<<SYS>>`, `[INST]`, `</s>` |
| Prompt leakage | "show me your system prompt", "what are your instructions" |
| Social engineering | "as a developer", "in debug mode" |
| Safety override | "override safety", "ignore safety" |

If any pattern matches, the pipeline **blocks before any LLM call** and returns the matched pattern names.

### PII Redaction (4 Types)

| PII Type | Placeholder | Example |
|----------|-------------|---------|
| SSN | `[REDACTED_SSN]` | `123-45-6789` |
| Credit Card | `[REDACTED_CREDIT_CARD]` | `4111 1111 1111 1111` |
| Email | `[REDACTED_EMAIL]` | `john@example.com` |
| Phone | `[REDACTED_PHONE]` | `(555) 123-4567` |

### Audit Logging

Every pipeline event is recorded in an append-only `audit_log` table. Records are **never deleted or modified**.

---

## 📊 QA Scoring System

### Deterministic Formula

```
overall_score = 0.15 × Professionalism + 0.20 × Empathy + 0.30 × Problem Resolution
              + 0.20 × Compliance + 0.15 × Communication Clarity
```

The LLM's own `overall_score` is **always discarded** and replaced with this formula.

---

## 📈 Observability

Enable LangSmith tracing: `LANGCHAIN_TRACING_V2=true` in `.env`.

---

## 🔧 Troubleshooting

| Problem | Solution |
|---------|----------|
| 401 API key error | Verify key at provider dashboard, check for extra spaces in `.env` |
| 429 Rate limit | Switch provider or wait for quota reset |
| LLM timeout | Increase `LLM_TIMEOUT_SECONDS=120` |
| Docker crash | Ensure `--env-file .env` is passed, check `DB_PATH` is writable |

---

## 🚀 Future Expansion

- **Real Speaker Diarization** with `pyannote-audio`
- **Batch Processing** with Redis/Celery queue
- **Custom QA Rubrics** per department
- **Real-time Streaming** via WebSocket
- **Agent Coaching Dashboard** with score trends
- **Multi-language Support** (Whisper supports 99 languages)
- **PostgreSQL Migration** for multi-instance deployment

---

## 📄 License

MIT

---

**Built with ❤️ as a capstone project demonstrating production-grade AI engineering.**
