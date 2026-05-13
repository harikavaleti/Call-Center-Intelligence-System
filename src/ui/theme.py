"""
Theme System — Dark/Light theme CSS with CSS variables.

Provides a comprehensive CSS string that supports both dark and light themes
via CSS custom properties. The theme toggle is handled by JavaScript that
switches a data-theme attribute on the root element.
"""

THEME_CSS = """
/* ============================================================
   THEME VARIABLES
   ============================================================ */
:root, .dark {
    --bg-primary: #0f1419;
    --bg-secondary: #1a1f2e;
    --bg-card: #1e2533;
    --bg-card-hover: #252d3d;
    --bg-input: #161b26;
    --text-primary: #e8eaed;
    --text-secondary: #9aa0a6;
    --text-muted: #6b7280;
    --border-color: #2d3748;
    --border-light: #374151;
    --accent-primary: #4f8cff;
    --accent-green: #34d399;
    --accent-amber: #fbbf24;
    --accent-red: #f87171;
    --accent-orange: #fb923c;
    --agent-bg: #1a3a2a;
    --agent-border: #2d6a4f;
    --agent-text: #a7f3d0;
    --customer-bg: #3a2a1a;
    --customer-border: #6a4f2d;
    --customer-text: #fde68a;
    --pii-bg: #fbbf24;
    --pii-text: #1a1a1a;
    --pill-completed: #065f46;
    --pill-completed-text: #6ee7b7;
    --pill-failed: #7f1d1d;
    --pill-failed-text: #fca5a5;
    --pill-flagged: #78350f;
    --pill-flagged-text: #fde68a;
    --bar-green: #34d399;
    --bar-blue: #60a5fa;
    --bar-amber: #fbbf24;
    --bar-red: #f87171;
    --bar-orange: #fb923c;
    --shadow: 0 2px 8px rgba(0,0,0,0.3);
}

.light {
    --bg-primary: #f8f9fa;
    --bg-secondary: #ffffff;
    --bg-card: #ffffff;
    --bg-card-hover: #f3f4f6;
    --bg-input: #f9fafb;
    --text-primary: #111827;
    --text-secondary: #4b5563;
    --text-muted: #9ca3af;
    --border-color: #e5e7eb;
    --border-light: #d1d5db;
    --accent-primary: #2563eb;
    --accent-green: #059669;
    --accent-amber: #d97706;
    --accent-red: #dc2626;
    --accent-orange: #ea580c;
    --agent-bg: #ecfdf5;
    --agent-border: #a7f3d0;
    --agent-text: #065f46;
    --customer-bg: #fffbeb;
    --customer-border: #fde68a;
    --customer-text: #78350f;
    --pii-bg: #fbbf24;
    --pii-text: #1a1a1a;
    --pill-completed: #d1fae5;
    --pill-completed-text: #065f46;
    --pill-failed: #fee2e2;
    --pill-failed-text: #991b1b;
    --pill-flagged: #fef3c7;
    --pill-flagged-text: #92400e;
    --bar-green: #059669;
    --bar-blue: #2563eb;
    --bar-amber: #d97706;
    --bar-red: #dc2626;
    --bar-orange: #ea580c;
    --shadow: 0 2px 8px rgba(0,0,0,0.08);
}

/* ============================================================
   GLOBAL OVERRIDES
   ============================================================ */
.gradio-container {
    max-width: 100% !important;
    min-height: 100vh !important;
    background: var(--bg-primary) !important;
    color: var(--text-primary) !important;
}

.gradio-container > .main {
    min-height: 100vh !important;
}

.contain {
    max-width: 1400px !important;
    min-height: calc(100vh - 60px) !important;
    margin: 0 auto !important;
}

/* ============================================================
   FIXED TAB LAYOUT — Prevent expand/contract on tab switch
   ============================================================ */
/* All top-level tab panels hold a consistent viewport-height slice.
   Content scrolls inside; the outer page never resizes between tabs. */
.tabitem {
    min-height: calc(100vh - 180px) !important;
    width: 100% !important;
    box-sizing: border-box !important;
    overflow-y: auto !important;
    overflow-x: hidden !important;
}

/* Sub-tabs (Transcript, Summary, QA, etc.) scroll inside their own area */
.tabitem .tabitem {
    min-height: 480px !important;
    max-height: calc(100vh - 320px) !important;
    overflow-y: auto !important;
}

/* ============================================================
   HEADER
   ============================================================ */
.app-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 12px 20px;
    background: var(--bg-secondary);
    border-bottom: 1px solid var(--border-color);
    border-radius: 8px;
    margin-bottom: 12px;
}
.app-header h1 {
    margin: 0;
    font-size: 1.3em;
    color: var(--text-primary);
}
.app-header .subtitle {
    color: var(--text-secondary);
    font-size: 0.85em;
    margin: 0;
}
.theme-toggle {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    color: var(--text-primary);
    padding: 6px 14px;
    border-radius: 6px;
    cursor: pointer;
    font-size: 1.1em;
    transition: all 0.2s;
}
.theme-toggle:hover {
    background: var(--bg-card-hover);
}

/* ============================================================
   CARDS & PANELS
   ============================================================ */
.panel {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: 10px;
    padding: 16px;
    margin-bottom: 12px;
    box-shadow: var(--shadow);
}
.panel-title {
    font-size: 0.85em;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--text-secondary);
    margin: 0 0 12px 0;
}

/* ============================================================
   METRIC CARDS
   ============================================================ */
.metric-cards {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin-bottom: 16px;
}
.metric-card {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: 10px;
    padding: 16px;
    text-align: center;
    box-shadow: var(--shadow);
}
.metric-card .metric-value {
    font-size: 2em;
    font-weight: 800;
    color: var(--text-primary);
    margin: 0;
}
.metric-card .metric-label {
    font-size: 0.8em;
    color: var(--text-secondary);
    margin: 4px 0 0 0;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.metric-card .metric-sub {
    font-size: 0.75em;
    color: var(--text-muted);
    margin: 2px 0 0 0;
}

/* ============================================================
   CHAT BUBBLES
   ============================================================ */
.chat-container {
    max-height: 500px;
    overflow-y: auto;
    padding: 8px;
}
.chat-bubble {
    padding: 10px 14px;
    border-radius: 10px;
    margin-bottom: 8px;
    max-width: 90%;
    line-height: 1.5;
    font-size: 0.9em;
}
.chat-bubble.agent {
    background: var(--agent-bg);
    border: 1px solid var(--agent-border);
    color: var(--agent-text);
    margin-right: auto;
}
.chat-bubble.customer {
    background: var(--customer-bg);
    border: 1px solid var(--customer-border);
    color: var(--customer-text);
    margin-left: auto;
}
.chat-speaker {
    font-weight: 700;
    font-size: 0.8em;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 4px;
}
.chat-speaker .timestamp {
    font-weight: 400;
    opacity: 0.7;
    margin-left: 6px;
}
.pii-badge {
    background: var(--pii-bg);
    color: var(--pii-text);
    padding: 1px 6px;
    border-radius: 4px;
    font-weight: 600;
    font-size: 0.85em;
    font-family: monospace;
}
.transcript-stats {
    text-align: center;
    color: var(--text-muted);
    font-size: 0.8em;
    padding: 10px 0;
    border-top: 1px solid var(--border-color);
    margin-top: 8px;
}

/* ============================================================
   PIPELINE PROGRESS
   ============================================================ */
.pipeline-progress {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: 10px;
    padding: 14px;
}
.pipeline-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 10px;
}
.pipeline-header .label {
    font-size: 0.8em;
    color: var(--text-secondary);
}
.pipeline-header .count {
    font-size: 0.8em;
    color: var(--text-muted);
}
.pipeline-stage {
    display: flex;
    align-items: center;
    padding: 6px 8px;
    border-radius: 6px;
    margin-bottom: 4px;
    font-size: 0.82em;
}
.pipeline-stage.active {
    background: rgba(79, 140, 255, 0.15);
}
.pipeline-stage .dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    margin-right: 10px;
    flex-shrink: 0;
}
.pipeline-stage .dot.green { background: var(--accent-green); }
.pipeline-stage .dot.yellow { background: var(--accent-amber); }
.pipeline-stage .dot.red { background: var(--accent-red); }
.pipeline-stage .dot.gray { background: var(--text-muted); }
.pipeline-stage .name {
    flex: 1;
    color: var(--text-primary);
    font-weight: 500;
    text-transform: uppercase;
    font-size: 0.9em;
    letter-spacing: 0.03em;
}
.pipeline-stage .time {
    color: var(--text-muted);
    font-size: 0.9em;
    font-family: monospace;
}

/* ============================================================
   QA SCORECARD BARS
   ============================================================ */
.qa-overall {
    display: flex;
    align-items: baseline;
    gap: 8px;
    margin-bottom: 16px;
}
.qa-overall .score {
    font-size: 2.5em;
    font-weight: 800;
    color: var(--text-primary);
}
.qa-overall .max {
    font-size: 1em;
    color: var(--text-muted);
}
.qa-overall .formula {
    font-size: 0.75em;
    color: var(--text-muted);
    background: var(--bg-input);
    padding: 2px 8px;
    border-radius: 4px;
    margin-left: 8px;
}
.qa-dimension {
    display: flex;
    align-items: center;
    margin-bottom: 10px;
    gap: 10px;
}
.qa-dimension .dim-label {
    width: 160px;
    font-size: 0.82em;
    color: var(--text-secondary);
    flex-shrink: 0;
}
.qa-dimension .dim-bar-container {
    flex: 1;
    height: 10px;
    background: var(--bg-input);
    border-radius: 5px;
    overflow: hidden;
}
.qa-dimension .dim-bar {
    height: 100%;
    border-radius: 5px;
    transition: width 0.5s ease;
}
.qa-dimension .dim-score {
    width: 30px;
    text-align: right;
    font-weight: 700;
    font-size: 0.9em;
    color: var(--text-primary);
}

/* ============================================================
   COMPLIANCE FLAGS
   ============================================================ */
.compliance-flag {
    padding: 10px 14px;
    border-radius: 8px;
    margin-bottom: 8px;
    font-size: 0.85em;
    line-height: 1.4;
}
.compliance-flag.critical {
    background: rgba(248, 113, 113, 0.15);
    border: 1px solid rgba(248, 113, 113, 0.3);
    color: var(--accent-red);
}
.compliance-flag.high {
    background: rgba(251, 146, 60, 0.15);
    border: 1px solid rgba(251, 146, 60, 0.3);
    color: var(--accent-orange);
}
.compliance-flag.medium {
    background: rgba(251, 191, 36, 0.15);
    border: 1px solid rgba(251, 191, 36, 0.3);
    color: var(--accent-amber);
}
.compliance-flag.low {
    background: rgba(156, 163, 175, 0.1);
    border: 1px solid rgba(156, 163, 175, 0.2);
    color: var(--text-secondary);
}
.compliance-flag .severity-label {
    font-weight: 700;
    text-transform: uppercase;
    font-size: 0.8em;
    letter-spacing: 0.05em;
    margin-right: 8px;
}

/* ============================================================
   STATUS PILLS
   ============================================================ */
.status-pill {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 12px;
    font-size: 0.75em;
    font-weight: 600;
}
.status-pill.completed {
    background: var(--pill-completed);
    color: var(--pill-completed-text);
}
.status-pill.failed {
    background: var(--pill-failed);
    color: var(--pill-failed-text);
}
.status-pill.flagged {
    background: var(--pill-flagged);
    color: var(--pill-flagged-text);
}

/* ============================================================
   HISTORY LIST
   ============================================================ */
.history-item {
    display: flex;
    align-items: center;
    padding: 10px 12px;
    border: 1px solid var(--border-color);
    border-radius: 8px;
    margin-bottom: 6px;
    cursor: pointer;
    transition: background 0.15s;
    gap: 10px;
}
.history-item:hover {
    background: var(--bg-card-hover);
}
.history-item.selected {
    background: var(--bg-card-hover);
    border-color: var(--accent-primary);
}
.history-item .call-info {
    flex: 1;
}
.history-item .call-id {
    font-weight: 600;
    font-size: 0.85em;
    color: var(--text-primary);
}
.history-item .call-meta {
    font-size: 0.75em;
    color: var(--text-muted);
}
.history-item .call-score {
    font-size: 1.2em;
    font-weight: 700;
    color: var(--text-primary);
}
.history-item .call-score .max {
    font-size: 0.6em;
    color: var(--text-muted);
}

/* ============================================================
   AUDIT LOG
   ============================================================ */
.audit-entry {
    display: flex;
    gap: 12px;
    padding: 8px 0;
    border-bottom: 1px solid var(--border-color);
    font-size: 0.82em;
}
.audit-entry .audit-time {
    color: var(--text-muted);
    font-family: monospace;
    white-space: nowrap;
    min-width: 60px;
}
.audit-entry .audit-desc {
    color: var(--text-primary);
    flex: 1;
}
.audit-entry .audit-detail {
    color: var(--text-muted);
    font-size: 0.9em;
}
.audit-entry.injection { border-left: 3px solid var(--accent-red); padding-left: 9px; }
.audit-entry.completed { border-left: 3px solid var(--accent-green); padding-left: 9px; }
.audit-entry.failed { border-left: 3px solid var(--accent-red); padding-left: 9px; }
.audit-entry.flagged { border-left: 3px solid var(--accent-amber); padding-left: 9px; }

/* ============================================================
   HEALTH STATUS
   ============================================================ */
.health-row {
    display: flex;
    align-items: center;
    padding: 6px 0;
    font-size: 0.85em;
}
.health-row .health-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    margin-right: 10px;
}
.health-row .health-dot.healthy { background: var(--accent-green); }
.health-row .health-dot.degraded { background: var(--accent-amber); }
.health-row .health-dot.down { background: var(--accent-red); }
.health-row .health-name {
    flex: 1;
    color: var(--text-primary);
    font-weight: 500;
}
.health-row .health-status {
    color: var(--text-muted);
    font-size: 0.9em;
}

/* ============================================================
   RESPONSIVE
   ============================================================ */
@media (max-width: 768px) {
    .metric-cards { grid-template-columns: repeat(2, 1fr); }
}
"""

THEME_JS = """
function toggleTheme() {
    const body = document.body;
    if (body.classList.contains('dark')) {
        body.classList.remove('dark');
        body.classList.add('light');
    } else {
        body.classList.remove('light');
        body.classList.add('dark');
    }
}
"""
