# Call Center Intelligence — Test Scenario Scripts

These scripts cover all pipeline paths **beyond** the happy path (customer issue resolved).

## Scenario Categories

| # | Scenario | Pipeline Path | Expected Outcome |
|---|----------|--------------|------------------|
| 1 | Invalid audio file (text file renamed .wav) | Intake → Error | Validation fails, error message shown |
| 2 | Empty/silent audio | Intake → Transcription → Flagged | Low-confidence flagging |
| 3 | Prompt injection in transcript | Transcription → Injection Check → Error | Injection detected, pipeline halted |
| 4 | PII in caller metadata | Intake (PII scan) | PII detected in metadata fields |
| 5 | PII in transcript (SSN, CC, email, phone) | PII Redaction | All PII replaced with [REDACTED_*] |
| 6 | Unresolved customer issue | Full pipeline | Resolution = "unresolved", lower QA scores |
| 7 | Escalated call | Full pipeline | Resolution = "escalated" |
| 8 | Critical compliance violation | Full pipeline → Supervisor Review | Routes to supervisor_review node |
| 9 | Low QA score (angry customer, poor agent) | Full pipeline | Overall score < 3.0 |
| 10 | Oversized audio file (>50MB) | Intake → Error | File size validation fails |
| 11 | Audio too long (>60 min) | Intake → Error | Duration validation fails |
| 12 | Microphone recording (live) | Full pipeline | input_source = "microphone" |
| 13 | Duplicate audio (cache hit) | Transcription cache | Returns cached result instantly |
| 14 | Multiple compliance flags (mixed severity) | Full pipeline | All flags reported, highest severity wins |
| 15 | Non-English audio | Transcription | Language detected, transcript generated |

## How to Run

```bash
# Run all scenario tests
pytest tests/scenarios/ -v

# Run a specific scenario
pytest tests/scenarios/test_scenarios.py::TestScenario2_SilentAudio -v
```
