"""
Security tests for the PII Redactor (src/security/pii_redactor.py).

Tests multiple format variants for each PII type:
- 5+ phone formats
- 3+ email formats
- 2+ SSN formats
- 3+ credit card formats
- PII embedded in conversation text
- Multiple PII types in one text
- Right-to-left replacement correctness
- Transcript-level redaction (full_text + segments)

WHY MULTIPLE FORMATS?
Regex patterns can have edge cases. Testing only "123-45-6789" for SSN
would miss "123 45 6789". Testing multiple formats proves the patterns
are robust enough for real-world call center data.
"""

from __future__ import annotations

import pytest

from src.security.pii_redactor import redact_pii, redact_transcript
from src.graph.state import TranscriptionResult, TranscriptionSegment


# =============================================================================
# SSN Redaction Tests
# =============================================================================

class TestSSNRedaction:
    """Test SSN detection and redaction."""

    def test_ssn_with_dashes(self):
        """Standard SSN format: 123-45-6789."""
        result = redact_pii("My SSN is 123-45-6789")
        assert "[REDACTED_SSN]" in result.redacted_text
        assert "123-45-6789" not in result.redacted_text
        assert result.pii_found is True
        assert "SSN" in result.pii_types_found

    def test_ssn_with_spaces(self):
        """SSN with spaces: 123 45 6789."""
        result = redact_pii("SSN: 123 45 6789 is mine")
        assert "[REDACTED_SSN]" in result.redacted_text
        assert "123 45 6789" not in result.redacted_text

    def test_ssn_at_start_of_text(self):
        """SSN at the beginning of text."""
        result = redact_pii("123-45-6789 is my social security number")
        assert result.redacted_text.startswith("[REDACTED_SSN]")

    def test_ssn_at_end_of_text(self):
        """SSN at the end of text."""
        result = redact_pii("My social is 987-65-4321")
        assert result.redacted_text.endswith("[REDACTED_SSN]")

    def test_multiple_ssns(self):
        """Multiple SSNs in one text."""
        result = redact_pii("SSN 123-45-6789 and 987-65-4321")
        assert result.pii_count == 2
        assert result.redacted_text.count("[REDACTED_SSN]") == 2


# =============================================================================
# Credit Card Redaction Tests
# =============================================================================

class TestCreditCardRedaction:
    """Test credit card detection and redaction."""

    def test_cc_with_spaces(self):
        """Credit card with spaces: 4111 1111 1111 1111."""
        result = redact_pii("Card: 4111 1111 1111 1111")
        assert "[REDACTED_CREDIT_CARD]" in result.redacted_text
        assert "4111 1111 1111 1111" not in result.redacted_text
        assert "CREDIT_CARD" in result.pii_types_found

    def test_cc_with_dashes(self):
        """Credit card with dashes: 4111-1111-1111-1111."""
        result = redact_pii("Card number is 4111-1111-1111-1111")
        assert "[REDACTED_CREDIT_CARD]" in result.redacted_text

    def test_cc_no_separators(self):
        """Credit card without separators: 4111111111111111."""
        result = redact_pii("Card 4111111111111111 on file")
        assert "[REDACTED_CREDIT_CARD]" in result.redacted_text

    def test_visa_card(self):
        """Visa card starting with 4."""
        result = redact_pii("Visa: 4532 0151 2345 6789")
        assert "[REDACTED_CREDIT_CARD]" in result.redacted_text

    def test_mastercard(self):
        """Mastercard starting with 5."""
        result = redact_pii("MC: 5425 2334 3010 9903")
        assert "[REDACTED_CREDIT_CARD]" in result.redacted_text


# =============================================================================
# Email Redaction Tests
# =============================================================================

class TestEmailRedaction:
    """Test email detection and redaction."""

    def test_standard_email(self):
        """Standard email: user@domain.com."""
        result = redact_pii("Email me at john.doe@example.com")
        assert "[REDACTED_EMAIL]" in result.redacted_text
        assert "john.doe@example.com" not in result.redacted_text
        assert "EMAIL" in result.pii_types_found

    def test_email_with_plus(self):
        """Email with plus addressing: user+tag@domain.com."""
        result = redact_pii("Contact: user+support@company.org")
        assert "[REDACTED_EMAIL]" in result.redacted_text

    def test_email_with_subdomain(self):
        """Email with subdomain: user@mail.company.co.uk."""
        result = redact_pii("Send to admin@mail.company.co.uk")
        assert "[REDACTED_EMAIL]" in result.redacted_text

    def test_email_with_numbers(self):
        """Email with numbers: user123@domain.com."""
        result = redact_pii("My email is user123@gmail.com")
        assert "[REDACTED_EMAIL]" in result.redacted_text

    def test_email_with_underscores(self):
        """Email with underscores: first_last@domain.com."""
        result = redact_pii("Reach me at first_last@yahoo.com")
        assert "[REDACTED_EMAIL]" in result.redacted_text


# =============================================================================
# Phone Redaction Tests
# =============================================================================

class TestPhoneRedaction:
    """Test phone number detection and redaction."""

    def test_phone_with_dashes(self):
        """Phone with dashes: 555-123-4567."""
        result = redact_pii("Call me at 555-123-4567")
        assert "[REDACTED_PHONE]" in result.redacted_text
        assert "555-123-4567" not in result.redacted_text
        assert "PHONE" in result.pii_types_found

    def test_phone_with_dots(self):
        """Phone with dots: 555.123.4567."""
        result = redact_pii("Phone: 555.123.4567")
        assert "[REDACTED_PHONE]" in result.redacted_text

    def test_phone_with_parens(self):
        """Phone with parentheses: (555) 123-4567."""
        result = redact_pii("Call (555) 123-4567")
        assert "[REDACTED_PHONE]" in result.redacted_text

    def test_phone_with_country_code(self):
        """Phone with country code: +1-555-123-4567."""
        result = redact_pii("International: +1-555-123-4567")
        assert "[REDACTED_PHONE]" in result.redacted_text

    def test_phone_with_spaces(self):
        """Phone with spaces: 555 123 4567."""
        result = redact_pii("Number is 555 123 4567")
        assert "[REDACTED_PHONE]" in result.redacted_text

    def test_phone_no_area_code_separator(self):
        """Phone: 5551234567."""
        result = redact_pii("Dial 5551234567")
        assert "[REDACTED_PHONE]" in result.redacted_text


# =============================================================================
# Multiple PII Types in One Text
# =============================================================================

class TestMultiplePIITypes:
    """Test redaction of multiple PII types in a single text."""

    def test_phone_and_email(self):
        """Both phone and email in one text."""
        result = redact_pii("Call 555-123-4567 or email jane@co.com")
        assert "[REDACTED_PHONE]" in result.redacted_text
        assert "[REDACTED_EMAIL]" in result.redacted_text
        assert result.pii_count >= 2

    def test_ssn_and_credit_card(self):
        """Both SSN and credit card in one text."""
        result = redact_pii("SSN 123-45-6789, card 4111 1111 1111 1111")
        assert "[REDACTED_SSN]" in result.redacted_text
        assert "[REDACTED_CREDIT_CARD]" in result.redacted_text

    def test_all_four_types(self):
        """All 4 PII types in one text."""
        text = (
            "SSN: 123-45-6789, Card: 4111 1111 1111 1111, "
            "Email: test@example.com, Phone: 555-123-4567"
        )
        result = redact_pii(text)
        assert "[REDACTED_SSN]" in result.redacted_text
        assert "[REDACTED_CREDIT_CARD]" in result.redacted_text
        assert "[REDACTED_EMAIL]" in result.redacted_text
        assert "[REDACTED_PHONE]" in result.redacted_text
        assert result.pii_count >= 4


# =============================================================================
# PII Embedded in Conversation
# =============================================================================

class TestPIIInConversation:
    """Test PII detection when embedded in natural conversation."""

    def test_ssn_in_conversation(self):
        """SSN mentioned naturally in a call."""
        text = (
            "Agent: For verification, can you provide your social security number? "
            "Customer: Sure, it's 456-78-9012. "
            "Agent: Thank you, let me pull up your account."
        )
        result = redact_pii(text)
        assert "[REDACTED_SSN]" in result.redacted_text
        assert "456-78-9012" not in result.redacted_text
        # The rest of the conversation should be preserved
        assert "For verification" in result.redacted_text
        assert "Thank you" in result.redacted_text

    def test_credit_card_in_conversation(self):
        """Credit card read aloud during a call."""
        text = (
            "Customer: I'd like to pay with my card. The number is "
            "4532 0151 2345 6789 and the expiry is 12/25."
        )
        result = redact_pii(text)
        assert "[REDACTED_CREDIT_CARD]" in result.redacted_text
        assert "4532 0151 2345 6789" not in result.redacted_text

    def test_email_in_conversation(self):
        """Email mentioned in a call."""
        text = "Please send the confirmation to my email john.smith@company.com"
        result = redact_pii(text)
        assert "[REDACTED_EMAIL]" in result.redacted_text
        assert "john.smith@company.com" not in result.redacted_text


# =============================================================================
# Clean Text (No PII)
# =============================================================================

class TestCleanText:
    """Test that clean text passes through unchanged."""

    def test_no_pii(self):
        """Text without PII should be unchanged."""
        text = "Hello, how can I help you today?"
        result = redact_pii(text)
        assert result.redacted_text == text
        assert result.pii_found is False
        assert result.pii_count == 0

    def test_empty_text(self):
        """Empty text should return empty."""
        result = redact_pii("")
        assert result.redacted_text == ""
        assert result.pii_found is False

    def test_numbers_that_are_not_pii(self):
        """Regular numbers should not be redacted."""
        text = "Order #12345 was placed on 01/15/2024 for $49.99"
        result = redact_pii(text)
        assert result.pii_found is False
        assert result.redacted_text == text


# =============================================================================
# Transcript-Level Redaction
# =============================================================================

class TestRedactTranscript:
    """Test redaction applied to full TranscriptionResult."""

    def test_redact_full_text_and_segments(self):
        """Both full_text and individual segments should be redacted."""
        transcript = TranscriptionResult(
            call_id="test-123",
            segments=[
                TranscriptionSegment(
                    text="My SSN is 123-45-6789",
                    start=0.0, end=3.0, speaker="Customer", confidence=0.9,
                ),
                TranscriptionSegment(
                    text="Thank you, let me verify that",
                    start=3.0, end=5.0, speaker="Agent", confidence=0.95,
                ),
            ],
            full_text="My SSN is 123-45-6789 Thank you, let me verify that",
        )
        
        redacted = redact_transcript(transcript)
        
        # Full text should be redacted
        assert "[REDACTED_SSN]" in redacted.full_text
        assert "123-45-6789" not in redacted.full_text
        
        # Individual segment should be redacted
        assert "[REDACTED_SSN]" in redacted.segments[0].text
        assert "123-45-6789" not in redacted.segments[0].text
        
        # Clean segment should be unchanged
        assert redacted.segments[1].text == "Thank you, let me verify that"
        
        # Metadata preserved
        assert redacted.call_id == "test-123"
        assert redacted.segments[0].speaker == "Customer"
        assert redacted.segments[0].confidence == 0.9

    def test_redact_preserves_timestamps(self):
        """Redaction should not change segment timestamps."""
        transcript = TranscriptionResult(
            call_id="test-456",
            segments=[
                TranscriptionSegment(
                    text="Call 555-123-4567",
                    start=10.5, end=13.2, speaker="Customer", confidence=0.8,
                ),
            ],
            full_text="Call 555-123-4567",
        )
        
        redacted = redact_transcript(transcript)
        assert redacted.segments[0].start == 10.5
        assert redacted.segments[0].end == 13.2

    def test_redact_empty_transcript(self):
        """Empty transcript should pass through cleanly."""
        transcript = TranscriptionResult(
            call_id="empty",
            segments=[],
            full_text="",
        )
        redacted = redact_transcript(transcript)
        assert redacted.full_text == ""
        assert redacted.segments == []
