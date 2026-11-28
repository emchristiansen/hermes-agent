"""The redactor on the ``hermes vault fill`` diagnostic path: contact numbers are masked, and a value
a vault fill registered never appears in redacted text. Phone masking is upstream's (O4/O5 ruling,
2026-11-28): a signed quantity of E.164 shape followed by a space is masked like any phone number."""
import pytest

from agent import redact

_CANARY = "canary-vault-value-6f1e2d"  # synthetic, registered as a fill would register a password


@pytest.fixture(autouse=True)
def _enabled(monkeypatch):
    monkeypatch.setattr(redact, "_REDACT_ENABLED", True)
    redact.clear_vault_redaction_values()
    yield
    redact.clear_vault_redaction_values()


def test_contact_number_is_still_masked():
    out = redact.redact_sensitive_text("Phone: +12025550123")
    assert "+12025550123" not in out


def test_registered_vault_value_never_survives_redaction():
    redact.register_vault_redaction_value(_CANARY)
    text = f"fill failed near {_CANARY}; freed +1109262336 bytes"
    out = redact.redact_sensitive_text(text)
    assert _CANARY not in out
    assert "+1109262336" not in out  # upstream's phone mask
