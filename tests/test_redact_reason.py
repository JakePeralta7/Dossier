"""Golden characterization tests for the shared media error-reason redaction."""

from __future__ import annotations

from pathlib import Path

from app.core.redact import redact_reason

SOURCE_URL = "https://store.example.test/clip.mp4?X-Amz-Signature=SOURCESECRET"


def test_path_source_strips_native_and_posix_spellings() -> None:
    source = Path("/data/host-only/clip.mp4")

    reason = redact_reason(
        RuntimeError(f"cannot open {source} or {source.as_posix()}"),
        source,
    )

    assert str(source) not in reason
    assert source.as_posix() not in reason
    assert "host-only" not in reason
    assert reason == "cannot open or"


def test_url_source_strips_full_url_query_and_queryless_url() -> None:
    source = SOURCE_URL

    reason = redact_reason(
        RuntimeError(
            f"failed on {source} then ?X-Amz-Signature=SOURCESECRET "
            "then https://store.example.test/clip.mp4 done"
        ),
        source,
    )

    assert "SOURCESECRET" not in reason
    assert "store.example.test" not in reason
    assert "X-Amz-Signature" not in reason
    assert reason == "failed on then then done"


def test_foreign_url_signature_never_survives_the_query_truncation() -> None:
    foreign = "https://other.example.test/clip.mp4?X-Amz-Signature=FOREIGNSECRET"

    reason = redact_reason(RuntimeError(f"failed to open {foreign} badly"), SOURCE_URL)

    assert "?" not in reason
    assert "FOREIGNSECRET" not in reason
    assert "X-Amz-Signature" not in reason


def test_strerror_branch_returns_padded_error_stripped_and_query_truncated() -> None:
    class StrErr(Exception):
        strerror = "  cannot open https://other.example.test/c.mp4?sig=STRSECRET  "

    reason = redact_reason(StrErr(), SOURCE_URL)

    assert reason == "cannot open https://other.example.test/c.mp4"
    assert "STRSECRET" not in reason


def test_strerror_that_is_only_a_query_falls_back() -> None:
    class StrErr(Exception):
        strerror = "?sig=STRSECRET"

    assert redact_reason(StrErr(), SOURCE_URL) == "invalid media data"


def test_whitespace_is_collapsed_and_edge_punctuation_stripped() -> None:
    reason = redact_reason(RuntimeError("  :'\"  failed   to\n open  : "), Path("/data/x.mp4"))

    assert reason == "failed to open"


def test_empty_message_falls_back_to_invalid_media_data() -> None:
    assert redact_reason(RuntimeError(""), Path("/data/x.mp4")) == "invalid media data"


def test_message_that_is_only_the_source_falls_back_to_invalid_media_data() -> None:
    assert redact_reason(RuntimeError(SOURCE_URL), SOURCE_URL) == "invalid media data"
