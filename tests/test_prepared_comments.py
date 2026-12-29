from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from youtube_analytics.models import CommentRecord
from youtube_analytics.preprocessing import (
    PIPELINE_VERSION,
    RULES_VERSION,
    PreparedComment,
    PreprocessingSettings,
    prepare_comment,
)


def comment(text, identifier="comment", parent_id=None):
    return CommentRecord(
        comment_id=identifier,
        video_id="video",
        parent_id=parent_id,
        text=text,
        published_at="2026-11-11T07:00:00+07:00",
        updated_at="2026-11-12T07:00:00+07:00",
        collected_at="2026-11-13T07:00:00+07:00",
    )


def test_preparation_keeps_source_identity_dates_and_original_unchanged():
    source = comment("  Не согласен с автором! 😀\r\n a@example.com  ")
    original = source.model_dump_json()
    settings = PreprocessingSettings()
    prepared = prepare_comment(source, "source-run", settings)
    assert prepared.source_run_id == "source-run"
    assert prepared.comment_id == source.comment_id
    assert prepared.video_id == source.video_id
    assert prepared.published_at == datetime(2026, 11, 11, tzinfo=UTC)
    assert prepared.source_updated_at == datetime(2026, 11, 12, tzinfo=UTC)
    assert prepared.source_collected_at == datetime(2026, 11, 13, tzinfo=UTC)
    assert prepared.masked_text == "Не согласен с автором! 😀\n[EMAIL]"
    assert prepared.features.emails == 1
    assert prepared.quality_flags == ("has_email",)
    assert prepared.pipeline_version == PIPELINE_VERSION
    assert prepared.rules_version == RULES_VERSION
    assert prepared.config_hash == settings.config_hash
    assert prepared.topic_decision == prepared.sentiment_decision == "included"
    assert prepared.topic_exclusion_reason is prepared.sentiment_exclusion_reason
    assert prepared.topic_exclusion_reason is None
    assert prepared.language == "ru"
    assert 0 < prepared.language_confidence <= 1
    assert prepared.language_status == "detected"
    assert prepared.spam_status == "clean"
    assert prepared.privacy_status == "rules_and_ner"
    assert prepared.lemmas == ("согласный", "автор")
    assert prepared.masked_persons == 0
    assert source.model_dump_json() == original
    assert "a@example.com" not in prepared.model_dump_json()
    assert "text" not in prepared.model_dump()
    assert PreparedComment.model_validate_json(prepared.model_dump_json()) == prepared


@pytest.mark.parametrize("text", ["", " \t\r\n ", "\u200b\u2060\ufeff"])
def test_empty_comment_is_preserved_with_exclusion_reason(text):
    prepared = prepare_comment(comment(text), "source-run")
    assert prepared.comment_id == "comment"
    assert prepared.topic_decision == prepared.sentiment_decision == "excluded"
    assert prepared.topic_exclusion_reason == "empty_text"
    assert prepared.sentiment_exclusion_reason == "empty_text"
    assert prepared.language_status == prepared.spam_status == "not_evaluated"
    assert prepared.language is None
    assert "empty_text" in prepared.quality_flags


@pytest.mark.parametrize(
    ("text", "topic", "sentiment", "spam"),
    [
        ("😀", "emoji_only", None, "clean"),
        ("+1", "no_letters", "no_letters", "not_evaluated"),
        ("Реклама https://example.com", "link_spam", "link_spam", "spam"),
        ("НЕ СОГЛАСЕН!!!", "too_short_for_topics", None, "clean"),
        ("Хорошо", "language_unknown", "language_unknown", "clean"),
    ],
)
def test_short_and_promotional_text_is_kept_with_reasons(text, topic, sentiment, spam):
    prepared = prepare_comment(comment(text), "source-run")
    assert prepared.status == "prepared"
    assert prepared.masked_text
    assert prepared.topic_exclusion_reason == topic
    assert prepared.sentiment_exclusion_reason == sentiment
    assert prepared.sentiment_decision == (
        "included" if sentiment is None else "excluded"
    )
    assert prepared.spam_status == spam


def test_long_character_run_is_only_a_flag():
    prepared = prepare_comment(
        comment("Ахахахахах, это лучшее видео!!!!!!!!!!!!"), "source-run"
    )
    assert "long_character_run" in prepared.quality_flags
    assert prepared.sentiment_decision == prepared.topic_decision == "included"


@pytest.mark.parametrize("present", [None, False, True])
def test_reply_keeps_parent_reference_without_merging_context(present):
    prepared = prepare_comment(
        comment("Ответ", parent_id="parent"),
        "source-run",
        parent_in_corpus=present,
        duplicate_group_id="exact-000001",
    )
    assert prepared.parent_id == "parent"
    assert prepared.parent_in_corpus is present
    assert prepared.parent_context_used is False
    assert prepared.masked_text == "Ответ"
    assert prepared.duplicate_group_id == "exact-000001"


def test_different_contacts_are_not_automatically_grouped_by_masked_text():
    first = prepare_comment(comment("a@example.com", "first"), "source-run")
    second = prepare_comment(comment("b@example.com", "second"), "source-run")
    assert first.masked_text == second.masked_text
    assert first.duplicate_group_id is second.duplicate_group_id is None
    assert first.comment_id != second.comment_id
    assert first.config_hash == second.config_hash


def test_preparation_and_settings_hash_are_reproducible():
    source = comment("текст")
    settings = PreprocessingSettings()
    restored = PreprocessingSettings.model_validate_json(settings.model_dump_json())
    assert restored.config_hash == settings.config_hash
    assert (
        prepare_comment(source, "source-run", settings).model_dump_json()
        == prepare_comment(source, "source-run", restored).model_dump_json()
    )


@pytest.mark.parametrize(
    "updates",
    [
        {"schema_version": True},
        {"privacy_status": "anonymized"},
        {"language_status": "ru"},
        {"spam_status": "spam"},
        {"topic_decision": "accepted"},
        {"topic_decision": "excluded", "exclusion_reason": "empty_text"},
        {"topic_decision": "excluded", "topic_exclusion_reason": "empty_text"},
        {"sentiment_decision": "included", "sentiment_exclusion_reason": None},
        {"language": "ru"},
        {"language_confidence": 0.5},
        {"language_status": "detected"},
        {"topic_exclusion_reason": "too_short_for_topics"},
        {"source_updated_at": "2026-11-11T00:00:00"},
        {"original_text": "private"},
        {"parent_in_corpus": True},
    ],
)
def test_contract_rejects_unsupported_or_inconsistent_claims(updates):
    payload = prepare_comment(comment("текст"), "source-run").model_dump() | updates
    with pytest.raises(ValidationError):
        PreparedComment.model_validate(payload)


@pytest.mark.parametrize(
    "updates",
    [
        {"sentiment_decision": "excluded", "sentiment_exclusion_reason": "emoji_only"},
        {"language": "ru", "language_status": "detected", "language_confidence": 0.5},
        {"spam_status": "not_evaluated"},
    ],
)
def test_emoji_only_contract(updates):
    payload = prepare_comment(comment("❤❤❤"), "source-run").model_dump()
    assert payload["topic_exclusion_reason"] == "emoji_only"
    with pytest.raises(ValidationError):
        PreparedComment.model_validate(payload | updates)
