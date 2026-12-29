import pytest

from youtube_analytics.preprocessing import (
    exact_duplicate_groups,
    normalize_text,
    prepare_text,
)


@pytest.mark.parametrize("text", ["", " \t\n", "\u200b\ufeff\u2060", "\u0301\ufe0f"])
def test_empty_or_non_visible_text_is_excluded_only_from_derived_input(
    text: str,
) -> None:
    result = prepare_text(text)

    assert result.features.is_empty
    assert result.excluded_from_text_models
    assert result.exclusion_reason == "empty_text"
    assert result.privacy_status == "rules_only_unverified"


@pytest.mark.parametrize(
    "text", ["да", "нет", "!!!", "🔥", "+1", "ужас 😡", "КУПИ СЕЙЧАС"]
)
def test_short_emotional_or_promotional_text_is_not_automatically_excluded(
    text: str,
) -> None:
    result = prepare_text(text)

    assert not result.features.is_empty
    assert not result.excluded_from_text_models
    assert result.exclusion_reason is None
    assert result.masked_text == text


def test_normalization_preserves_meaning_case_negation_and_emoji_sequences() -> None:
    source = "  НЕ\tхорошо!!!\r\n e\u0301 👩\u200d💻\rДА  "

    result = prepare_text(source)

    assert result.masked_text == "НЕ хорошо!!!\né 👩\u200d💻\nДА"
    assert source.startswith("  НЕ\t")
    assert normalize_text(result.masked_text) == result.masked_text


def test_contacts_are_masked_without_removing_expressive_punctuation() -> None:
    result = prepare_text(
        "Пиши user+tag@example.com, +7 (999) 123-45-67 или @nickname!!! 🔥"
    )

    assert result.masked_text == "Пиши [EMAIL], [PHONE] или [MENTION]!!! 🔥"
    assert result.features.emails == 1
    assert result.features.phone_candidates == 1
    assert result.features.mentions == 1
    assert not result.excluded_from_text_models


def test_url_takes_precedence_over_contacts_inside_query_and_balances_parentheses() -> (
    None
):
    result = prepare_text(
        "См. (https://example.com/a_(b)?email=user@example.com), www.example.org!"
    )

    assert result.masked_text == "См. ([URL]), [URL]!"
    assert result.features.urls == 2
    assert result.features.emails == 0
    assert result.features.mentions == 0


def test_dates_prices_and_short_numbers_are_not_phone_candidates() -> None:
    text = "2026-11-11, 11/11/2026, 500 рублей и 12345"

    result = prepare_text(text)

    assert result.masked_text == text
    assert result.features.phone_candidates == 0


def test_candidate_number_is_not_claimed_as_verified_phone_or_full_anonymization() -> (
    None
):
    result = prepare_text("Номер заказа 1234567890, Иван Петров")

    assert result.masked_text == "Номер заказа [PHONE], Иван Петров"
    assert "has_phone_candidate" in result.flags
    assert result.privacy_status == "rules_only_unverified"
    assert not result.excluded_from_text_models


def test_features_describe_normalized_input_without_spam_classification() -> None:
    result = prepare_text("Неееет!!! 123 🔥")

    assert result.features.longest_character_run == 4
    assert result.features.digits == 3
    assert result.features.symbols == 1
    assert result.features.letters == 6
    assert not result.features.symbols_only
    assert "spam" not in result.flags


def test_duplicate_groups_preserve_occurrences_case_and_pre_masking_distinctions() -> (
    None
):
    groups = exact_duplicate_groups(
        [" да ", "да", "Да", "user1@example.com", "user2@example.com", "", " "]
    )

    assert len(groups) == 7
    assert groups[0] is not None and groups[0] == groups[1]
    assert groups[2:] == (None, None, None, None, None)


def test_duplicate_group_ids_are_local_and_contain_no_source_text_or_public_hash() -> (
    None
):
    texts = ["first@example.com", "first@example.com", "второй", "второй"]

    assert exact_duplicate_groups(texts) == (
        "exact-000001",
        "exact-000001",
        "exact-000002",
        "exact-000002",
    )


@pytest.mark.parametrize("value", [None, 42, b"text"])
def test_non_text_input_is_rejected_without_including_value_in_error(
    value: object,
) -> None:
    with pytest.raises(TypeError, match="Текст должен быть строкой"):
        normalize_text(value)
