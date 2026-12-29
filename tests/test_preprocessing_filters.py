import pytest
from pydantic import ValidationError

from youtube_analytics.preprocessing import PreprocessingSettings, prepare_text
from youtube_analytics.preprocessing.adapters import LanguageGuess
from youtube_analytics.preprocessing.filters import (
    apply_filters,
    count_text,
    strip_placeholders,
)
from youtube_analytics.preprocessing.records import language_detector

THRESHOLDS = PreprocessingSettings().thresholds


class FakeDetector:
    adapter_id = "fake"

    def __init__(self, language="ru", confidence=0.9):
        self.guess = LanguageGuess(
            language=language, confidence=confidence if language else 0.0
        )
        self.calls = []

    def detect(self, text):
        self.calls.append(text)
        return self.guess


def run(text, detector=None, group_size=1, thresholds=THRESHOLDS):
    rules = prepare_text(text)
    detector = FakeDetector() if detector is None else detector
    return apply_filters(
        rules.masked_text,
        rules.features,
        thresholds=thresholds,
        detector=detector,
        duplicate_group_size=group_size,
    )


def reasons(result):
    return result.topic_exclusion_reason, result.sentiment_exclusion_reason


def test_placeholders_are_not_letters_or_words():
    masked = "[URL] Привет, [MENTION]! re-upload don't я [PERSON] 42"

    assert strip_placeholders(masked) == "Привет, ! re-upload don't я 42"
    counts = count_text(masked)
    assert counts.letters == 6 + 8 + 4 + 1
    assert counts.words == 3


@pytest.mark.parametrize(
    ("text", "reason", "spam"),
    [
        ("   ", "empty_text", "not_evaluated"),
        ("123 !!! +1", "no_letters", "not_evaluated"),
        ("😀 @user", "no_letters", "not_evaluated"),
        ("😀 https://example.com", "no_letters", "not_evaluated"),
        ("https://example.com", "no_letters", "not_evaluated"),
        ("смотри https://example.com", "link_spam", "spam"),
        ("@one @two @three привет всем участникам канала", "link_spam", "spam"),
    ],
)
def test_rules_before_language_skip_detector(text, reason, spam):
    detector = FakeDetector()

    result = run(text, detector)

    assert reasons(result) == (reason, reason)
    assert result.spam_status == spam
    assert result.language_status == "not_evaluated"
    assert result.language is None
    assert detector.calls == []


def test_link_with_enough_text_is_not_spam():
    detector = FakeDetector()

    result = run("Подробный разбор темы есть здесь https://example.com", detector)

    assert reasons(result) == (None, None)
    assert result.spam_status == "clean"
    assert detector.calls == ["Подробный разбор темы есть здесь"]


def test_long_duplicates_are_copypasta_and_short_duplicates_are_kept():
    long_text = "Подпишись на мой канал там много интересного"

    copied = run(long_text, group_size=3)
    rare = run(long_text, group_size=2)
    short = run("Класс, отличное видео", group_size=50)

    assert reasons(copied) == ("copypasta", "copypasta")
    assert copied.spam_status == "spam"
    assert reasons(rare) == (None, None)
    assert reasons(short) == (None, None)


def test_too_few_letters_is_unknown_language_without_detector():
    detector = FakeDetector()

    result = run("Супер!", detector)

    assert reasons(result) == ("language_unknown", "language_unknown")
    assert result.language_status == "unknown"
    assert result.spam_status == "clean"
    assert detector.calls == []


def test_detector_uncertainty_is_unknown_language():
    result = run("Отличное видео спасибо", FakeDetector(language=None))

    assert reasons(result) == ("language_unknown", "language_unknown")
    assert result.language is None
    assert result.language_confidence == 0


def test_other_language_is_detected_but_excluded():
    result = run("Muy buen video, gracias", FakeDetector("es", 0.8))

    assert reasons(result) == ("unsupported_language", "unsupported_language")
    assert result.language == "es"
    assert result.language_confidence == 0.8
    assert result.language_status == "detected"


def test_short_text_is_excluded_only_from_topics():
    result = run("Отличнейшее видео", FakeDetector("de", 0.7))

    assert reasons(result) == ("too_short_for_topics", None)
    assert result.language == "de"


def test_full_comment_is_included_everywhere():
    result = run("Отличное видео, всё по делу", FakeDetector("en", 0.6))

    assert reasons(result) == (None, None)
    assert (result.language, result.language_confidence) == ("en", 0.6)


def test_thresholds_come_from_settings():
    settings = PreprocessingSettings(
        working_languages=("ru",),
        min_language_letters=3,
        min_topic_words=1,
        copypasta_min_records=2,
        copypasta_min_words=1,
    )

    assert reasons(run("Супер", thresholds=settings.thresholds)) == (None, None)
    assert reasons(
        run("Супер", FakeDetector("en"), thresholds=settings.thresholds)
    ) == ("unsupported_language", "unsupported_language")
    assert reasons(run("Супер", group_size=2, thresholds=settings.thresholds)) == (
        "copypasta",
        "copypasta",
    )


@pytest.mark.parametrize(
    "updates",
    [
        {"working_languages": ()},
        {"working_languages": ("ja",)},
        {"candidate_languages": ("ru", "ru", "en")},
        {"candidate_languages": ("ru",), "working_languages": ("ru",)},
        {"working_languages": ("RU",)},
        {"minimum_relative_distance": 1.0},
        {"min_language_letters": 0},
        {"copypasta_min_records": 1},
        {"language_detector": "fasttext"},
    ],
)
def test_invalid_settings_are_rejected(updates):
    with pytest.raises(ValidationError):
        PreprocessingSettings(**updates)


def test_filter_settings_change_config_hash():
    assert (
        PreprocessingSettings(min_topic_words=4).config_hash
        != PreprocessingSettings().config_hash
    )


def test_detector_is_reused_for_equal_settings():
    first = language_detector(PreprocessingSettings())
    second = language_detector(PreprocessingSettings())
    other = language_detector(PreprocessingSettings(minimum_relative_distance=0.2))

    assert first is second
    assert first is not other


def test_stub_detector_excludes_everything_as_unknown_language():
    settings = PreprocessingSettings(language_detector="none")
    rules = prepare_text("Отличное видео, всё по делу")

    result = apply_filters(
        rules.masked_text,
        rules.features,
        thresholds=settings.thresholds,
        detector=language_detector(settings),
    )

    assert reasons(result) == ("language_unknown", "language_unknown")


@pytest.mark.parametrize("text", ["❤❤❤😊😊", "😂 100", "👍", "🐈‍⬛ !!!"])
def test_emoji_only_text_is_kept_for_sentiment_without_language(text):
    detector = FakeDetector()

    result = run(text, detector)

    assert reasons(result) == ("emoji_only", None)
    assert result.language is None
    assert result.language_status == "not_evaluated"
    assert result.spam_status == "clean"
    assert detector.calls == []


def test_emoji_for_sentiment_can_be_disabled():
    settings = PreprocessingSettings(emoji_for_sentiment=False)

    result = run("❤❤❤😊😊", thresholds=settings.thresholds)

    assert reasons(result) == ("no_letters", "no_letters")
    assert settings.config_hash != PreprocessingSettings().config_hash
