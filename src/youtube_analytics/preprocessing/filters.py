import re
import unicodedata
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from youtube_analytics.preprocessing.adapters import (
    PLACEHOLDER,
    LanguageCode,
    LanguageDetector,
    LanguageGuess,
)
from youtube_analytics.preprocessing.rules import TextFeatures

FilterReason = Literal[
    "empty_text",
    "no_letters",
    "emoji_only",
    "link_spam",
    "copypasta",
    "language_unknown",
    "unsupported_language",
    "too_short_for_topics",
]
SPAM_REASONS = ("link_spam", "copypasta")
TOPIC_ONLY_REASONS = ("too_short_for_topics", "emoji_only")
_WORD = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*")


class FilterThresholds(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    working_languages: tuple[LanguageCode, ...]
    min_language_letters: int = Field(ge=1, strict=True)
    link_spam_min_letters: int = Field(ge=0, strict=True)
    link_spam_placeholders: int = Field(ge=1, strict=True)
    copypasta_min_records: int = Field(ge=2, strict=True)
    copypasta_min_words: int = Field(ge=1, strict=True)
    min_topic_words: int = Field(ge=1, strict=True)
    emoji_for_sentiment: bool = Field(strict=True)


class TextCounts(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    letters: int = Field(ge=0)
    words: int = Field(ge=0)


class FilterResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    language: LanguageCode | None = None
    language_confidence: float = Field(default=0.0, ge=0, le=1)
    language_status: Literal["detected", "unknown", "not_evaluated"]
    spam_status: Literal["clean", "spam", "not_evaluated"]
    topic_exclusion_reason: FilterReason | None
    sentiment_exclusion_reason: FilterReason | None


def strip_placeholders(masked_text: str) -> str:
    return " ".join(PLACEHOLDER.sub(" ", masked_text).split())


def count_text(masked_text: str) -> TextCounts:
    text = strip_placeholders(masked_text)
    return TextCounts(
        letters=sum(character.isalpha() for character in text),
        words=sum(
            1
            for match in _WORD.finditer(text)
            if sum(character.isalpha() for character in match.group()) >= 2
        ),
    )


def has_emoji(text: str) -> bool:
    return any(unicodedata.category(character) == "So" for character in text)


def _excluded(
    reason: FilterReason,
    *,
    spam: Literal["clean", "spam", "not_evaluated"],
    guess: LanguageGuess | None = None,
    language_status: Literal["detected", "unknown", "not_evaluated"] = "not_evaluated",
) -> FilterResult:
    return FilterResult(
        language=None if guess is None else guess.language,
        language_confidence=0.0 if guess is None else guess.confidence,
        language_status=language_status,
        spam_status=spam,
        topic_exclusion_reason=reason,
        sentiment_exclusion_reason=reason,
    )


def apply_filters(
    masked_text: str,
    features: TextFeatures,
    *,
    thresholds: FilterThresholds,
    detector: LanguageDetector,
    duplicate_group_size: int = 1,
) -> FilterResult:
    if features.is_empty:
        return _excluded("empty_text", spam="not_evaluated")
    counts = count_text(masked_text)
    placeholders = (
        features.urls + features.emails + features.phone_candidates + features.mentions
    )
    if counts.letters == 0:
        if (
            thresholds.emoji_for_sentiment
            and not placeholders
            and has_emoji(masked_text)
        ):
            return FilterResult(
                language_status="not_evaluated",
                spam_status="clean",
                topic_exclusion_reason="emoji_only",
                sentiment_exclusion_reason=None,
            )
        return _excluded("no_letters", spam="not_evaluated")
    if placeholders >= thresholds.link_spam_placeholders or (
        features.urls and counts.letters < thresholds.link_spam_min_letters
    ):
        return _excluded("link_spam", spam="spam")
    if (
        duplicate_group_size >= thresholds.copypasta_min_records
        and counts.words >= thresholds.copypasta_min_words
    ):
        return _excluded("copypasta", spam="spam")
    if counts.letters < thresholds.min_language_letters:
        return _excluded("language_unknown", spam="clean", language_status="unknown")
    guess = detector.detect(strip_placeholders(masked_text))
    if guess.language is None:
        return _excluded("language_unknown", spam="clean", language_status="unknown")
    if guess.language not in thresholds.working_languages:
        return _excluded(
            "unsupported_language",
            spam="clean",
            guess=guess,
            language_status="detected",
        )
    return FilterResult(
        language=guess.language,
        language_confidence=guess.confidence,
        language_status="detected",
        spam_status="clean",
        topic_exclusion_reason="too_short_for_topics"
        if counts.words < thresholds.min_topic_words
        else None,
        sentiment_exclusion_reason=None,
    )
