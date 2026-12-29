from collections.abc import Sequence

from youtube_analytics.preprocessing.adapters import (
    LanguageGuess,
    register_language_detector,
)

CANDIDATE_LANGUAGES = (
    "ru",
    "uk",
    "kk",
    "en",
    "de",
    "es",
    "fr",
    "it",
    "pt",
    "pl",
    "nl",
    "tr",
    "sv",
    "cs",
    "id",
)
MINIMUM_RELATIVE_DISTANCE = 0.1


@register_language_detector("lingua")
class LinguaLanguageDetector:
    adapter_id = "lingua"

    def __init__(
        self,
        languages: Sequence[str] = CANDIDATE_LANGUAGES,
        minimum_relative_distance: float = MINIMUM_RELATIVE_DISTANCE,
        **options: object,
    ) -> None:
        from lingua import IsoCode639_1, Language, LanguageDetectorBuilder

        if len(set(languages)) < 2 or not 0 <= minimum_relative_distance < 1:
            raise ValueError("Нужны минимум два языка и расстояние от 0 до 1")
        try:
            selected = [
                Language.from_iso_code_639_1(getattr(IsoCode639_1, code.upper()))
                for code in languages
            ]
        except (AttributeError, ValueError):
            raise ValueError("Неизвестный код языка") from None
        self._detector = (
            LanguageDetectorBuilder.from_languages(*selected)
            .with_minimum_relative_distance(minimum_relative_distance)
            .build()
        )

    def detect(self, text: str) -> LanguageGuess:
        language = self._detector.detect_language_of(text)
        if language is None:
            return LanguageGuess(language=None, confidence=0.0)
        confidence = self._detector.compute_language_confidence(text, language)
        return LanguageGuess(
            language=language.iso_code_639_1.name.lower(),
            confidence=round(min(max(confidence, 0.0), 1.0), 4),
        )
