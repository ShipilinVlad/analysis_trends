import re
from collections.abc import Mapping
from typing import Any

from youtube_analytics.preprocessing.adapters import (
    PLACEHOLDER,
    LinguisticResult,
    NameSpan,
    register_linguistic_analyzer,
)
from youtube_analytics.preprocessing.names import name_key

SPACY_MODELS = {
    "ru": "ru_core_news_md",
    "en": "en_core_web_md",
    "de": "de_core_news_md",
}
PERSON_LABELS = frozenset({"PER", "PERSON"})
_NAME_WORD = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*")


def looks_like_name(text: str) -> bool:
    words = text.split()
    return bool(words) and all(
        _NAME_WORD.fullmatch(word) and word[0].isupper() for word in words
    )


@register_linguistic_analyzer("spacy")
class SpacyLinguisticAnalyzer:
    adapter_id = "spacy"

    def __init__(
        self, models: Mapping[str, str] = SPACY_MODELS, **options: object
    ) -> None:
        self._names = dict(models)
        self._loaded: dict[str, Any] = {}

    def _pipeline(self, language: str) -> Any:
        if language not in self._loaded:
            import spacy

            self._loaded[language] = spacy.load(
                self._names[language], exclude=["parser", "senter"]
            )
        return self._loaded[language]

    def analyze(self, text: str, language: str | None) -> LinguisticResult:
        if language not in self._names:
            return LinguisticResult()
        document = self._pipeline(language)(text)
        protected = [match.span() for match in PLACEHOLDER.finditer(text)]
        names = [
            entity
            for entity in document.ents
            if entity.label_ in PERSON_LABELS
            and looks_like_name(entity.text)
            and not any(
                entity.start_char < end and entity.end_char > start
                for start, end in protected
            )
        ]
        hidden = protected + [(entity.start_char, entity.end_char) for entity in names]
        lemmas = tuple(
            _lemma(token)
            for token in document
            if _content(token)
            and not any(
                token.idx < end and token.idx + len(token.text) > start
                for start, end in hidden
            )
        )
        return LinguisticResult(
            names=tuple(
                NameSpan(
                    start=entity.start_char,
                    end=entity.end_char,
                    key=name_key(entity.text, language),
                    lemmas=tuple(_lemma(token) for token in entity if _content(token)),
                )
                for entity in names
            ),
            lemmas=lemmas,
        )


def _content(token: Any) -> bool:
    return token.is_alpha and not token.is_stop and len(token.text) > 1


def _lemma(token: Any) -> str:
    return token.lemma_.casefold()
