import re
from collections.abc import Callable, Sequence
from typing import Annotated, Protocol, Self, runtime_checkable

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictStr,
    StringConstraints,
    model_validator,
)

from youtube_analytics.errors import ParserError

LanguageCode = Annotated[str, StringConstraints(strict=True, pattern=r"^[a-z]{2}$")]
PERSON_PLACEHOLDER = "[PERSON]"
PLACEHOLDER = re.compile(r"\[(?:URL|EMAIL|PHONE|MENTION|PERSON)\]")


class _AdapterResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class LanguageGuess(_AdapterResult):
    language: LanguageCode | None
    confidence: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def validate_unknown(self) -> Self:
        if self.language is None and self.confidence != 0:
            raise ValueError("Неопределённый язык не имеет уверенности")
        return self


class NameSpan(_AdapterResult):
    start: int = Field(ge=0, strict=True)
    end: int = Field(gt=0, strict=True)
    key: StrictStr = ""
    lemmas: tuple[StrictStr, ...] = ()

    @model_validator(mode="after")
    def validate_bounds(self) -> Self:
        if self.end <= self.start:
            raise ValueError("Конец фрагмента должен быть больше начала")
        return self


class LinguisticResult(_AdapterResult):
    names: tuple[NameSpan, ...] = ()
    lemmas: tuple[StrictStr, ...] | None = None


@runtime_checkable
class LanguageDetector(Protocol):
    @property
    def adapter_id(self) -> str: ...

    def detect(self, text: str) -> LanguageGuess: ...


@runtime_checkable
class LinguisticAnalyzer(Protocol):
    @property
    def adapter_id(self) -> str: ...

    def analyze(self, text: str, language: str | None) -> LinguisticResult: ...


class UnknownLanguageDetector:
    adapter_id = "none"

    def __init__(self, **options: object) -> None:
        pass

    def detect(self, text: str) -> LanguageGuess:
        return LanguageGuess(language=None, confidence=0.0)


class NoLinguisticAnalyzer:
    adapter_id = "none"

    def __init__(self, **options: object) -> None:
        pass

    def analyze(self, text: str, language: str | None) -> LinguisticResult:
        return LinguisticResult()


_DETECTORS: dict[str, Callable[..., LanguageDetector]] = {
    "none": UnknownLanguageDetector
}
_ANALYZERS: dict[str, Callable[..., LinguisticAnalyzer]] = {
    "none": NoLinguisticAnalyzer
}


def _register[T](registry: dict[str, T], name: str) -> Callable[[T], T]:
    def register(factory: T) -> T:
        if name in registry:
            raise ValueError(f"Адаптер {name} уже зарегистрирован")
        registry[name] = factory
        return factory

    return register


def register_language_detector(
    name: str,
) -> Callable[[Callable[..., LanguageDetector]], Callable[..., LanguageDetector]]:
    return _register(_DETECTORS, name)


def register_linguistic_analyzer(
    name: str,
) -> Callable[[Callable[..., LinguisticAnalyzer]], Callable[..., LinguisticAnalyzer]]:
    return _register(_ANALYZERS, name)


def _create[T](registry: dict[str, Callable[..., T]], name: str, options: dict) -> T:
    try:
        factory = registry[name]
    except KeyError:
        raise ParserError(f"Неизвестный адаптер: {name}") from None
    return factory(**options)


def create_language_detector(name: str, **options: object) -> LanguageDetector:
    return _create(_DETECTORS, name, options)


def create_linguistic_analyzer(name: str, **options: object) -> LinguisticAnalyzer:
    return _create(_ANALYZERS, name, options)


def apply_name_mask(text: str, spans: Sequence[NameSpan]) -> tuple[str, int]:
    protected = [match.span() for match in PLACEHOLDER.finditer(text)]
    accepted: list[tuple[int, int]] = []
    for span in sorted(spans, key=lambda item: (item.start, item.end)):
        start, end = span.start, span.end
        if end > len(text):
            raise ValueError("Фрагмент имени выходит за границы текста")
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if start == end or any(
            start < other_end and end > other_start
            for other_start, other_end in protected
        ):
            continue
        if accepted and start <= accepted[-1][1]:
            accepted[-1] = (accepted[-1][0], max(accepted[-1][1], end))
            continue
        accepted.append((start, end))
    parts: list[str] = []
    position = 0
    for start, end in accepted:
        parts.extend((text[position:start], PERSON_PLACEHOLDER))
        position = end
    parts.append(text[position:])
    return "".join(parts), len(accepted)
