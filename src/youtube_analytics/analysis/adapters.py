import math
from collections.abc import Callable, Sequence
from typing import Literal, Protocol, Self, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator

from youtube_analytics.errors import ParserError

SentimentLabel = Literal["negative", "neutral", "positive"]
SENTIMENT_LABELS: tuple[SentimentLabel, ...] = ("negative", "neutral", "positive")


class SentimentScores(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    negative: float = Field(ge=0, le=1)
    neutral: float = Field(ge=0, le=1)
    positive: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def validate_distribution(self) -> Self:
        if not math.isclose(
            self.negative + self.neutral + self.positive, 1.0, abs_tol=1e-3
        ):
            raise ValueError("Вероятности классов должны в сумме давать 1")
        return self

    @classmethod
    def from_values(cls, values: Sequence[float]) -> Self:
        if len(values) != len(SENTIMENT_LABELS):
            raise ValueError("Нужны вероятности трёх классов")
        return cls(
            **{
                label: round(float(value), 6)
                for label, value in zip(SENTIMENT_LABELS, values, strict=True)
            }
        )

    @property
    def best(self) -> SentimentLabel:
        return max(SENTIMENT_LABELS, key=lambda label: getattr(self, label))


class SentimentPrediction(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    label: SentimentLabel
    scores: SentimentScores

    @model_validator(mode="after")
    def validate_label(self) -> Self:
        if getattr(self.scores, self.label) < max(
            getattr(self.scores, label) for label in SENTIMENT_LABELS
        ):
            raise ValueError("Метка должна иметь наибольшую вероятность")
        return self

    @classmethod
    def from_scores(cls, scores: SentimentScores) -> Self:
        return cls(label=scores.best, scores=scores)


@runtime_checkable
class SentimentAnalyzer(Protocol):
    @property
    def adapter_id(self) -> str: ...

    @property
    def model_id(self) -> str: ...

    def predict(
        self, texts: Sequence[str], languages: Sequence[str | None]
    ) -> list[SentimentPrediction]: ...


class NeutralSentimentAnalyzer:
    adapter_id = "none"
    model_id = "none"

    def __init__(self, **options: object) -> None:
        pass

    def predict(
        self, texts: Sequence[str], languages: Sequence[str | None]
    ) -> list[SentimentPrediction]:
        if len(texts) != len(languages):
            raise ValueError("Число текстов и языков должно совпадать")
        return [
            SentimentPrediction.from_scores(
                SentimentScores(negative=0.0, neutral=1.0, positive=0.0)
            )
            for _ in texts
        ]


_ANALYZERS: dict[str, Callable[..., SentimentAnalyzer]] = {
    "none": NeutralSentimentAnalyzer
}


def register_sentiment_analyzer(
    name: str,
) -> Callable[[Callable[..., SentimentAnalyzer]], Callable[..., SentimentAnalyzer]]:
    def register(
        factory: Callable[..., SentimentAnalyzer],
    ) -> Callable[..., SentimentAnalyzer]:
        if name in _ANALYZERS:
            raise ValueError(f"Адаптер {name} уже зарегистрирован")
        _ANALYZERS[name] = factory
        return factory

    return register


def sentiment_analyzers() -> tuple[str, ...]:
    return tuple(_ANALYZERS)


def create_sentiment_analyzer(name: str, **options: object) -> SentimentAnalyzer:
    try:
        factory = _ANALYZERS[name]
    except KeyError:
        raise ParserError(f"Неизвестная модель тональности: {name}") from None
    return factory(**options)
