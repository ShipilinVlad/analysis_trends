import json
import os
import shutil
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any, Literal, Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from youtube_analytics.analysis.adapters import (
    SENTIMENT_LABELS,
    SentimentLabel,
    SentimentPrediction,
    SentimentScores,
    register_sentiment_analyzer,
)
from youtube_analytics.analysis.embeddings import TextEncoder
from youtube_analytics.analysis.evaluation import Metrics, compute_metrics
from youtube_analytics.analysis.models import language_group
from youtube_analytics.analysis.training_data import (
    SPLITS,
    TrainingData,
    TrainingExample,
)
from youtube_analytics.analysis.transformers_sentiment import models_dir
from youtube_analytics.errors import ParserError, StorageError
from youtube_analytics.models import Count, Identifier, NonEmptyString, UtcDatetime

MODEL_NAME = "embeddings-logreg"
C_VALUES = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
MINIMUM_PER_CLASS = 2


class VectorModelError(ParserError):
    pass


class _CardRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class SplitMetrics(_CardRecord):
    overall: Metrics
    groups: dict[str, Metrics] = Field(default_factory=dict)


class ModelCard(_CardRecord):
    schema_version: int = Field(default=1, ge=1, le=1, strict=True)
    model_name: Literal["embeddings-logreg"] = MODEL_NAME
    train_id: Identifier
    created_at: UtcDatetime
    encoder: NonEmptyString
    encoder_precision: Literal["fp32", "bf16"]
    regularization: float = Field(gt=0)
    regularization_search: dict[str, float]
    selection: Literal["cross_validation"] = "cross_validation"
    folds: int = Field(ge=2)
    final_fit: Literal["train", "train_and_validation"]
    class_weight: Literal["balanced"] = "balanced"
    sources: dict[str, str]
    annotators: tuple[NonEmptyString, ...] | None = None
    youtube_review_due_at: UtcDatetime | None = None
    counters: dict[str, Count]
    split_sizes: dict[str, dict[str, dict[str, Count]]]
    validation: SplitMetrics
    test: SplitMetrics | None
    versions: dict[str, str]

    @model_validator(mode="after")
    def validate_search(self) -> Self:
        if not self.regularization_search:
            raise ValueError("Нужен хотя бы один вариант регуляризации")
        return self


class Classifier(_CardRecord):
    labels: tuple[SentimentLabel, ...]
    coefficients: tuple[tuple[float, ...], ...]
    intercepts: tuple[float, ...]

    @model_validator(mode="after")
    def validate_shape(self) -> Self:
        if self.labels != SENTIMENT_LABELS:
            raise ValueError(
                "Классификатор должен иметь классы negative, neutral, positive"
            )
        if len(self.coefficients) != len(self.labels) or len(self.intercepts) != len(
            self.labels
        ):
            raise ValueError("Размеры весов не совпадают с числом классов")
        if len({len(row) for row in self.coefficients}) != 1:
            raise ValueError("Строки весов должны иметь одинаковую длину")
        return self

    def probabilities(self, vectors: Any) -> Any:
        import numpy

        weights = numpy.asarray(self.coefficients, dtype=numpy.float64)
        logits = vectors.astype(numpy.float64) @ weights.T + numpy.asarray(
            self.intercepts
        )
        logits -= logits.max(axis=1, keepdims=True)
        exponent = numpy.exp(logits)
        return exponent / exponent.sum(axis=1, keepdims=True)


def models_root() -> Path:
    return models_dir() / "sentiment" / MODEL_NAME


def library_versions() -> dict[str, str]:
    result = {}
    for package in ("youtube-analytics", "scikit-learn", "torch", "transformers"):
        try:
            result[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    return result


def _fit(vectors: Any, targets: Any, regularization: float) -> Classifier:
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression(
        C=regularization, class_weight="balanced", max_iter=2000, random_state=0
    )
    model.fit(vectors, targets)
    if tuple(int(value) for value in model.classes_) != (0, 1, 2):
        raise VectorModelError("В обучающей части должны быть все три класса")
    return Classifier(
        labels=SENTIMENT_LABELS,
        coefficients=tuple(tuple(float(v) for v in row) for row in model.coef_),
        intercepts=tuple(float(value) for value in model.intercept_),
    )


def _predict(classifier: Classifier, vectors: Any) -> list[SentimentLabel]:
    return [
        SENTIMENT_LABELS[int(index)]
        for index in classifier.probabilities(vectors).argmax(axis=1)
    ]


def _cross_validate(
    vectors: Any, targets: Any, regularization: float, folds: int
) -> float:
    from sklearn.model_selection import StratifiedKFold

    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)
    scores = []
    for train_rows, check_rows in splitter.split(vectors, targets):
        classifier = _fit(vectors[train_rows], targets[train_rows], regularization)
        pairs = [
            (SENTIMENT_LABELS[int(expected)], predicted)
            for expected, predicted in zip(
                targets[check_rows],
                _predict(classifier, vectors[check_rows]),
                strict=True,
            )
        ]
        scores.append(compute_metrics(pairs).macro_f1)
    return round(sum(scores) / len(scores), 4)


def split_metrics(
    examples: Sequence[TrainingExample], predicted: Sequence[SentimentLabel]
) -> SplitMetrics:
    groups: defaultdict[str, list[tuple[SentimentLabel, SentimentLabel]]] = defaultdict(
        list
    )
    pairs = []
    for example, label in zip(examples, predicted, strict=True):
        pair = (example.label, label)
        pairs.append(pair)
        groups[language_group(example.language)].append(pair)
    return SplitMetrics(
        overall=compute_metrics(pairs),
        groups={name: compute_metrics(items) for name, items in sorted(groups.items())},
    )


def split_sizes(data: TrainingData) -> dict[str, dict[str, dict[str, int]]]:
    sizes: dict[str, dict[str, Counter[str]]] = {
        split: defaultdict(Counter) for split in SPLITS
    }
    for example in data.examples:
        sizes[example.split][language_group(example.language)][example.label] += 1
    return {
        split: {group: dict(counts) for group, counts in sorted(groups.items())}
        for split, groups in sizes.items()
    }


def write_json(path: Path, content: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as file:
        file.write(content)
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)


def train_embeddings_logreg(
    data: TrainingData,
    *,
    encoder: TextEncoder | None = None,
    regularization: Iterable[float] = C_VALUES,
    annotators: Iterable[str] | None = None,
    folds: int = 5,
    output_dir: Path | None = None,
    save: bool = True,
    on_test: Callable[[list[SentimentLabel]], None] | None = None,
) -> tuple[ModelCard, Path | None]:
    import numpy

    train = data.subset("train")
    validation = data.subset("validation")
    test = data.subset("test")
    for name, part in (("обучающей", train), ("валидационной", validation)):
        counts = Counter(example.label for example in part)
        if any(counts[label] < MINIMUM_PER_CLASS for label in SENTIMENT_LABELS):
            raise VectorModelError(
                f"В {name} части нужно хотя бы по {MINIMUM_PER_CLASS} примера каждого класса"
            )
    if folds < 2:
        raise VectorModelError("Нужно хотя бы 2 фолда кросс-валидации")
    combined = Counter(example.label for example in train + validation)
    if any(combined[label] < folds for label in SENTIMENT_LABELS):
        raise VectorModelError(
            f"Для кросс-валидации нужно хотя бы по {folds} примеров каждого класса"
        )
    candidates = tuple(sorted(set(regularization)))
    if not candidates or any(value <= 0 for value in candidates):
        raise VectorModelError("Регуляризация должна быть положительной")
    encoder = TextEncoder() if encoder is None else encoder
    vectors = encoder.encode([example.text for example in data.examples])
    index = {id(example): row for row, example in enumerate(data.examples)}

    def matrix(part: Sequence[TrainingExample]) -> Any:
        return vectors[[index[id(example)] for example in part]]

    def targets(part: Sequence[TrainingExample]) -> Any:
        return numpy.array([SENTIMENT_LABELS.index(example.label) for example in part])

    final_part = train + validation
    final_vectors = matrix(final_part)
    final_targets = targets(final_part)
    search = {
        str(value): _cross_validate(final_vectors, final_targets, value, folds)
        for value in candidates
    }
    chosen = max(candidates, key=lambda value: (search[str(value)], -value))
    selected = _fit(matrix(train), targets(train), chosen)
    validation_metrics = split_metrics(
        validation, _predict(selected, matrix(validation))
    )
    final = _fit(final_vectors, final_targets, chosen)
    test_predictions = _predict(final, matrix(test)) if test else []
    created = datetime.now(UTC)
    train_id = f"logreg_{created.strftime('%Y%m%dT%H%M%SZ')}_{uuid4().hex[:8]}"
    card = ModelCard(
        train_id=train_id,
        created_at=created,
        encoder=encoder.model_name,
        encoder_precision=encoder.precision,
        regularization=chosen,
        regularization_search=search,
        folds=folds,
        final_fit="train_and_validation",
        sources=dict(sorted(data.sources.items())),
        annotators=None if annotators is None else tuple(sorted(set(annotators))),
        youtube_review_due_at=data.review_due_at,
        counters=dict(data.counters),
        split_sizes=split_sizes(data),
        validation=validation_metrics,
        test=split_metrics(test, test_predictions) if test else None,
        versions=library_versions(),
    )
    if on_test is not None:
        on_test(test_predictions)
    if not save:
        return card, None
    root = models_root() if output_dir is None else output_dir
    directory = root / train_id
    staging = root / f".{train_id}.tmp"
    try:
        staging.mkdir(parents=True)
        write_json(staging / "classifier.json", final.model_dump_json() + "\n")
        write_json(staging / "card.json", card.model_dump_json(indent=2) + "\n")
        staging.replace(directory)
    except OSError:
        shutil.rmtree(staging, ignore_errors=True)
        raise StorageError("Не удалось сохранить обученную модель") from None
    return card, directory


def latest_model(root: Path | None = None) -> Path | None:
    root = models_root() if root is None else root
    if not root.is_dir():
        return None
    found = sorted(
        path
        for path in root.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )
    return found[-1] if found else None


def load_model(directory: Path) -> tuple[ModelCard, Classifier]:
    try:
        card = ModelCard.model_validate_json(
            (directory / "card.json").read_text(encoding="utf-8")
        )
        classifier = Classifier.model_validate(
            json.loads((directory / "classifier.json").read_text(encoding="utf-8"))
        )
    except (OSError, UnicodeError, ValueError, ValidationError):
        raise VectorModelError(
            f"Не удалось прочитать обученную модель {directory.name}"
        ) from None
    return card, classifier


class EmbeddingsLogregAnalyzer:
    adapter_id = MODEL_NAME

    def __init__(
        self,
        model_path: Path | None = None,
        *,
        encoder: TextEncoder | None = None,
        device: str = "auto",
        batch_size: int = 32,
        **options: object,
    ) -> None:
        directory = latest_model() if model_path is None else Path(model_path)
        if directory is None:
            raise VectorModelError(
                "Нет обученной модели embeddings-logreg. Сначала выполните train-sentiment"
            )
        self.card, self.classifier = load_model(directory)
        self.encoder = (
            TextEncoder(
                self.card.encoder,
                device=device,
                batch_size=batch_size,
            )
            if encoder is None
            else encoder
        )

    @property
    def model_id(self) -> str:
        return f"{MODEL_NAME}/{self.card.train_id}+{self.encoder.encoder_id}"

    def predict(
        self, texts: Sequence[str], languages: Sequence[str | None]
    ) -> list[SentimentPrediction]:
        if len(texts) != len(languages):
            raise ValueError("Число текстов и языков должно совпадать")
        if not texts:
            return []
        probabilities = self.classifier.probabilities(self.encoder.encode(texts))
        return [
            SentimentPrediction.from_scores(SentimentScores.from_values(row))
            for row in probabilities.tolist()
        ]


@register_sentiment_analyzer(MODEL_NAME)
def embeddings_logreg(**options: Any) -> EmbeddingsLogregAnalyzer:
    return EmbeddingsLogregAnalyzer(**options)
