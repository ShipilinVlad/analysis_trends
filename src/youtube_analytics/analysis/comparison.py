import gc
import statistics
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from youtube_analytics.analysis.adapters import (
    SENTIMENT_LABELS,
    SentimentAnalyzer,
    SentimentLabel,
    create_sentiment_analyzer,
)
from youtube_analytics.analysis.embeddings import TextEncoder
from youtube_analytics.analysis.evaluation import Metrics, compute_metrics
from youtube_analytics.analysis.finetune import FinetuneSettings, finetune_sentiment
from youtube_analytics.analysis.models import language_group
from youtube_analytics.analysis.training_data import TrainingData, TrainingExample
from youtube_analytics.analysis.vector_sentiment import (
    library_versions,
    split_sizes,
    train_embeddings_logreg,
    write_json,
)
from youtube_analytics.errors import ParserError, StorageError
from youtube_analytics.models import Count, Identifier, NonEmptyString, UtcDatetime
from youtube_analytics.settings import resolve_output_dir

REPORTS_DIR = Path("data/reports/sentiment")
DEFAULT_MODELS = ("xlmr-twitter", "rubert-tiny2", "embeddings-logreg", "xlmr-finetuned")
TRAINED_MODELS = ("embeddings-logreg", "xlmr-finetuned")


class ComparisonError(ParserError):
    pass


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class GroupSummary(_Record):
    support: Count
    accuracy_mean: float = Field(ge=0, le=1)
    macro_f1_mean: float = Field(ge=0, le=1)
    macro_f1_std: float = Field(ge=0)


class ModelSummary(_Record):
    model: NonEmptyString
    model_id: NonEmptyString
    trained: bool
    seeds: tuple[int, ...] | None = None
    coverage: Count
    runs: tuple[Metrics, ...]
    accuracy_mean: float = Field(ge=0, le=1)
    macro_f1_mean: float = Field(ge=0, le=1)
    macro_f1_std: float = Field(ge=0)
    ci_low: float = Field(ge=0, le=1)
    ci_high: float = Field(ge=0, le=1)
    groups: dict[str, GroupSummary]


class ComparisonReport(_Record):
    schema_version: int = Field(default=1, ge=1, le=1, strict=True)
    comparison_id: Identifier
    created_at: UtcDatetime
    sources: dict[str, str]
    annotators: tuple[NonEmptyString, ...] | None = None
    counters: dict[str, Count]
    split_sizes: dict[str, dict[str, dict[str, Count]]]
    test_size: Count
    bootstrap: Count
    confidence: float = Field(default=0.95, gt=0, lt=1)
    models: tuple[ModelSummary, ...]
    versions: dict[str, str]


Run = tuple[str, int | None, list[SentimentLabel]]


def macro_f1(expected: Any, predicted: Any) -> float:
    import numpy

    confusion = numpy.zeros((len(SENTIMENT_LABELS), len(SENTIMENT_LABELS)))
    numpy.add.at(confusion, (expected, predicted), 1)
    true_positive = numpy.diag(confusion)
    actual = confusion.sum(axis=1)
    predicted_total = confusion.sum(axis=0)
    precision = numpy.divide(
        true_positive,
        predicted_total,
        out=numpy.zeros_like(true_positive),
        where=predicted_total > 0,
    )
    recall = numpy.divide(
        true_positive, actual, out=numpy.zeros_like(true_positive), where=actual > 0
    )
    total = precision + recall
    f1 = numpy.divide(
        2 * precision * recall, total, out=numpy.zeros_like(total), where=total > 0
    )
    present = (actual > 0) | (predicted_total > 0)
    return float(f1[present].mean())


def bootstrap_interval(
    expected: Sequence[SentimentLabel],
    runs: Sequence[Sequence[SentimentLabel]],
    *,
    samples: int,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    import numpy

    truth = numpy.array([SENTIMENT_LABELS.index(label) for label in expected])
    predictions = [
        numpy.array([SENTIMENT_LABELS.index(label) for label in run]) for run in runs
    ]
    generator = numpy.random.default_rng(seed)
    scores = []
    for _ in range(samples):
        rows = generator.integers(0, len(truth), len(truth))
        scores.append(
            sum(macro_f1(truth[rows], run[rows]) for run in predictions)
            / len(predictions)
        )
    tail = (1 - confidence) / 2
    low, high = numpy.quantile(scores, [tail, 1 - tail])
    return round(float(low), 4), round(float(high), 4)


def _spread(values: Sequence[float]) -> float:
    return round(statistics.stdev(values), 4) if len(values) > 1 else 0.0


def _summarize(
    name: str,
    model_id: str,
    trained: bool,
    seeds: tuple[int, ...] | None,
    examples: Sequence[TrainingExample],
    runs: Sequence[list[SentimentLabel]],
    samples: int,
) -> ModelSummary:
    metrics = [
        compute_metrics(
            (example.label, label) for example, label in zip(examples, run, strict=True)
        )
        for run in runs
    ]
    groups: dict[str, GroupSummary] = {}
    for group in sorted({language_group(example.language) for example in examples}):
        rows = [
            index
            for index, example in enumerate(examples)
            if language_group(example.language) == group
        ]
        group_metrics = [
            compute_metrics((examples[index].label, run[index]) for index in rows)
            for run in runs
        ]
        groups[group] = GroupSummary(
            support=len(rows),
            accuracy_mean=round(
                statistics.fmean(item.accuracy for item in group_metrics), 4
            ),
            macro_f1_mean=round(
                statistics.fmean(item.macro_f1 for item in group_metrics), 4
            ),
            macro_f1_std=_spread([item.macro_f1 for item in group_metrics]),
        )
    low, high = bootstrap_interval(
        [example.label for example in examples], runs, samples=samples
    )
    return ModelSummary(
        model=name,
        model_id=model_id,
        trained=trained,
        seeds=seeds,
        coverage=len(examples),
        runs=tuple(metrics),
        accuracy_mean=round(statistics.fmean(item.accuracy for item in metrics), 4),
        macro_f1_mean=round(statistics.fmean(item.macro_f1 for item in metrics), 4),
        macro_f1_std=_spread([item.macro_f1 for item in metrics]),
        ci_low=low,
        ci_high=high,
        groups=groups,
    )


def _free_memory() -> None:
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _ratio(value: float) -> str:
    return f"{value:.3f}"


def render_markdown(report: ComparisonReport) -> str:
    groups = sorted({group for model in report.models for group in model.groups})
    lines = [
        "# Сравнение моделей тональности",
        "",
        (
            f"Дата: {report.created_at.strftime('%Y-%m-%d %H:%M')} UTC. "
            f"Тестовая часть: {report.test_size} комментариев. "
            f"Доверительный интервал {int(report.confidence * 100)}% - бутстреп, "
            f"{report.bootstrap} выборок."
        ),
        "",
        "| Модель | Прогонов | Примеров | Accuracy | Macro F1 | ДИ macro F1 | "
        + " | ".join(groups)
        + " |",
        "|---|---|---|---|---|---|" + "---|" * len(groups),
    ]
    for model in report.models:
        score = _ratio(model.macro_f1_mean)
        if len(model.runs) > 1:
            score += f" ± {_ratio(model.macro_f1_std)}"
        cells = [
            (
                f"{_ratio(model.groups[group].macro_f1_mean)} ({model.groups[group].support})"
                if group in model.groups
                else "-"
            )
            for group in groups
        ]
        lines.append(
            f"| `{model.model}` | {len(model.runs)} | {model.coverage} | "
            f"{_ratio(model.accuracy_mean)} | {score} | "
            f"{_ratio(model.ci_low)}-{_ratio(model.ci_high)} | "
            + " | ".join(cells)
            + " |"
        )
    lines += [
        "",
        (
            "По языкам - macro F1 и число примеров. Для моделей с несколькими прогонами "
            "(разные seed) указаны среднее и стандартное отклонение."
        ),
        "",
        "## Размеры частей",
        "",
        "| Часть | Язык | negative | neutral | positive |",
        "|---|---|---|---|---|",
    ]
    for split, languages in report.split_sizes.items():
        for language, counts in languages.items():
            lines.append(
                f"| {split} | {language} | "
                + " | ".join(str(counts.get(label, 0)) for label in SENTIMENT_LABELS)
                + " |"
            )
    lines += ["", "## Модели", ""]
    for model in report.models:
        seeds = f", seed: {', '.join(map(str, model.seeds))}" if model.seeds else ""
        lines.append(f"- `{model.model}`: {model.model_id}{seeds}")
    return "\n".join(lines) + "\n"


def compare_sentiment_models(
    data: TrainingData,
    models: Iterable[str] = DEFAULT_MODELS,
    *,
    finetune_runs: int = 3,
    bootstrap: int = 1000,
    annotators: Iterable[str] | None = None,
    output_dir: Path | None = None,
    analyzer_factory: Callable[[str], SentimentAnalyzer] = create_sentiment_analyzer,
    encoder: TextEncoder | None = None,
    finetune_options: Mapping[str, Any] | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> tuple[ComparisonReport, Path]:
    names = list(dict.fromkeys(models))
    if not names:
        raise ComparisonError("Нужна хотя бы одна модель для сравнения")
    if finetune_runs < 1 or bootstrap < 1:
        raise ComparisonError(
            "Число прогонов и выборок бутстрепа должно быть положительным"
        )
    test = data.subset("test")
    if not test:
        raise ComparisonError("В тестовой части нет примеров")
    notify = on_progress or (lambda message: None)
    summaries: list[ModelSummary] = []
    for name in names:
        notify(f"Модель {name}.")
        if name == "embeddings-logreg":
            received: list[list[SentimentLabel]] = []
            card, _ = train_embeddings_logreg(
                data,
                encoder=encoder,
                annotators=annotators,
                save=False,
                on_test=received.append,
            )
            summary = _summarize(
                name,
                f"{name}+{card.encoder}@{card.encoder_precision}, C={card.regularization}",
                True,
                None,
                test,
                received,
                bootstrap,
            )
        elif name == "xlmr-finetuned":
            runs: list[list[SentimentLabel]] = []
            options = dict(finetune_options or {})
            base = options.pop("settings", None) or FinetuneSettings()
            model_id = name
            for seed in range(finetune_runs):
                notify(f"Дообучение, прогон {seed + 1} из {finetune_runs}.")
                card, _ = finetune_sentiment(
                    data,
                    settings=base.model_copy(update={"seed": seed}),
                    annotators=annotators,
                    save=False,
                    on_test=runs.append,
                    **options,
                )
                model_id = f"{name} ({card.base_model}@{card.precision})"
                _free_memory()
            summary = _summarize(
                name,
                model_id,
                True,
                tuple(range(finetune_runs)),
                test,
                runs,
                bootstrap,
            )
        else:
            analyzer = analyzer_factory(name)
            supported = getattr(analyzer, "languages", None)
            covered = [
                example
                for example in test
                if supported is None or example.language in supported
            ]
            if not covered:
                notify(f"Модель {name} не поддерживает языки тестовой части.")
                continue
            predictions = analyzer.predict(
                [example.text for example in covered],
                [example.language for example in covered],
            )
            summary = _summarize(
                name,
                analyzer.model_id,
                False,
                None,
                covered,
                [[prediction.label for prediction in predictions]],
                bootstrap,
            )
            del analyzer
            _free_memory()
        summaries.append(summary)
    if not summaries:
        raise ComparisonError("Ни одна модель не оценена")
    created = datetime.now(UTC)
    report = ComparisonReport(
        comparison_id=f"cmp_{created.strftime('%Y%m%dT%H%M%SZ')}_{uuid4().hex[:8]}",
        created_at=created,
        sources=dict(sorted(data.sources.items())),
        annotators=None if annotators is None else tuple(sorted(set(annotators))),
        counters=dict(data.counters),
        split_sizes=split_sizes(data),
        test_size=len(test),
        bootstrap=bootstrap,
        models=tuple(summaries),
        versions=library_versions(),
    )
    directory = resolve_output_dir(REPORTS_DIR if output_dir is None else output_dir)
    target = directory / f"{report.comparison_id}.json"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        write_json(target, report.model_dump_json(indent=2) + "\n")
        write_json(target.with_suffix(".md"), render_markdown(report))
    except OSError:
        raise StorageError("Не удалось сохранить сравнение моделей") from None
    return report, target
