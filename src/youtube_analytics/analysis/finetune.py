import random
import shutil
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from youtube_analytics.analysis.adapters import (
    SENTIMENT_LABELS,
    SentimentLabel,
    register_sentiment_analyzer,
)
from youtube_analytics.analysis.training_data import TrainingData, TrainingExample
from youtube_analytics.analysis.transformers_sentiment import (
    XLMR_TWITTER,
    TransformersSentimentAnalyzer,
    bf16_supported,
    label_order,
    models_dir,
)
from youtube_analytics.analysis.vector_sentiment import (
    SplitMetrics,
    library_versions,
    split_metrics,
    split_sizes,
    write_json,
)
from youtube_analytics.errors import ParserError, StorageError
from youtube_analytics.models import Count, Identifier, NonEmptyString, UtcDatetime

MODEL_NAME = "xlmr-finetuned"


class FinetuneError(ParserError):
    pass


class _CardRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class EpochResult(_CardRecord):
    epoch: int = Field(ge=1)
    train_loss: float = Field(ge=0)
    validation_macro_f1: float = Field(ge=0, le=1)


class FinetuneSettings(_CardRecord):
    max_epochs: int = Field(default=8, ge=1)
    patience: int = Field(default=2, ge=1)
    learning_rate: float = Field(default=2e-5, gt=0)
    weight_decay: float = Field(default=0.01, ge=0)
    warmup_share: float = Field(default=0.1, ge=0, lt=1)
    batch_size: int = Field(default=16, ge=1)
    max_length: int = Field(default=256, ge=8)
    seed: int = 0


class FinetuneCard(_CardRecord):
    schema_version: int = Field(default=1, ge=1, le=1, strict=True)
    model_name: Literal["xlmr-finetuned"] = MODEL_NAME
    train_id: Identifier
    created_at: UtcDatetime
    base_model: NonEmptyString
    device: NonEmptyString
    precision: Literal["fp32", "bf16"]
    settings: FinetuneSettings
    class_weights: dict[str, float]
    history: tuple[EpochResult, ...]
    best_epoch: int = Field(ge=1)
    stopped_early: bool
    sources: dict[str, str]
    annotators: tuple[NonEmptyString, ...] | None = None
    youtube_review_due_at: UtcDatetime | None = None
    counters: dict[str, Count]
    split_sizes: dict[str, dict[str, dict[str, Count]]]
    validation: SplitMetrics
    test: SplitMetrics | None
    versions: dict[str, str]


@dataclass(frozen=True)
class FinetuneProgress:
    epoch: int
    max_epochs: int
    train_loss: float
    validation_macro_f1: float
    best_epoch: int


def models_root() -> Path:
    return models_dir() / "sentiment" / MODEL_NAME


def _load_base(model_name: str) -> tuple[Any, Any]:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=models_dir())
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, cache_dir=models_dir()
    )
    return tokenizer, model


def _resolve_runtime(torch: Any, device: str, precision: str) -> tuple[str, str]:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if precision == "auto":
        precision = "bf16" if bf16_supported(torch, device) else "fp32"
    elif precision == "bf16" and not bf16_supported(torch, device):
        raise FinetuneError("Устройство не поддерживает bf16")
    return device, precision


def _check_parts(data: TrainingData) -> None:
    for name, split in (("обучающей", "train"), ("валидационной", "validation")):
        counts = Counter(example.label for example in data.subset(split))
        if any(counts[label] < 1 for label in SENTIMENT_LABELS):
            raise FinetuneError(f"В {name} части нужны примеры всех трёх классов")


def finetune_sentiment(
    data: TrainingData,
    *,
    base_model: str = XLMR_TWITTER,
    settings: FinetuneSettings | None = None,
    device: str = "auto",
    precision: Literal["auto", "fp32", "bf16"] = "auto",
    annotators: Iterable[str] | None = None,
    output_dir: Path | None = None,
    loader: Callable[[str], tuple[Any, Any]] = _load_base,
    on_progress: Callable[[FinetuneProgress], None] | None = None,
    save: bool = True,
    on_test: Callable[[list[SentimentLabel]], None] | None = None,
) -> tuple[FinetuneCard, Path | None]:
    import torch

    settings = FinetuneSettings() if settings is None else settings
    _check_parts(data)
    device, precision = _resolve_runtime(torch, device, precision)
    random.seed(settings.seed)
    torch.manual_seed(settings.seed)
    tokenizer, model = loader(base_model)
    try:
        order = label_order(model.config.id2label)
    except ValueError as error:
        raise FinetuneError(str(error)) from None
    model.to(device)
    train = data.subset("train")
    validation = data.subset("validation")
    test = data.subset("test")
    counts = Counter(example.label for example in train)
    weights = {
        label: round(len(train) / (len(SENTIMENT_LABELS) * counts[label]), 4)
        for label in SENTIMENT_LABELS
    }
    class_weight = torch.zeros(len(order), device=device)
    for position, label in zip(order, SENTIMENT_LABELS, strict=True):
        class_weight[position] = weights[label]
    loss_function = torch.nn.CrossEntropyLoss(weight=class_weight)
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    parameters = list(model.named_parameters())
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [p for n, p in parameters if not n.endswith(no_decay)],
                "weight_decay": settings.weight_decay,
            },
            {
                "params": [p for n, p in parameters if n.endswith(no_decay)],
                "weight_decay": 0.0,
            },
        ],
        lr=settings.learning_rate,
    )
    steps_per_epoch = -(-len(train) // settings.batch_size)
    total_steps = steps_per_epoch * settings.max_epochs
    warmup = int(total_steps * settings.warmup_share)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (
            (step + 1) / warmup
            if step < warmup
            else max(0.0, (total_steps - step) / max(1, total_steps - warmup))
        ),
    )
    evaluator = TransformersSentimentAnalyzer(
        base_model,
        device=device,
        precision=precision,
        batch_size=settings.batch_size * 2,
        max_length=settings.max_length,
    )
    evaluator._loaded = (torch, tokenizer, model, order)

    def predict(part: Sequence[TrainingExample]) -> list[SentimentLabel]:
        model.eval()
        predictions = evaluator.predict(
            [example.text for example in part], [example.language for example in part]
        )
        return [prediction.label for prediction in predictions]

    def evaluate(part: Sequence[TrainingExample]) -> SplitMetrics:
        return split_metrics(part, predict(part))

    order_targets = {
        label: order[index] for index, label in enumerate(SENTIMENT_LABELS)
    }
    generator = random.Random(settings.seed)
    history: list[EpochResult] = []
    best: tuple[float, int, dict[str, Any]] | None = None
    stale = 0
    for epoch in range(1, settings.max_epochs + 1):
        model.train()
        shuffled = list(train)
        generator.shuffle(shuffled)
        total_loss = 0.0
        for start in range(0, len(shuffled), settings.batch_size):
            batch = shuffled[start : start + settings.batch_size]
            encoded = tokenizer(
                [example.text for example in batch],
                padding=True,
                truncation=True,
                max_length=settings.max_length,
                return_tensors="pt",
            ).to(device)
            targets = torch.tensor(
                [order_targets[example.label] for example in batch], device=device
            )
            with torch.autocast(
                device.split(":")[0],
                dtype=torch.bfloat16,
                enabled=precision == "bf16",
            ):
                logits = model(**encoded).logits
            loss = loss_function(logits.float(), targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.detach()) * len(batch)
        score = evaluate(validation).overall.macro_f1
        history.append(
            EpochResult(
                epoch=epoch,
                train_loss=round(total_loss / len(train), 6),
                validation_macro_f1=score,
            )
        )
        if best is None or score > best[0]:
            state = {
                name: value.detach().to("cpu", copy=True)
                for name, value in model.state_dict().items()
            }
            best = (score, epoch, state)
            stale = 0
        else:
            stale += 1
        if on_progress is not None:
            on_progress(
                FinetuneProgress(
                    epoch=epoch,
                    max_epochs=settings.max_epochs,
                    train_loss=history[-1].train_loss,
                    validation_macro_f1=score,
                    best_epoch=best[1],
                )
            )
        if stale >= settings.patience:
            break
    assert best is not None
    model.load_state_dict(best[2])
    test_predictions = predict(test) if test else []
    created = datetime.now(UTC)
    train_id = f"xlmr_{created.strftime('%Y%m%dT%H%M%SZ')}_{uuid4().hex[:8]}"
    card = FinetuneCard(
        train_id=train_id,
        created_at=created,
        base_model=base_model,
        device=device,
        precision=precision,
        settings=settings,
        class_weights=weights,
        history=tuple(history),
        best_epoch=best[1],
        stopped_early=len(history) < settings.max_epochs,
        sources=dict(sorted(data.sources.items())),
        annotators=None if annotators is None else tuple(sorted(set(annotators))),
        youtube_review_due_at=data.review_due_at,
        counters=dict(data.counters),
        split_sizes=split_sizes(data),
        validation=evaluate(validation),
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
        model.config.id2label = {
            position: label
            for position, label in zip(order, SENTIMENT_LABELS, strict=True)
        }
        model.config.label2id = {
            label: position for position, label in model.config.id2label.items()
        }
        model.save_pretrained(staging)
        tokenizer.save_pretrained(staging)
        write_json(staging / "card.json", card.model_dump_json(indent=2) + "\n")
        staging.replace(directory)
    except OSError:
        shutil.rmtree(staging, ignore_errors=True)
        raise StorageError("Не удалось сохранить дообученную модель") from None
    return card, directory


def latest_finetuned(root: Path | None = None) -> Path | None:
    root = models_root() if root is None else root
    if not root.is_dir():
        return None
    found = [
        path
        for path in root.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    ]
    return max(found) if found else None


def load_finetune_card(directory: Path) -> FinetuneCard:
    try:
        return FinetuneCard.model_validate_json(
            (directory / "card.json").read_text(encoding="utf-8")
        )
    except (OSError, UnicodeError, ValidationError):
        raise FinetuneError(
            f"Не удалось прочитать дообученную модель {directory.name}"
        ) from None


class FinetunedSentimentAnalyzer(TransformersSentimentAnalyzer):
    adapter_id = MODEL_NAME

    def __init__(self, model_path: Path | None = None, **options: Any) -> None:
        directory = latest_finetuned() if model_path is None else Path(model_path)
        if directory is None:
            raise FinetuneError(
                "Нет дообученной модели xlmr-finetuned. Сначала выполните train-sentiment"
            )
        self.card = load_finetune_card(directory)
        super().__init__(str(directory), **options)

    @property
    def model_id(self) -> str:
        return f"{MODEL_NAME}/{self.card.train_id}@{self.precision}"


@register_sentiment_analyzer(MODEL_NAME)
def xlmr_finetuned(**options: Any) -> FinetunedSentimentAnalyzer:
    return FinetunedSentimentAnalyzer(**options)
