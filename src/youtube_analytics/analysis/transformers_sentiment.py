import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from youtube_analytics.analysis.adapters import (
    SENTIMENT_LABELS,
    SentimentPrediction,
    SentimentScores,
    register_sentiment_analyzer,
)
from youtube_analytics.settings import PROJECT_ROOT

XLMR_TWITTER = "cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual"
RUBERT_TINY2 = "seara/rubert-tiny2-russian-sentiment"
MODELS_DIR = PROJECT_ROOT / "models"
_LABEL_ALIASES = {
    "negative": "negative",
    "neg": "negative",
    "neutral": "neutral",
    "neautral": "neutral",
    "neu": "neutral",
    "positive": "positive",
    "pos": "positive",
}


def models_dir() -> Path:
    configured = os.environ.get("YOUTUBE_ANALYTICS_MODELS_DIR")
    return Path(configured) if configured else MODELS_DIR


def label_order(id2label: dict[int, str]) -> list[int]:
    positions: dict[str, int] = {}
    for index, name in id2label.items():
        label = _LABEL_ALIASES.get(str(name).strip().casefold())
        if label is None or label in positions:
            raise ValueError(
                "Модель должна иметь ровно классы negative, neutral, positive"
            )
        positions[label] = int(index)
    if set(positions) != set(SENTIMENT_LABELS):
        raise ValueError("Модель должна иметь ровно классы negative, neutral, positive")
    return [positions[label] for label in SENTIMENT_LABELS]


def bf16_supported(torch: Any, device: str) -> bool:
    try:
        if device.startswith("cuda"):
            return bool(torch.cuda.is_bf16_supported())
        return bool(
            torch.backends.mkldnn.is_available()
            and torch.ops.mkldnn._is_mkldnn_bf16_supported()
        )
    except (AttributeError, RuntimeError):
        return False


class TransformersSentimentAnalyzer:
    adapter_id = "transformers"

    def __init__(
        self,
        model_name: str = XLMR_TWITTER,
        *,
        device: str = "auto",
        precision: Literal["auto", "fp32", "bf16"] = "auto",
        batch_size: int = 32,
        max_length: int = 256,
        cache_dir: Path | None = None,
        languages: Sequence[str] | None = None,
        **options: object,
    ) -> None:
        if batch_size < 1 or max_length < 8:
            raise ValueError("Некорректный размер пакета или длина текста")
        if precision not in ("auto", "fp32", "bf16"):
            raise ValueError("Точность должна быть auto, fp32 или bf16")
        self.model_name = model_name
        self.languages = None if languages is None else frozenset(languages)
        self.batch_size = batch_size
        self.max_length = max_length
        self._device_name = device
        self._precision_name = precision
        self._cache_dir = models_dir() if cache_dir is None else cache_dir
        self._runtime: tuple[str, str] | None = None
        self._loaded: tuple[Any, Any, Any, list[int]] | None = None

    def _resolve(self) -> tuple[str, str]:
        if self._runtime is None:
            import torch

            device = self._device_name
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            precision = self._precision_name
            if precision == "auto":
                precision = "bf16" if bf16_supported(torch, device) else "fp32"
            elif precision == "bf16" and not bf16_supported(torch, device):
                raise ValueError("Устройство не поддерживает bf16")
            self._runtime = (device, precision)
        return self._runtime

    @property
    def device(self) -> str:
        return self._resolve()[0]

    @property
    def precision(self) -> str:
        return self._resolve()[1]

    @property
    def model_id(self) -> str:
        return f"{self.model_name}@{self.precision}"

    def _load(self) -> tuple[Any, Any, Any, list[int]]:
        if self._loaded is None:
            import torch
            from transformers import (
                AutoModelForSequenceClassification,
                AutoTokenizer,
            )

            tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, cache_dir=self._cache_dir
            )
            model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, cache_dir=self._cache_dir
            )
            model.to(self.device).eval()
            order = label_order(model.config.id2label)
            self._loaded = (torch, tokenizer, model, order)
        return self._loaded

    def predict(
        self, texts: Sequence[str], languages: Sequence[str | None]
    ) -> list[SentimentPrediction]:
        if len(texts) != len(languages):
            raise ValueError("Число текстов и языков должно совпадать")
        if not texts:
            return []
        torch, tokenizer, model, order = self._load()
        device, precision = self._resolve()
        unique = sorted(set(texts), key=lambda text: (len(text), text))
        predictions: dict[str, SentimentPrediction] = {}
        with (
            torch.inference_mode(),
            torch.autocast(
                device.split(":")[0],
                dtype=torch.bfloat16,
                enabled=precision == "bf16",
            ),
        ):
            for start in range(0, len(unique), self.batch_size):
                batch = unique[start : start + self.batch_size]
                encoded = tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(model.device)
                probabilities = torch.softmax(model(**encoded).logits.float(), dim=-1)
                for text, row in zip(batch, probabilities.tolist(), strict=True):
                    predictions[text] = SentimentPrediction.from_scores(
                        SentimentScores.from_values(
                            [row[position] for position in order]
                        )
                    )
        return [predictions[text] for text in texts]


@register_sentiment_analyzer("xlmr-twitter")
def xlmr_twitter(**options: Any) -> TransformersSentimentAnalyzer:
    return TransformersSentimentAnalyzer(XLMR_TWITTER, **options)


@register_sentiment_analyzer("rubert-tiny2")
def rubert_tiny2(**options: Any) -> TransformersSentimentAnalyzer:
    return TransformersSentimentAnalyzer(RUBERT_TINY2, languages=("ru",), **options)
