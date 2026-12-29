from collections.abc import Callable
from pathlib import Path

from youtube_analytics.analysis.adapters import sentiment_analyzers
from youtube_analytics.analysis.finetune import latest_finetuned
from youtube_analytics.analysis.vector_sentiment import latest_model

FALLBACK_MODEL = "xlmr-twitter"
MODEL_PRIORITY = ("xlmr-finetuned", "embeddings-logreg", FALLBACK_MODEL)
TRAINED_LOOKUP: dict[str, Callable[[], Path | None]] = {
    "xlmr-finetuned": latest_finetuned,
    "embeddings-logreg": latest_model,
}


def default_model() -> str:
    for name in MODEL_PRIORITY:
        lookup = TRAINED_LOOKUP.get(name)
        if lookup is None or lookup() is not None:
            return name
    return FALLBACK_MODEL


def ordered_models() -> tuple[str, ...]:
    available = sentiment_analyzers()
    first = [name for name in MODEL_PRIORITY if name in available]
    return (*first, *(name for name in available if name not in first))
