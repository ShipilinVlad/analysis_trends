import os

import pytest

from youtube_analytics.analysis import (
    RUBERT_TINY2,
    XLMR_TWITTER,
    SentimentAnalyzer,
    TransformersSentimentAnalyzer,
    create_sentiment_analyzer,
    models_dir,
)
from youtube_analytics.analysis.transformers_sentiment import MODELS_DIR, label_order

torch = pytest.importorskip("torch")


class FakeTokenizer:
    def __call__(self, texts, **options):
        self.calls = getattr(self, "calls", []) + [list(texts)]
        lengths = torch.tensor([[len(text)] for text in texts], dtype=torch.float32)
        return FakeBatch({"lengths": lengths})


class FakeBatch(dict):
    def to(self, device):
        return self


class FakeOutput:
    def __init__(self, logits):
        self.logits = logits


class FakeModel:
    device = "cpu"

    def __call__(self, lengths):
        positive = (lengths[:, 0] > 5).float() * 4
        return FakeOutput(
            torch.stack([positive * 0, torch.ones_like(positive), positive], dim=1)
        )


def fake_analyzer(batch_size=2, order=(0, 1, 2)):
    analyzer = TransformersSentimentAnalyzer(
        "fake", batch_size=batch_size, device="cpu", precision="fp32"
    )
    tokenizer = FakeTokenizer()
    analyzer._loaded = (torch, tokenizer, FakeModel(), list(order))
    return analyzer, tokenizer


def test_xlmr_is_registered_without_loading_weights(tmp_path, monkeypatch):
    monkeypatch.setenv("YOUTUBE_ANALYTICS_MODELS_DIR", str(tmp_path))

    analyzer = create_sentiment_analyzer("xlmr-twitter", batch_size=8)

    assert isinstance(analyzer, SentimentAnalyzer)
    assert analyzer.model_name == XLMR_TWITTER
    assert analyzer.model_id.startswith(f"{XLMR_TWITTER}@")
    assert analyzer.adapter_id == "transformers"
    assert analyzer._loaded is None
    assert models_dir() == tmp_path


def test_models_dir_defaults_to_project_folder(monkeypatch):
    monkeypatch.delenv("YOUTUBE_ANALYTICS_MODELS_DIR", raising=False)

    assert models_dir() == MODELS_DIR
    assert MODELS_DIR.name == "models"


@pytest.mark.parametrize(
    ("id2label", "expected"),
    [
        ({0: "negative", 1: "neutral", 2: "positive"}, [0, 1, 2]),
        ({0: "Positive", 1: "NEGATIVE", 2: "Neutral"}, [1, 2, 0]),
        ({0: "neautral", 1: "pos", 2: "neg"}, [2, 0, 1]),
    ],
)
def test_model_labels_are_mapped_to_fixed_order(id2label, expected):
    assert label_order(id2label) == expected


@pytest.mark.parametrize(
    "id2label",
    [
        {0: "negative", 1: "positive"},
        {0: "negative", 1: "neutral", 2: "positive", 3: "mixed"},
        {0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"},
        {0: "negative", 1: "negative", 2: "positive"},
    ],
)
def test_unexpected_model_labels_are_rejected(id2label):
    with pytest.raises(ValueError):
        label_order(id2label)


def test_predictions_keep_input_order_with_length_sorted_batches():
    analyzer, tokenizer = fake_analyzer(batch_size=2)
    texts = ["очень длинный текст", "да", "длинный", "ок"]

    predictions = analyzer.predict(texts, ["ru", "ru", None, "ru"])

    assert [prediction.label for prediction in predictions] == [
        "positive",
        "neutral",
        "positive",
        "neutral",
    ]
    assert tokenizer.calls == [["да", "ок"], ["длинный", "очень длинный текст"]]
    assert all(
        abs(sum(prediction.scores.model_dump().values()) - 1) < 1e-3
        for prediction in predictions
    )


def test_identical_texts_are_computed_once():
    analyzer, tokenizer = fake_analyzer(batch_size=8)

    predictions = analyzer.predict(
        ["класс", "очень длинный текст", "класс", "класс"], ["ru", "ru", "ru", None]
    )

    assert tokenizer.calls == [["класс", "очень длинный текст"]]
    assert [prediction.label for prediction in predictions] == [
        "neutral",
        "positive",
        "neutral",
        "neutral",
    ]


def test_precision_is_part_of_model_id(monkeypatch):
    analyzer = TransformersSentimentAnalyzer("fake", device="cpu", precision="fp32")
    assert analyzer.model_id == "fake@fp32"

    monkeypatch.setattr(
        "youtube_analytics.analysis.transformers_sentiment.bf16_supported",
        lambda torch, device: True,
    )
    assert TransformersSentimentAnalyzer("fake", device="cpu").model_id == "fake@bf16"

    monkeypatch.setattr(
        "youtube_analytics.analysis.transformers_sentiment.bf16_supported",
        lambda torch, device: False,
    )
    assert TransformersSentimentAnalyzer("fake", device="cpu").model_id == "fake@fp32"
    with pytest.raises(ValueError, match="bf16"):
        _ = TransformersSentimentAnalyzer(
            "fake", device="cpu", precision="bf16"
        ).model_id


def test_label_order_is_applied_to_probabilities():
    analyzer, _ = fake_analyzer(order=(2, 1, 0))

    assert analyzer.predict(["очень длинный текст"], ["ru"])[0].label == "negative"


def test_empty_input_and_length_mismatch():
    analyzer, _ = fake_analyzer()

    assert analyzer.predict([], []) == []
    with pytest.raises(ValueError):
        analyzer.predict(["a"], [])


@pytest.mark.parametrize(
    "options", [{"batch_size": 0}, {"max_length": 4}, {"precision": "int8"}]
)
def test_invalid_options_are_rejected(options):
    with pytest.raises(ValueError):
        TransformersSentimentAnalyzer("fake", **options)


@pytest.mark.skipif(
    not os.environ.get("YOUTUBE_ANALYTICS_MODEL_TESTS"),
    reason="Нужна скачанная модель: YOUTUBE_ANALYTICS_MODEL_TESTS=1",
)
def test_real_model_on_clear_examples():
    analyzer = create_sentiment_analyzer("xlmr-twitter")

    labels = [
        prediction.label
        for prediction in analyzer.predict(
            [
                "Это лучшее видео, спасибо огромное!",
                "Ужасно, полный отстой, зря потратил время",
                "Thank you so much, I love it!",
                "Das ist schrecklich und langweilig",
                "❤❤❤",
            ],
            ["ru", "ru", "en", "de", None],
        )
    ]

    assert labels == ["positive", "negative", "positive", "negative", "positive"]


def test_rubert_tiny2_is_russian_only(tmp_path, monkeypatch):
    monkeypatch.setenv("YOUTUBE_ANALYTICS_MODELS_DIR", str(tmp_path))

    analyzer = create_sentiment_analyzer("rubert-tiny2", device="cpu", precision="fp32")

    assert analyzer.model_name == RUBERT_TINY2
    assert analyzer.model_id == f"{RUBERT_TINY2}@fp32"
    assert analyzer.languages == frozenset({"ru"})
    assert create_sentiment_analyzer("xlmr-twitter").languages is None
