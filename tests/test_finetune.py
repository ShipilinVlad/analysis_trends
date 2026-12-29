from types import SimpleNamespace

import pytest
from test_vector_sentiment import examples

from youtube_analytics.analysis import (
    FinetunedSentimentAnalyzer,
    FinetuneError,
    FinetuneSettings,
    SentimentAnalyzer,
    create_sentiment_analyzer,
    finetune_sentiment,
    latest_finetuned,
    load_finetune_card,
)

torch = pytest.importorskip("torch")

WORDS = ("minus", "zero", "plus")


class FakeBatch(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    def __init__(self):
        self.saved = None

    def __call__(self, texts, **options):
        rows = [[float(text.split()[0] == word) for word in WORDS] for text in texts]
        return FakeBatch({"features": torch.tensor(rows)})

    def save_pretrained(self, path):
        self.saved = path
        (path / "tokenizer.json").write_text("{}")


class FakeModel(torch.nn.Module):
    def __init__(self, id2label):
        super().__init__()
        torch.manual_seed(0)
        self.classifier = torch.nn.Linear(3, 3)
        self.config = SimpleNamespace(id2label=id2label, label2id={})

    @property
    def device(self):
        return "cpu"

    def forward(self, features):
        return SimpleNamespace(logits=self.classifier(features))

    def save_pretrained(self, path):
        torch.save(self.state_dict(), path / "model.pt")
        (path / "config.json").write_text(str(self.config.id2label))


def loader(id2label=None):
    created = {}

    def load(name):
        created["model"] = FakeModel(
            id2label or {0: "negative", 1: "neutral", 2: "positive"}
        )
        created["tokenizer"] = FakeTokenizer()
        created["name"] = name
        return created["tokenizer"], created["model"]

    return load, created


FAST = FinetuneSettings(max_epochs=6, patience=2, learning_rate=0.5, batch_size=4)


def train(tmp_path, data=None, settings=FAST, **options):
    load, created = loader(options.pop("id2label", None))
    card, directory = finetune_sentiment(
        examples() if data is None else data,
        base_model="fake-base",
        settings=settings,
        device="cpu",
        precision="fp32",
        output_dir=tmp_path,
        loader=load,
        **options,
    )
    return card, directory, created


def test_finetune_learns_saves_model_and_card(tmp_path):
    progress = []

    card, directory, created = train(
        tmp_path, annotators=["user"], on_progress=progress.append
    )

    assert created["name"] == "fake-base"
    assert sorted(path.name for path in directory.iterdir()) == [
        "card.json",
        "config.json",
        "model.pt",
        "tokenizer.json",
    ]
    assert not list(tmp_path.glob(".*"))
    assert card.validation.overall.macro_f1 == 1.0
    assert card.test is not None and card.test.overall.macro_f1 == 1.0
    assert set(card.test.groups) == {"en", "ru"}
    assert card.base_model == "fake-base"
    assert card.precision == "fp32"
    assert card.annotators == ("user",)
    assert card.class_weights == {"negative": 1.0, "neutral": 1.0, "positive": 1.0}
    assert [item.epoch for item in card.history] == [p.epoch for p in progress]
    assert card.best_epoch == min(
        item.epoch for item in card.history if item.validation_macro_f1 == 1.0
    )
    assert load_finetune_card(directory) == card


def test_early_stopping_restores_best_epoch(tmp_path):
    card, _, created = train(tmp_path)

    assert card.stopped_early
    assert len(card.history) == card.best_epoch + FAST.patience
    features = torch.eye(3)
    predicted = created["model"](features).logits.argmax(dim=1).tolist()
    assert predicted == [0, 1, 2]


def test_model_label_order_is_respected_and_normalized(tmp_path):
    card, _, created = train(
        tmp_path, id2label={0: "Positive", 1: "Negative", 2: "Neutral"}
    )

    assert card.test.overall.macro_f1 == 1.0
    assert created["model"].config.id2label == {
        1: "negative",
        2: "neutral",
        0: "positive",
    }
    assert created["model"].config.label2id["positive"] == 0


def test_unknown_model_labels_are_reported(tmp_path):
    with pytest.raises(FinetuneError, match="negative, neutral, positive"):
        train(tmp_path, id2label={0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"})


def test_missing_class_is_reported(tmp_path):
    data = examples()
    data.examples = [
        example
        for example in data.examples
        if not (example.split == "train" and example.label == "neutral")
    ]

    with pytest.raises(FinetuneError, match="обучающей"):
        train(tmp_path, data=data)


def test_unbalanced_classes_get_weights(tmp_path):
    data = examples()
    data.examples = [
        example
        for example in data.examples
        if not (
            example.split == "train"
            and example.label == "negative"
            and example.comment_id[-1] in "2345"
        )
    ]

    card, _, _ = train(tmp_path, data=data)

    assert card.class_weights["negative"] > 1 > card.class_weights["neutral"]


def test_analyzer_uses_latest_finetuned_model(tmp_path, monkeypatch):
    monkeypatch.setenv("YOUTUBE_ANALYTICS_MODELS_DIR", str(tmp_path))
    with pytest.raises(FinetuneError, match="train-sentiment"):
        create_sentiment_analyzer("xlmr-finetuned")
    card, directory, created = train(
        tmp_path / "sentiment" / "xlmr-finetuned", settings=FAST
    )

    analyzer = create_sentiment_analyzer(
        "xlmr-finetuned", device="cpu", precision="fp32"
    )

    assert isinstance(analyzer, SentimentAnalyzer)
    assert isinstance(analyzer, FinetunedSentimentAnalyzer)
    assert latest_finetuned() == directory
    assert analyzer.model_name == str(directory)
    assert analyzer.model_id == f"xlmr-finetuned/{card.train_id}@fp32"
    assert analyzer._loaded is None
    analyzer._loaded = (torch, created["tokenizer"], created["model"], [0, 1, 2])
    labels = [
        prediction.label
        for prediction in analyzer.predict(["plus a", "minus b"], ["ru", None])
    ]
    assert labels == ["positive", "negative"]


def test_broken_card_is_reported(tmp_path):
    (tmp_path / "xlmr_bad").mkdir()

    with pytest.raises(FinetuneError, match="xlmr_bad"):
        load_finetune_card(tmp_path / "xlmr_bad")


@pytest.mark.parametrize(
    "values", [{"max_epochs": 0}, {"patience": 0}, {"learning_rate": 0}]
)
def test_invalid_settings(values):
    with pytest.raises(ValueError):
        FinetuneSettings(**values)


def test_finetune_without_saving_reports_test_predictions(tmp_path):
    received = []

    card, directory, _ = train(tmp_path, save=False, on_test=received.append)

    assert directory is None
    assert not list(tmp_path.iterdir())
    assert len(received[0]) == card.test.overall.support
    assert received[0][-3:] == ["negative"] * 3
