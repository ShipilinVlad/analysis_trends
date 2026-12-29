import json
from collections import Counter

import pytest

from youtube_analytics.analysis import (
    EmbeddingsLogregAnalyzer,
    SentimentAnalyzer,
    TrainingData,
    TrainingExample,
    VectorModelError,
    create_sentiment_analyzer,
    latest_model,
    load_model,
    train_embeddings_logreg,
)

numpy = pytest.importorskip("numpy")
pytest.importorskip("sklearn")

DIRECTIONS = {"plus": 0, "zero": 1, "minus": 2}
LABELS = {"plus": "positive", "zero": "neutral", "minus": "negative"}


class FakeEncoder:
    model_name = "fake-encoder"
    precision = "fp32"
    encoder_id = "fake-encoder@fp32"

    def __init__(self):
        self.calls = 0

    def encode(self, texts):
        self.calls += 1
        rows = []
        for text in texts:
            row = numpy.zeros(4, dtype=numpy.float32)
            row[DIRECTIONS[text.split()[0]]] = 1.0
            row[3] = (hash(text) % 7) / 70
            rows.append(row)
        return numpy.stack(rows)


def examples(count=6, splits=("train", "validation", "test")):
    result = []
    for split in splits:
        for word, label in LABELS.items():
            for n in range(count):
                result.append(
                    TrainingExample(
                        comment_id=f"{split}-{word}-{n}",
                        source_run_id="run",
                        text=f"{word} {split} {n}",
                        language="ru" if n % 2 else "en",
                        label=label,
                        label_source="store",
                        split=split,
                    )
                )
    return TrainingData(
        examples=result,
        counters=Counter(examples=len(result)),
        sources={"run": "youtube"},
    )


def test_training_saves_card_and_classifier(tmp_path):
    encoder = FakeEncoder()

    card, directory = train_embeddings_logreg(
        examples(), encoder=encoder, output_dir=tmp_path, annotators=["user"]
    )

    assert encoder.calls == 1
    assert directory.parent == tmp_path
    assert sorted(path.name for path in directory.iterdir()) == [
        "card.json",
        "classifier.json",
    ]
    assert not list(tmp_path.glob(".*"))
    assert card.encoder == "fake-encoder"
    assert card.final_fit == "train_and_validation"
    assert set(card.regularization_search) == {
        "0.1",
        "0.3",
        "1.0",
        "3.0",
        "10.0",
        "30.0",
        "100.0",
    }
    assert card.validation.overall.macro_f1 == 1.0
    assert card.test is not None and card.test.overall.support == 18
    assert set(card.test.groups) == {"en", "ru"}
    assert card.split_sizes["train"]["ru"] == {
        "positive": 3,
        "neutral": 3,
        "negative": 3,
    }
    assert card.annotators == ("user",)
    assert "scikit-learn" in card.versions
    stored = json.loads((directory / "card.json").read_text())
    assert "text" not in json.dumps(stored).replace("texts", "")
    assert load_model(directory)[0] == card


def test_saved_weights_reproduce_sklearn_probabilities(tmp_path):
    from sklearn.linear_model import LogisticRegression

    data = examples()
    _, directory = train_embeddings_logreg(
        data, encoder=FakeEncoder(), regularization=[1.0], output_dir=tmp_path
    )
    _, classifier = load_model(directory)
    part = data.subset("train") + data.subset("validation")
    vectors = FakeEncoder().encode([example.text for example in part])
    targets = [
        ["negative", "neutral", "positive"].index(example.label) for example in part
    ]
    reference = LogisticRegression(
        C=1.0, class_weight="balanced", max_iter=2000, random_state=0
    ).fit(vectors, targets)

    assert numpy.allclose(
        classifier.probabilities(vectors), reference.predict_proba(vectors), atol=1e-6
    )


def test_analyzer_uses_latest_model(tmp_path, monkeypatch):
    monkeypatch.setenv("YOUTUBE_ANALYTICS_MODELS_DIR", str(tmp_path))
    with pytest.raises(VectorModelError, match="train-sentiment"):
        create_sentiment_analyzer("embeddings-logreg")
    card, directory = train_embeddings_logreg(examples(), encoder=FakeEncoder())

    analyzer = create_sentiment_analyzer("embeddings-logreg", encoder=FakeEncoder())

    assert isinstance(analyzer, SentimentAnalyzer)
    assert latest_model() == directory
    assert directory.is_relative_to(tmp_path / "sentiment" / "embeddings-logreg")
    assert analyzer.model_id == f"embeddings-logreg/{card.train_id}+fake-encoder@fp32"
    predictions = analyzer.predict(["plus a", "minus b", "zero c"], ["ru", "en", None])
    assert [prediction.label for prediction in predictions] == [
        "positive",
        "negative",
        "neutral",
    ]
    assert analyzer.predict([], []) == []
    with pytest.raises(ValueError):
        analyzer.predict(["plus"], [])


def test_analyzer_does_not_load_encoder_weights_early(tmp_path):
    _, directory = train_embeddings_logreg(
        examples(), encoder=FakeEncoder(), output_dir=tmp_path
    )

    analyzer = EmbeddingsLogregAnalyzer(directory, device="cpu")

    assert analyzer.encoder.model_name == "fake-encoder"
    assert analyzer.encoder._loaded is None


def test_missing_class_is_reported(tmp_path):
    data = examples()
    data.examples = [
        example
        for example in data.examples
        if not (example.split == "validation" and example.label == "negative")
    ]

    with pytest.raises(VectorModelError, match="валидационной"):
        train_embeddings_logreg(data, encoder=FakeEncoder(), output_dir=tmp_path)


def test_empty_test_part_is_allowed(tmp_path):
    card, _ = train_embeddings_logreg(
        examples(splits=("train", "validation")),
        encoder=FakeEncoder(),
        output_dir=tmp_path,
    )

    assert card.test is None


@pytest.mark.parametrize("values", [[], [0.0], [-1.0]])
def test_invalid_regularization(tmp_path, values):
    with pytest.raises(VectorModelError):
        train_embeddings_logreg(
            examples(),
            encoder=FakeEncoder(),
            regularization=values,
            output_dir=tmp_path,
        )


def test_broken_model_is_reported(tmp_path):
    directory = tmp_path / "logreg_bad"
    directory.mkdir()
    (directory / "card.json").write_text("{}")

    with pytest.raises(VectorModelError, match="logreg_bad"):
        load_model(directory)


def test_regularization_is_chosen_by_cross_validation(tmp_path):
    card, _ = train_embeddings_logreg(
        examples(), encoder=FakeEncoder(), folds=3, output_dir=tmp_path
    )

    assert card.selection == "cross_validation"
    assert card.folds == 3
    assert all(0 <= score <= 1 for score in card.regularization_search.values())
    best = max(card.regularization_search.values())
    assert card.regularization == min(
        float(value)
        for value, score in card.regularization_search.items()
        if score == best
    )


@pytest.mark.parametrize("folds", [1, 13])
def test_invalid_folds(tmp_path, folds):
    with pytest.raises(VectorModelError):
        train_embeddings_logreg(
            examples(), encoder=FakeEncoder(), folds=folds, output_dir=tmp_path
        )


def test_training_without_saving_reports_test_predictions(tmp_path):
    received = []

    card, directory = train_embeddings_logreg(
        examples(),
        encoder=FakeEncoder(),
        output_dir=tmp_path,
        save=False,
        on_test=received.append,
    )

    assert directory is None
    assert not list(tmp_path.iterdir())
    assert len(received) == 1 and len(received[0]) == card.test.overall.support
    assert received[0][:3] == ["positive"] * 3
