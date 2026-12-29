import json
import random

import pytest
from test_finetune import FAST, loader
from test_vector_sentiment import FakeEncoder, examples

from youtube_analytics.analysis import (
    ComparisonError,
    ComparisonReport,
    NeutralSentimentAnalyzer,
    SentimentPrediction,
    SentimentScores,
    bootstrap_interval,
    compare_sentiment_models,
    compute_metrics,
    macro_f1,
)

numpy = pytest.importorskip("numpy")
LABELS = ("negative", "neutral", "positive")


class WordAnalyzer:
    adapter_id = "fake"

    def __init__(self, name, languages=None):
        self.model_id = f"{name}@fp32"
        self.languages = None if languages is None else frozenset(languages)
        self.calls = []

    def predict(self, texts, languages):
        self.calls.append(list(languages))
        mapping = {"plus": "positive", "zero": "neutral", "minus": "negative"}
        return [
            SentimentPrediction.from_scores(
                SentimentScores(
                    **{
                        label: float(label == mapping[text.split()[0]])
                        for label in LABELS
                    }
                )
            )
            for text in texts
        ]


def factory(created):
    def create(name):
        if name == "neutral":
            created[name] = NeutralSentimentAnalyzer()
        else:
            created[name] = WordAnalyzer(name, ["ru"] if name == "ru-only" else None)
        return created[name]

    return create


def compare(tmp_path, models, **options):
    load, _ = loader()
    return compare_sentiment_models(
        examples(),
        models,
        output_dir=tmp_path,
        encoder=FakeEncoder(),
        finetune_options={
            "settings": FAST,
            "base_model": "fake-base",
            "device": "cpu",
            "precision": "fp32",
            "loader": load,
        },
        bootstrap=200,
        **options,
    )


@pytest.mark.parametrize("seed", range(5))
def test_fast_macro_f1_matches_metrics(seed):
    generator = random.Random(seed)
    expected = [generator.choice(LABELS) for _ in range(40)]
    predicted = [generator.choice(LABELS[: 1 + seed % 3]) for _ in range(40)]

    fast = macro_f1(
        numpy.array([LABELS.index(label) for label in expected]),
        numpy.array([LABELS.index(label) for label in predicted]),
    )

    assert fast == pytest.approx(
        compute_metrics(zip(expected, predicted)).macro_f1, abs=2e-4
    )


def test_bootstrap_interval_surrounds_estimate():
    generator = random.Random(1)
    expected = [generator.choice(LABELS) for _ in range(200)]
    predicted = [
        label if generator.random() < 0.7 else generator.choice(LABELS)
        for label in expected
    ]
    estimate = compute_metrics(zip(expected, predicted)).macro_f1

    low, high = bootstrap_interval(expected, [predicted], samples=300)

    assert low < estimate < high
    assert high - low < 0.2
    assert (low, high) == bootstrap_interval(expected, [predicted], samples=300)


def test_all_model_kinds_are_compared_and_saved(tmp_path):
    created = {}
    messages = []

    report, path = compare(
        tmp_path,
        ["perfect", "ru-only", "neutral", "embeddings-logreg", "xlmr-finetuned"],
        analyzer_factory=factory(created),
        finetune_runs=2,
        annotators=["user"],
        on_progress=messages.append,
    )

    models = {model.model: model for model in report.models}
    assert list(models) == [
        "perfect",
        "ru-only",
        "neutral",
        "embeddings-logreg",
        "xlmr-finetuned",
    ]
    assert models["perfect"].macro_f1_mean == 1.0
    assert models["perfect"].model_id == "perfect@fp32"
    assert models["ru-only"].coverage == 9
    assert set(models["ru-only"].groups) == {"ru"}
    assert set(created["ru-only"].calls[0]) == {"ru"}
    assert models["neutral"].ci_high < 1.0
    assert models["embeddings-logreg"].trained
    assert models["embeddings-logreg"].model_id.startswith(
        "embeddings-logreg+fake-encoder@fp32, C="
    )
    assert len(models["xlmr-finetuned"].runs) == 2
    assert models["xlmr-finetuned"].seeds == (0, 1)
    assert models["xlmr-finetuned"].model_id == "xlmr-finetuned (fake-base@fp32)"
    assert "Дообучение, прогон 2 из 2." in messages
    assert report.test_size == 18
    assert report.annotators == ("user",)
    assert path.parent == tmp_path
    assert ComparisonReport.model_validate_json(path.read_text()) == report
    assert not list(tmp_path.glob("**/*.safetensors"))
    assert "text" not in json.loads(path.read_text())
    markdown = path.with_suffix(".md").read_text()
    assert "| `perfect` | 1 | 18 | 1.000 | 1.000 | 1.000-1.000 |" in markdown
    assert "| `ru-only` | 1 | 9 |" in markdown and "| - |" in markdown
    assert "| `xlmr-finetuned` | 2 | 18 | 1.000 | 1.000 ± 0.000 |" in markdown
    assert "| test | ru | 3 | 3 | 3 |" in markdown


def test_unsupported_model_is_skipped(tmp_path):
    def create(name):
        return WordAnalyzer(name, ["de"] if name == "german" else None)

    messages = []
    report, _ = compare(
        tmp_path,
        ["german", "perfect"],
        analyzer_factory=create,
        on_progress=messages.append,
    )

    assert [model.model for model in report.models] == ["perfect"]
    assert "Модель german не поддерживает языки тестовой части." in messages


@pytest.mark.parametrize(
    ("models", "options", "message"),
    [
        ([], {}, "хотя бы одна"),
        (["perfect"], {"finetune_runs": 0}, "положительным"),
    ],
)
def test_invalid_requests(tmp_path, models, options, message):
    with pytest.raises(ComparisonError, match=message):
        compare(tmp_path, models, analyzer_factory=factory({}), **options)


def test_empty_test_part_is_reported(tmp_path):
    with pytest.raises(ComparisonError, match="тестовой"):
        compare_sentiment_models(
            examples(splits=("train", "validation")),
            ["perfect"],
            analyzer_factory=factory({}),
            output_dir=tmp_path,
        )
