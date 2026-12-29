import pytest

from youtube_analytics import cli
from youtube_analytics.analysis import (
    FALLBACK_MODEL,
    default_model,
    ordered_models,
    sentiment_analyzers,
)


@pytest.fixture
def models(tmp_path, monkeypatch):
    monkeypatch.setenv("YOUTUBE_ANALYTICS_MODELS_DIR", str(tmp_path))
    return tmp_path / "sentiment"


def trained(models, name, train_id):
    (models / name / train_id).mkdir(parents=True)


def test_fallback_without_trained_models(models):
    assert default_model() == FALLBACK_MODEL == "xlmr-twitter"


def test_logreg_is_used_when_only_it_is_trained(models):
    trained(models, "embeddings-logreg", "logreg_1")
    (models / "xlmr-finetuned" / ".xlmr_tmp.tmp").mkdir(parents=True)

    assert default_model() == "embeddings-logreg"


def test_finetuned_model_has_priority(models):
    trained(models, "embeddings-logreg", "logreg_1")
    trained(models, "xlmr-finetuned", "xlmr_1")

    assert default_model() == "xlmr-finetuned"


def test_models_are_listed_by_priority():
    order = ordered_models()

    assert order[:3] == ("xlmr-finetuned", "embeddings-logreg", "xlmr-twitter")
    assert set(order) == set(sentiment_analyzers())
    assert order.index("rubert-tiny2") > 2


def test_console_uses_default_and_warns_about_fallback(models, monkeypatch, capsys):
    received = []

    def fake_analyze(path, *, model, on_progress):
        received.append(model)
        raise cli.ParserError("остановлено")

    monkeypatch.setattr(cli, "analyze_sentiment", fake_analyze)
    answers = iter(
        [
            "analyze-sentiment",
            "a.json",
            "",
            "analyze-sentiment",
            "a.json",
            "NONE",
            "exit",
        ]
    )
    prompts = []

    def answer(prompt):
        prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr("builtins.input", answer)

    cli.run_console(models.parent / "settings.json")

    output = capsys.readouterr().out
    assert received == ["xlmr-twitter", "none"]
    assert any(
        prompt.startswith("Модель (xlmr-finetuned, embeddings-logreg, xlmr-twitter,")
        and "пустой ввод - xlmr-twitter" in prompt
        for prompt in prompts
    )
    assert output.count("Обученных моделей нет") == 1
