from pathlib import Path

from test_finetune import FAST, loader
from test_vector_sentiment import FakeEncoder, examples

from youtube_analytics import cli
from youtube_analytics.analysis import finetune_sentiment, train_embeddings_logreg


def test_console_trains_model(tmp_path, monkeypatch, capsys):
    received = {}

    def fake_collect(reports, **options):
        received.update(options, reports=reports)
        return examples()

    def fake_train(data, **options):
        return train_embeddings_logreg(
            data, encoder=FakeEncoder(), output_dir=tmp_path / "models", **options
        )

    monkeypatch.setattr(cli, "collect_examples", fake_collect)
    monkeypatch.setattr(cli, "train_embeddings_logreg", fake_train)
    monkeypatch.setattr(cli, "load_labels", dict)
    answers = iter(
        [
            "train-sentiment",
            "",
            "a/preprocessing_report.json",
            "",
            "0=nope",
            "0=negative",
            "user, adjudicated",
            "",
            "exit",
        ]
    )
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))

    cli.run_console(tmp_path / "settings.json")

    output = capsys.readouterr().out
    assert "Нужен хотя бы один отчёт предобработки" in output
    assert "Сопоставление меток пишется так" in output
    assert "train: 18, validation: 18, test: 18" in output
    assert "кросс-валидацией" in output and "Выбрано C=" in output
    assert "Тест (18): accuracy" in output
    assert "  en (9):" in output
    assert "embeddings-logreg" in output
    assert received["annotators"] == ["user", "adjudicated"]
    assert received["label_mapping"] == {"0": "negative"}
    assert received["reports"] == [Path("a/preprocessing_report.json")]


def test_console_finetunes_xlmr(tmp_path, monkeypatch, capsys):
    load, _ = loader()

    def fake_finetune(data, **options):
        return finetune_sentiment(
            data,
            base_model="fake-base",
            settings=FAST,
            device="cpu",
            precision="fp32",
            output_dir=tmp_path / "models",
            loader=load,
            **options,
        )

    monkeypatch.setattr(cli, "collect_examples", lambda reports, **options: examples())
    monkeypatch.setattr(cli, "finetune_sentiment", fake_finetune)
    monkeypatch.setattr(cli, "load_labels", dict)
    answers = iter(
        [
            "train-sentiment",
            "a/preprocessing_report.json",
            "",
            "",
            "",
            "bert",
            "XLMR-finetuned",
            "train-sentiment",
            "a/preprocessing_report.json",
            "",
            "",
            "",
            "back",
            "exit",
        ]
    )
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))

    cli.run_console(tmp_path / "settings.json")

    output = capsys.readouterr().out
    assert "Можно обучить: embeddings-logreg, xlmr-finetuned." in output
    assert "Эпоха 1/6: loss" in output
    assert "(ранняя остановка), лучшая по валидации:" in output
    assert "Устройство: cpu, точность: fp32." in output
    assert "Тест (18): accuracy 1.000, macro F1 1.000" in output
    assert "доступна в analyze-sentiment как xlmr-finetuned" in output
    assert "Обучение отменено." in output


def test_console_compares_models(tmp_path, monkeypatch, capsys):
    from test_model_comparison import factory

    from youtube_analytics.analysis import compare_sentiment_models

    received = {}
    load, _ = loader()

    def fake_compare(data, models, **options):
        received.update(options, models=models)
        options.pop("on_progress")
        return compare_sentiment_models(
            data,
            models,
            output_dir=tmp_path / "reports",
            analyzer_factory=factory({}),
            encoder=FakeEncoder(),
            finetune_options={
                "settings": FAST,
                "base_model": "fake-base",
                "device": "cpu",
                "precision": "fp32",
                "loader": load,
            },
            bootstrap=50,
            **options,
        )

    monkeypatch.setattr(cli, "collect_examples", lambda reports, **options: examples())
    monkeypatch.setattr(cli, "compare_sentiment_models", fake_compare)
    monkeypatch.setattr(cli, "load_labels", dict)
    answers = iter(
        [
            "compare-sentiment",
            "a/preprocessing_report.json",
            "",
            "",
            "",
            "xlmr-twitter, bert",
            "xlmr-twitter, xlmr-finetuned",
            "0",
            "2",
            "exit",
        ]
    )
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))

    cli.run_console(tmp_path / "settings.json")

    output = capsys.readouterr().out
    assert "Неизвестные модели: bert." in output
    assert "Нужно положительное целое число." in output
    assert received["models"] == ["xlmr-twitter", "xlmr-finetuned"]
    assert received["finetune_runs"] == 2
    assert "Тестовая часть: 18." in output
    assert "  xlmr-twitter (18): 1.000, ДИ 1.000-1.000; en 1.000, ru 1.000" in output
    assert "  xlmr-finetuned (18): 1.000 ± 0.000" in output
    assert "Таблица для записки:" in output
    assert len(list((tmp_path / "reports").glob("cmp_*.md"))) == 1
