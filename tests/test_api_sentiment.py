from datetime import UTC, datetime

import pytest
from test_api_jobs import OTHER, VIDEO, FakeYouTube, build, finish

from youtube_analytics.analysis import SentimentPrediction, SentimentScores
from youtube_analytics.api import users as users_module
from youtube_analytics.api.jobs import JobStatus
from youtube_analytics.api.sentiment import period_start


class WordAnalyzer:
    adapter_id = "fake"
    model_id = "fake@fp32"

    def predict(self, texts, languages):
        result = []
        for text in texts:
            label = "positive" if "1" in text else "negative"
            scores = {"negative": 0.1, "neutral": 0.1, "positive": 0.1}
            scores[label] = 0.8
            result.append(SentimentPrediction.from_scores(SentimentScores(**scores)))
        return result


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    monkeypatch.setattr(users_module, "SCRYPT_N", 2**10)
    monkeypatch.setattr(
        "youtube_analytics.settings.EnvironmentSettings.model_config",
        {"env_file": None, "extra": "ignore", "env_ignore_empty": True},
    )
    monkeypatch.setenv("YOUTUBE_API_KEY", "test-key")


@pytest.fixture(autouse=True)
def models(tmp_path, monkeypatch):
    monkeypatch.setenv("YOUTUBE_ANALYTICS_MODELS_DIR", str(tmp_path / "models"))
    return tmp_path / "models"


@pytest.fixture
def setup(tmp_path):
    app, client = build(tmp_path, tmp_path / "exports", FakeYouTube())
    app.state.analyzer_factory = lambda name: (
        app.state.created_analyzers.append(name) or WordAnalyzer()
    )
    job = finish(
        app,
        client.post(
            "/api/jobs/collect",
            json={"mode": "videos", "videos": f"{VIDEO} {OTHER}"},
        ).json(),
    )
    assert job.status == JobStatus.COMPLETED, job.error
    return app, client, job


def test_collection_chains_sentiment_with_default_model(setup):
    app, _, job = setup

    assert job.result["model_id"] == "fake@fp32"
    assert job.result["analyzed_records"] == 4
    assert job.result["analysis_id"].startswith("sent_")
    assert app.state.created_analyzers == ["xlmr-twitter"]


def test_overview_for_charts(setup):
    _, client, job = setup

    body = client.get(
        f"/api/runs/{job.result['run_id']}/sentiment/{job.result['analysis_id']}"
    ).json()

    assert body["overall"] == {
        "negative": 2,
        "neutral": 0,
        "positive": 2,
        "total": 4,
        "index": 0.0,
    }
    assert set(body["by_language"]) == {"ru"}
    assert body["by_scope"]["video"]["total"] == 4
    assert {item["video_id"] for item in body["by_video"]} == {VIDEO, OTHER}
    assert body["timeline"] == [
        {
            "period_start": "2026-11-11",
            "language": "ru",
            "counts": body["by_language"]["ru"],
        }
    ]
    assert body["report"]["model_id"] == "fake@fp32"


def test_comments_with_labels_and_texts(setup):
    _, client, job = setup
    url = f"/api/runs/{job.result['run_id']}/sentiment/{job.result['analysis_id']}/comments"

    positive = client.get(url, params={"label": "positive"}).json()
    one_video = client.get(url, params={"video_id": VIDEO, "limit": 1}).json()
    german = client.get(url, params={"language": "de"}).json()

    assert positive["total"] == 2
    assert all("номер 1" in item["text"] for item in positive["comments"])
    assert positive["comments"][0]["confidence"] == 0.8
    assert (one_video["total"], len(one_video["comments"])) == (2, 1)
    assert german["total"] == 0
    assert client.get(url, params={"label": "great"}).status_code == 422


def test_rerun_with_chosen_model_uses_cache(setup):
    app, client, job = setup

    jobs = [
        finish(
            app,
            client.post(
                "/api/jobs/sentiment",
                json={"run_id": job.result["run_id"], "model": "NONE"},
            ).json(),
        )
        for _ in range(2)
    ]

    assert all(item.status == JobStatus.COMPLETED for item in jobs)
    assert jobs[0].description.endswith("(none)")
    assert jobs[0].result["processing_id"] == job.result["processing_id"]
    assert jobs[0].result["analysis_id"] != jobs[1].result["analysis_id"]
    assert app.state.created_analyzers == ["xlmr-twitter", "none"]
    run = client.get(f"/api/runs/{job.result['run_id']}").json()
    assert len(run["preprocessing"][0]["analyses"]) == 3


def test_trained_model_is_reloaded_after_retraining(setup, models):
    app, client, job = setup
    payload = {"run_id": job.result["run_id"], "model": "embeddings-logreg"}
    (models / "sentiment" / "embeddings-logreg" / "logreg_1").mkdir(parents=True)
    finish(app, client.post("/api/jobs/sentiment", json=payload).json())
    finish(app, client.post("/api/jobs/sentiment", json=payload).json())
    (models / "sentiment" / "embeddings-logreg" / "logreg_2").mkdir()
    finish(app, client.post("/api/jobs/sentiment", json=payload).json())

    assert app.state.created_analyzers.count("embeddings-logreg") == 2
    assert len(app.state.analyzers) == 2


@pytest.mark.parametrize(
    ("payload", "status"),
    [
        ({"model": "bert"}, 422),
        ({"processing_id": "prep_bad"}, 404),
        ({"processing_id": "prep_20261111T000000000000Z_000000000000"}, 404),
    ],
)
def test_invalid_sentiment_requests(setup, payload, status):
    _, client, job = setup

    response = client.post(
        "/api/jobs/sentiment", json={"run_id": job.result["run_id"]} | payload
    )

    assert response.status_code == status


def test_sentiment_needs_current_preprocessing(tmp_path):
    app, client = build(tmp_path, tmp_path / "exports", FakeYouTube())
    job = finish(
        app,
        client.post(
            "/api/jobs/collect",
            json={"mode": "videos", "videos": VIDEO, "preprocess": False},
        ).json(),
    )

    response = client.post("/api/jobs/sentiment", json={"run_id": job.result["run_id"]})

    assert response.status_code == 409
    assert "предобработк" in response.json()["detail"]


@pytest.mark.parametrize(
    "analysis_id",
    ["sent_bad", "..%2F..%2Fx", "sent_20261111T000000000000Z_000000000000"],
)
def test_unknown_analysis(setup, analysis_id):
    _, client, job = setup

    url = f"/api/runs/{job.result['run_id']}/sentiment/{analysis_id}"
    assert client.get(url).status_code == 404
    assert client.get(f"{url}/comments").status_code == 404


@pytest.mark.parametrize(
    ("period", "expected"),
    [("day", "2026-11-12"), ("week", "2026-11-09"), ("month", "2026-11-01")],
)
def test_periods(period, expected):
    assert period_start(datetime(2026, 11, 12, 23, tzinfo=UTC), period) == expected


def test_timeline_period_parameter(setup):
    _, client, job = setup
    url = f"/api/runs/{job.result['run_id']}/sentiment/{job.result['analysis_id']}"

    assert (
        client.get(url, params={"period": "month"}).json()["timeline"][0][
            "period_start"
        ]
        == "2026-11-01"
    )
    assert client.get(url, params={"period": "year"}).status_code == 422
