from datetime import timedelta

import pytest
from fastapi.testclient import TestClient
from test_api_settings import PASSWORD, make_app
from test_source_adapters import comment, youtube_run

from youtube_analytics.analysis import NeutralSentimentAnalyzer, analyze_sentiment
from youtube_analytics.api import users as users_module
from youtube_analytics.models import CollectionSettings
from youtube_analytics.preprocessing import open_comment_source, process_source

COMMENTS = [
    comment("c1", "Котики лучшие, спасибо за видео"),
    comment("c2", "Ответ про котиков", "c1"),
    comment("c3", "Совсем другой текст"),
]


@pytest.fixture(autouse=True)
def fast_hash(monkeypatch):
    monkeypatch.setattr(users_module, "SCRYPT_N", 2**10)


@pytest.fixture
def output(tmp_path):
    return tmp_path / "exports"


@pytest.fixture
def client(tmp_path, output):
    settings = tmp_path / "runtime" / "settings.json"
    settings.parent.mkdir(parents=True)
    settings.write_text(CollectionSettings(output_dir=output).model_dump_json())
    client = TestClient(make_app(tmp_path, settings))
    client.post("/api/auth/login", json={"username": "anna", "password": PASSWORD})
    return client


@pytest.fixture
def run(output):
    storage = youtube_run(output, COMMENTS)
    (storage.directory / "videos.json").write_text(
        '[{"video_id": "video", "title": "Котики", "published_at": "2026-11-10T00:00:00Z"}]'
    )
    prepared = process_source(open_comment_source(storage.report_path))
    analyze_sentiment(prepared.files["report"], analyzer=NeutralSentimentAnalyzer())
    return storage


def test_runs_require_login(tmp_path):
    client = TestClient(make_app(tmp_path))

    assert client.get("/api/runs").status_code == 401


def test_empty_output_dir(client):
    assert client.get("/api/runs").json() == {"runs": [], "issues": []}


def test_list_runs_with_summary_and_issues(client, run, output):
    (output / "20260101T000000000000Z_000000000000").mkdir()
    (output / "not-a-run").mkdir()

    body = client.get("/api/runs").json()

    assert [item["run_id"] for item in body["runs"]] == [run.report.run_id]
    summary = body["runs"][0]
    assert summary["status"] == "completed"
    assert summary["expired"] is False
    assert summary["review_due_at"]
    assert body["issues"] == [
        {
            "run_id": "20260101T000000000000Z_000000000000",
            "message": "Нет обычного файла report.json",
        }
    ]


def test_run_detail_includes_videos_and_derived_reports(client, run):
    body = client.get(f"/api/runs/{run.report.run_id}").json()

    assert body["summary"]["run_id"] == run.report.run_id
    assert body["report"]["run_id"] == run.report.run_id
    assert body["videos"][0]["title"] == "Котики"
    [prep] = body["preprocessing"]
    assert prep["current"] is True
    assert prep["output_records"] == 3
    [analysis] = prep["analyses"]
    assert analysis["model_id"] == "none"
    assert analysis["label_counts"]["ru"] == {"neutral": 3}


def test_outdated_preprocessing_is_marked(client, run):
    old = run.directory / "preprocessing" / "prep_old" / "preprocessing_report.json"
    old.parent.mkdir()
    old.write_text('{"schema_version": 1}')

    body = client.get(f"/api/runs/{run.report.run_id}").json()

    assert body["preprocessing"][-1] == {
        "processing_id": "prep_old",
        "current": False,
        "status": None,
        "started_at": None,
        "output_records": None,
        "sentiment_included": None,
        "language_counts": None,
        "analyses": [],
    }


def test_comments_are_paged_and_filtered(client, run):
    url = f"/api/runs/{run.report.run_id}/comments"

    first = client.get(url, params={"limit": 2}).json()
    second = client.get(url, params={"limit": 2, "offset": 2}).json()
    search = client.get(url, params={"search": "КОТИК"}).json()
    replies = client.get(url, params={"replies": True}).json()
    other = client.get(url, params={"video_id": "other"}).json()

    assert first["total"] == 3
    assert [item["comment_id"] for item in first["comments"]] == ["c1", "c2"]
    assert [item["comment_id"] for item in second["comments"]] == ["c3"]
    assert [item["comment_id"] for item in search["comments"]] == ["c1", "c2"]
    assert [item["comment_id"] for item in replies["comments"]] == ["c2"]
    assert other["total"] == 0


@pytest.mark.parametrize("params", [{"limit": 0}, {"limit": 201}, {"offset": -1}])
def test_invalid_paging(client, run, params):
    response = client.get(f"/api/runs/{run.report.run_id}/comments", params=params)

    assert response.status_code == 422


@pytest.mark.parametrize(
    "run_id", ["..", "..%2F..%2Fetc", "20261111T000000000000Z_000000000000", "x"]
)
def test_unknown_or_unsafe_run_ids(client, run, run_id):
    assert client.get(f"/api/runs/{run_id}").status_code == 404
    assert client.get(f"/api/runs/{run_id}/comments").status_code == 404


def test_symlinked_run_is_not_served(client, run, output, tmp_path):
    link = output / "20261111T000000000000Z_aaaaaaaaaaaa"
    link.symlink_to(run.directory)

    assert client.get(f"/api/runs/{link.name}").status_code == 404


def test_broken_report_is_reported(client, run):
    run.report_path.write_text("{}")

    response = client.get(f"/api/runs/{run.report.run_id}")

    assert response.status_code == 500
    assert response.json()["detail"] == "Некорректный отчёт запуска"


def test_expired_run_is_flagged(client, run):
    report = run.report.model_copy(
        update={
            "retention": run.report.retention.model_copy(
                update={
                    "review_due_at": run.report.started_at - timedelta(days=1),
                    "data_refreshed_at": run.report.started_at - timedelta(days=31),
                }
            )
        }
    )
    run.report_path.write_text(report.model_dump_json())

    assert client.get("/api/runs").json()["runs"][0]["expired"] is True
