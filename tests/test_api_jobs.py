import threading
from contextlib import nullcontext
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from test_api_settings import PASSWORD, make_app

from youtube_analytics.analysis import NeutralSentimentAnalyzer
from youtube_analytics.api import users as users_module
from youtube_analytics.api.jobs import JobManager, JobStatus
from youtube_analytics.errors import ParserError
from youtube_analytics.models import (
    CollectionSettings,
    CommentRecord,
    CommentThread,
    Page,
    VideoRecord,
)
from youtube_analytics.preprocessing import PreprocessingReport

TIMESTAMP = datetime(2026, 11, 11, tzinfo=UTC)
VIDEO = "e_fYtlqpqjs"
OTHER = "AbC_12-xyZ9"


def thread(video_id, number):
    return CommentThread(
        comment=CommentRecord(
            comment_id=f"{video_id}-{number}",
            video_id=video_id,
            text=f"Отличное видео про котиков номер {number}, спасибо",
            published_at=TIMESTAMP,
            updated_at=TIMESTAMP,
            collected_at=TIMESTAMP,
        )
    )


class FakeYouTube:
    def __init__(self, release=None):
        self.release = release
        self.fetch_started = threading.Event()
        self.keys = []

    def search_videos(self, query, settings, page_token=None):
        video_id = VIDEO if query.query_id == "ru" else OTHER
        return Page(
            items=(
                VideoRecord(
                    video_id=video_id, title=query.text, published_at=TIMESTAMP
                ),
            )
        )

    def fetch_comment_threads(self, video_id, page_token=None):
        if self.release is not None:
            self.fetch_started.set()
            assert self.release.wait(5)
        return Page(items=(thread(video_id, 1), thread(video_id, 2)))

    def fetch_replies(self, video_id, parent_id, page_token=None):
        return Page()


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
def output(tmp_path):
    return tmp_path / "exports"


def build(tmp_path, output, youtube, public_names=()):
    settings = tmp_path / "runtime" / "settings.json"
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text(
        CollectionSettings(
            output_dir=output,
            include_replies=False,
            max_videos_per_language=1,
            public_names=public_names,
        ).model_dump_json()
    )
    app = make_app(tmp_path, settings)

    def factory(key):
        youtube.keys.append(key.get_secret_value())
        return nullcontext(youtube)

    app.state.youtube_client_factory = factory
    app.state.created_analyzers = []

    def analyzer(name):
        app.state.created_analyzers.append(name)
        return NeutralSentimentAnalyzer()

    app.state.analyzer_factory = analyzer
    client = TestClient(app)
    client.post("/api/auth/login", json={"username": "anna", "password": PASSWORD})
    return app, client


def finish(app, job):
    return app.state.jobs.wait(job["job_id"], timeout=30)


def test_jobs_require_login(tmp_path):
    client = TestClient(make_app(tmp_path))

    assert client.get("/api/jobs").status_code == 401
    assert client.post("/api/jobs/collect", json={}).status_code == 401


def test_search_collection_with_preprocessing(tmp_path, output):
    youtube = FakeYouTube()
    app, client = build(tmp_path, output, youtube)

    response = client.post(
        "/api/jobs/collect", json={"mode": "search", "ru": "котики", "en": "cats"}
    )

    assert response.status_code == 202
    job = response.json()
    assert job["status"] == "running"
    assert job["requested_by"] == "anna"
    assert job["description"] == "Сбор по запросам: котики, cats"
    done = finish(app, job)
    assert done.status == JobStatus.COMPLETED, done.error
    assert youtube.keys == ["test-key"]
    assert done.result["run_status"] == "completed"
    assert done.result["output_records"] == 4
    assert done.progress["top_level_comments"] == 4
    assert done.progress["records"] == done.progress["total"]
    run = client.get(f"/api/runs/{done.result['run_id']}").json()
    assert run["preprocessing"][0]["processing_id"] == done.result["processing_id"]
    assert client.get(f"/api/jobs/{job['job_id']}").json()["status"] == "completed"
    assert [item["job_id"] for item in client.get("/api/jobs").json()] == [
        job["job_id"]
    ]


def test_single_and_group_video_collection_without_preprocessing(tmp_path, output):
    app, client = build(tmp_path, output, FakeYouTube())

    single = client.post(
        "/api/jobs/collect",
        json={
            "mode": "videos",
            "videos": f"https://youtu.be/{VIDEO}",
            "preprocess": False,
        },
    ).json()
    single = finish(app, single)
    group = client.post(
        "/api/jobs/collect",
        json={"mode": "videos", "videos": f"{VIDEO} {OTHER} {VIDEO}"},
    ).json()
    assert group["description"] == "Сбор по видео: 2"
    group = finish(app, group)

    assert single.status == group.status == JobStatus.COMPLETED
    assert "processing_id" not in single.result
    assert group.progress["videos_processed"] == 2
    assert group.result["output_records"] == 4


@pytest.mark.parametrize(
    ("payload", "status"),
    [
        ({"mode": "search", "ru": "котики"}, 422),
        ({"mode": "search", "ru": "a", "en": "b", "videos": VIDEO}, 422),
        ({"mode": "videos"}, 422),
        ({"mode": "videos", "videos": "not a video"}, 422),
        ({"mode": "videos", "videos": " ".join(f"{n:011d}" for n in range(51))}, 422),
        ({"mode": "video", "videos": VIDEO}, 422),
    ],
)
def test_invalid_collection_requests(tmp_path, output, payload, status):
    app, client = build(tmp_path, output, FakeYouTube())

    assert client.post("/api/jobs/collect", json=payload).status_code == status
    assert app.state.jobs.list() == []


def test_missing_api_key(tmp_path, output, monkeypatch):
    monkeypatch.delenv("YOUTUBE_API_KEY")
    _, client = build(tmp_path, output, FakeYouTube())

    response = client.post(
        "/api/jobs/collect", json={"mode": "search", "ru": "a", "en": "b"}
    )

    assert response.status_code == 409
    assert "YOUTUBE_API_KEY" in response.json()["detail"]


def test_one_job_at_a_time_and_cancel_keeps_saved_data(tmp_path, output):
    release = threading.Event()
    youtube = FakeYouTube(release)
    app, client = build(tmp_path, output, youtube)

    job = client.post(
        "/api/jobs/collect", json={"mode": "videos", "videos": f"{VIDEO} {OTHER}"}
    ).json()
    try:
        assert youtube.fetch_started.wait(5)
        second = client.post(
            "/api/jobs/collect", json={"mode": "videos", "videos": VIDEO}
        )
        cancelled = client.post(f"/api/jobs/{job['job_id']}/cancel").json()
    finally:
        release.set()
    done = finish(app, job)

    assert second.status_code == 409
    assert "Уже выполняется задача" in second.json()["detail"]
    assert cancelled["cancel_requested"] is True
    assert done.status == JobStatus.CANCELLED
    assert done.result["run_status"] == "interrupted"
    assert "processing_id" not in done.result
    run_url = f"/api/runs/{done.result['run_id']}"
    run = client.get(run_url).json()
    assert run["summary"]["status"] == "interrupted"
    assert run["summary"]["top_level_comments"] == 2
    comments = client.get(f"{run_url}/comments").json()["comments"]
    assert [comment["comment_id"] for comment in comments] == [
        f"{VIDEO}-1",
        f"{VIDEO}-2",
    ]


def test_preprocess_existing_run(tmp_path, output):
    app, client = build(tmp_path, output, FakeYouTube())
    collected = finish(
        app,
        client.post(
            "/api/jobs/collect",
            json={"mode": "videos", "videos": VIDEO, "preprocess": False},
        ).json(),
    )

    job = client.post(
        "/api/jobs/preprocess", json={"run_id": collected.result["run_id"]}
    ).json()
    done = finish(app, job)

    assert done.status == JobStatus.COMPLETED
    assert done.kind == "preprocess"
    assert done.result["output_records"] == 2
    assert (
        client.post("/api/jobs/preprocess", json={"run_id": "../x"}).status_code == 404
    )


def test_preprocessing_uses_public_names_from_settings(tmp_path, output):
    app, client = build(tmp_path, output, FakeYouTube(), public_names=("Мадара",))
    done = finish(
        app,
        client.post(
            "/api/jobs/collect",
            json={"mode": "videos", "videos": VIDEO, "sentiment": False},
        ).json(),
    )

    report = next(output.glob("*/preprocessing/*/preprocessing_report.json"))
    assert done.status == JobStatus.COMPLETED
    assert PreprocessingReport.model_validate_json(
        report.read_text()
    ).settings.public_names == ("Мадара",)


def test_unknown_job(tmp_path, output):
    _, client = build(tmp_path, output, FakeYouTube())

    assert client.get("/api/jobs/job_missing").status_code == 404
    assert client.post("/api/jobs/job_missing/cancel").status_code == 404


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_manager_records_failures():
    manager = JobManager()

    def broken(context):
        context.report(step=1)
        raise ParserError("Квота исчерпана")

    def crash(context):
        raise RuntimeError("boom")

    first = manager.wait(manager.start("collect", "a", "anna", broken).job_id, 5)
    second = manager.wait(manager.start("collect", "b", "anna", crash).job_id, 5)

    assert (first.status, first.error, first.progress) == (
        JobStatus.FAILED,
        "Квота исчерпана",
        {"step": 1},
    )
    assert second.status == JobStatus.FAILED
    assert "журнале сервера" in second.error
    assert manager.cancel(first.job_id).cancel_requested is False
