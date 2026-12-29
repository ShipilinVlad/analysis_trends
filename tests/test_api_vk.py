import json
from threading import Event

import pytest
from fastapi.testclient import TestClient
from test_api_settings import PASSWORD, make_app

from comment_sources.vk_client import VkCommentsClient
from youtube_analytics.api.jobs import JobStatus
from youtube_analytics.settings import EnvironmentSettings

POST = {"owner_id": -123, "post_id": 456}
START = "/api/jobs/collect/vk"
COMMENTS = "/api/vk/posts/-123/456/comments"


@pytest.fixture
def vk_app(tmp_path, monkeypatch):
    monkeypatch.setattr("youtube_analytics.api.users.SCRYPT_N", 2**10)
    monkeypatch.setattr(
        EnvironmentSettings, "model_config", {"env_file": None, "extra": "ignore"}
    )
    monkeypatch.delenv("VK_ACCESS_TOKEN", raising=False)
    monkeypatch.delenv("COMMENTS_POSTGRES_DSN", raising=False)
    return make_app(tmp_path)


@pytest.fixture
def client(vk_app):
    client = TestClient(vk_app)
    assert (
        client.post(
            "/api/auth/login", json={"username": "anna", "password": PASSWORD}
        ).status_code
        == 200
    )
    return client


@pytest.fixture
def vk_transport(monkeypatch, postgres_dsn):
    monkeypatch.setenv("VK_ACCESS_TOKEN", "fixture-vk-secret")
    monkeypatch.setenv("COMMENTS_POSTGRES_DSN", postgres_dsn)

    def install(*, shifted=False, started=None, release=None):
        calls = []

        def fake_fetch(_client, owner_id, post_id, offset, count):
            assert (owner_id, post_id) == (-123, 456)
            assert 0 < count <= 100
            calls.append(offset)
            if started is not None:
                started.set()
                assert release.wait(5)
            comment_ids = (1, 2) if offset == 0 else (2, 3)
            return json.dumps(
                {
                    "response": {
                        "count": 4 if shifted and offset else 3,
                        "items": [
                            {
                                "id": comment_id,
                                "date": comment_id,
                                "text": f"VK {comment_id}",
                            }
                            for comment_id in comment_ids
                        ],
                    }
                }
            ).encode()

        monkeypatch.setattr(VkCommentsClient, "_fetch_body", fake_fetch)
        return calls

    return install


def _start(client):
    response = client.post(START, json=POST)
    assert response.status_code == 202, response.text
    return response.json()["job_id"]


def test_vk_jobs_and_results_require_login(vk_app):
    client = TestClient(vk_app)
    assert client.post(START, json=POST).status_code == 401
    assert client.get(COMMENTS).status_code == 401


def test_vk_start_validates_target_and_configuration(client):
    assert client.post(START, json=POST).status_code == 409
    assert client.get(COMMENTS).status_code == 409
    assert client.post(START, json={**POST, "owner_id": 0}).status_code == 422
    assert client.post(START, json={**POST, "post_id": "456"}).status_code == 422
    assert client.get("/api/vk/posts/0/456/comments").status_code == 422


def test_vk_api_start_checks_database_as_application_user(
    vk_app, tmp_path, monkeypatch, postgres_dsn
):
    from psycopg.conninfo import make_conninfo

    from comment_sources.errors import StorageError

    monkeypatch.setenv("COMMENTS_POSTGRES_DSN", postgres_dsn)
    assert TestClient(make_app(tmp_path)).get("/api/health").status_code == 200

    wrong_dsn = make_conninfo(postgres_dsn, password="not-the-database-password")
    monkeypatch.setenv("COMMENTS_POSTGRES_DSN", wrong_dsn)
    with pytest.raises(StorageError, match="Хранилище VK недоступно"):
        make_app(tmp_path)


def test_vk_job_persists_pages_and_retry_updates_counts(client, vk_app, vk_transport):
    calls = vk_transport()
    first = vk_app.state.jobs.wait(_start(client), timeout=10)
    assert first.status == JobStatus.COMPLETED, first.error
    assert first.result == {**POST, "stop_reason": "exhausted", "requests": 2}
    assert first.progress["saved_comments"] == 3

    second = vk_app.state.jobs.wait(_start(client), timeout=10)
    assert second.status == JobStatus.COMPLETED, second.error
    assert second.progress == {
        "pages_processed": 2,
        "received_items": 3,
        "saved_comments": 0,
        "duplicate_ids": 3,
    }
    assert calls == [0, 1, 0, 1]

    page = client.get(COMMENTS, params={"limit": 2}).json()
    assert [row["text"] for row in page["comments"]] == ["VK 1", "VK 2"]
    assert page["next_offset"] == 2
    assert (
        client.get(COMMENTS, params={"offset": 2}).json()["comments"][0]["text"]
        == "VK 3"
    )
    assert client.get(COMMENTS.replace("456", "457")).json() == {
        "comments": [],
        "next_offset": None,
    }


def test_vk_job_reports_page_shift_and_keeps_committed_page(
    client, vk_app, vk_transport
):
    assert vk_transport(shifted=True) == []
    job = vk_app.state.jobs.wait(_start(client), timeout=10)
    assert job.status == JobStatus.FAILED
    assert job.result["stop_reason"] == "error"
    assert job.result["error_reason"] == "vkPageShifted"
    assert job.progress["saved_comments"] == 2
    assert len(client.get(COMMENTS).json()["comments"]) == 2


def test_vk_job_cancels_at_page_boundary(client, vk_app, vk_transport):
    started, release = Event(), Event()
    calls = vk_transport(started=started, release=release)
    job_id = _start(client)
    try:
        assert started.wait(5)
        assert client.post(START, json=POST).status_code == 409
        cancelled = client.post(f"/api/jobs/{job_id}/cancel")
        assert cancelled.json()["cancel_requested"] is True
    finally:
        release.set()

    job = vk_app.state.jobs.wait(job_id, timeout=10)
    assert job.status == JobStatus.CANCELLED
    assert job.result["stop_reason"] == "interrupted"
    assert job.progress["saved_comments"] == 2
    assert calls == [0]
    assert len(client.get(COMMENTS).json()["comments"]) == 2


def test_vk_job_rolls_back_rejected_page(client, vk_app, vk_transport, postgres_dsn):
    import psycopg

    with psycopg.connect(postgres_dsn, connect_timeout=5) as connection:
        connection.execute("ALTER TABLE comment_records ADD CHECK (text <> 'VK 2')")

    calls = vk_transport()
    job = vk_app.state.jobs.wait(_start(client), timeout=10)
    assert job.status == JobStatus.FAILED
    assert job.result["error_reason"] == "storageError"
    assert job.progress["saved_comments"] == 0
    assert calls == [0]
    assert client.get(COMMENTS).json() == {"comments": [], "next_offset": None}
