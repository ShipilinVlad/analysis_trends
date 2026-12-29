import json

import pytest
from fastapi.testclient import TestClient

from youtube_analytics.api import create_app
from youtube_analytics.api import users as users_module
from youtube_analytics.api.users import UserStore
from youtube_analytics.models import CollectionSettings

UPDATE = {
    "max_videos_per_language": 5,
    "max_top_level_comments_per_video": None,
    "include_replies": False,
    "max_replies_per_thread": 20,
    "video_order": "date",
    "video_published_from": "2026-01-01T00:00:00+03:00",
    "video_published_to": None,
    "comment_published_from": None,
    "comment_published_to": None,
    "export_format": "csv",
}


@pytest.fixture
def path(tmp_path, monkeypatch):
    monkeypatch.setenv("YOUTUBE_ANALYTICS_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.delenv("YOUTUBE_API_KEY", raising=False)
    monkeypatch.setattr(
        "youtube_analytics.settings.EnvironmentSettings.model_config",
        {"env_file": None, "extra": "ignore", "env_ignore_empty": True},
    )
    return tmp_path / "runtime" / "settings.json"


PASSWORD = "correct horse battery"


def make_app(tmp_path, settings_path=None):
    store = UserStore(tmp_path / "runtime" / "users.json")
    if store.get("anna") is None:
        store.add("anna", PASSWORD)
    return create_app(
        settings_path or tmp_path / "runtime" / "settings.json",
        users_path=store.path,
        secret_path=tmp_path / "runtime" / "session_secret",
        secure_cookies=False,
    )


@pytest.fixture(autouse=True)
def fast_hash(monkeypatch):
    monkeypatch.setattr(users_module, "SCRYPT_N", 2**10)


@pytest.fixture
def client(path, tmp_path):
    client = TestClient(make_app(tmp_path, path))
    response = client.post(
        "/api/auth/login", json={"username": "anna", "password": PASSWORD}
    )
    assert response.status_code == 200
    return client


def test_health(client):
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["version"]


def test_settings_default_without_file(client, path):
    response = client.get("/api/settings")

    body = response.json()
    assert response.status_code == 200
    assert body["settings"]["max_videos_per_language"] == 10
    assert body["api_key_configured"] is False
    assert body["default_sentiment_model"] == "xlmr-twitter"
    assert body["sentiment_models"][:3] == [
        "xlmr-finetuned",
        "embeddings-logreg",
        "xlmr-twitter",
    ]
    assert not path.exists()


def test_api_key_is_reported_but_not_exposed(client, monkeypatch):
    monkeypatch.setenv("YOUTUBE_API_KEY", "secret-key-value")

    response = client.get("/api/settings")

    assert response.json()["api_key_configured"] is True
    assert "secret-key-value" not in response.text


def test_update_saves_settings_and_keeps_output_dir(client, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        CollectionSettings(output_dir="data/custom").model_dump_json(), "utf-8"
    )

    response = client.put("/api/settings", json=UPDATE)

    assert response.status_code == 200
    saved = json.loads(path.read_text())
    assert saved["max_videos_per_language"] == 5
    assert saved["max_top_level_comments_per_video"] is None
    assert saved["video_published_from"] == "2025-12-31T21:00:00Z"
    assert saved["output_dir"] == "data/custom"
    assert response.json()["settings"]["export_format"] == "csv"


@pytest.mark.parametrize(
    "changes",
    [
        {"max_videos_per_language": 0},
        {"video_order": "random"},
        {"output_dir": "/etc"},
        {"video_published_to": "2025-01-01T00:00:00Z"},
        {"video_published_from": "2026-01-01T00:00:00"},
    ],
)
def test_invalid_update_is_rejected(client, path, changes):
    response = client.put("/api/settings", json=UPDATE | changes)

    assert response.status_code == 422
    assert not path.exists()


def test_broken_settings_file_is_reported(client, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{broken")

    response = client.get("/api/settings")

    assert response.status_code == 500
    assert "Некорректный файл настроек" in response.json()["detail"]


def test_docs_are_under_api_prefix(client):
    assert client.get("/api/openapi.json").status_code == 200
    assert client.get("/docs").status_code == 404


def test_public_names_are_saved_separately_and_kept_by_settings_update(client, path):
    response = client.put(
        "/api/settings/public-names", json={"names": [" Наруто ", "Мадара", "наруто"]}
    )

    assert response.status_code == 200
    assert response.json()["settings"]["public_names"] == ["Мадара", "Наруто"]
    client.put("/api/settings", json=UPDATE)
    stored = CollectionSettings.model_validate_json(path.read_text())
    assert stored.public_names == ("Мадара", "Наруто")
    assert stored.max_videos_per_language == 5


@pytest.mark.parametrize(
    "payload",
    [
        {"names": [""]},
        {"names": ["x" * 101]},
        {"names": ["a"] * 1001},
        {"names": "a"},
        {},
    ],
)
def test_bad_public_names_are_rejected(client, path, payload):
    assert client.put("/api/settings/public-names", json=payload).status_code == 422
    assert not path.exists()


def test_frequent_name_thresholds_are_updated_only_when_sent(client, path):
    client.put(
        "/api/settings/public-names",
        json={
            "names": [],
            "frequent_names_min_comments": 5,
            "frequent_names_min_videos": 2,
        },
    )
    response = client.put("/api/settings/public-names", json={"names": ["Наруто"]})

    settings = response.json()["settings"]
    assert settings["frequent_names_min_comments"] == 5
    assert settings["frequent_names_min_videos"] == 2
    bad = client.put(
        "/api/settings/public-names",
        json={"names": [], "frequent_names_min_videos": 0},
    )
    assert bad.status_code == 422
    stored = CollectionSettings.model_validate_json(path.read_text())
    assert stored.frequent_names_min_videos == 2
