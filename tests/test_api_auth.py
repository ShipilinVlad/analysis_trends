import stat

import pytest
from fastapi.testclient import TestClient
from test_api_settings import PASSWORD, make_app

from youtube_analytics.api import users as users_module
from youtube_analytics.api.auth import (
    COOKIE_NAME,
    LoginLimiter,
    SessionManager,
    SessionSecretError,
    load_secret,
)
from youtube_analytics.api.users import UserStore

LOGIN = {"username": "anna", "password": PASSWORD}


@pytest.fixture(autouse=True)
def fast_hash(monkeypatch):
    monkeypatch.setattr(users_module, "SCRYPT_N", 2**10)
    monkeypatch.delenv("YOUTUBE_ANALYTICS_SESSION_SECRET", raising=False)


@pytest.fixture
def client(tmp_path):
    return TestClient(make_app(tmp_path))


def test_everything_except_health_and_login_requires_session(client):
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/settings").status_code == 401
    assert client.put("/api/settings", json={}).status_code == 401
    assert client.get("/api/auth/me").status_code == 401


def test_login_sets_strict_http_only_cookie(client):
    response = client.post("/api/auth/login", json=LOGIN | {"username": " ANNA "})

    assert response.status_code == 200
    assert response.json() == {"username": "anna"}
    cookie = response.headers["set-cookie"]
    assert cookie.startswith(f"{COOKIE_NAME}=")
    assert "HttpOnly" in cookie
    assert "SameSite=strict" in cookie
    assert "Max-Age=2592000" in cookie
    assert client.get("/api/auth/me").json() == {"username": "anna"}
    assert client.get("/api/settings").status_code == 200


def test_secure_flag_can_be_enabled(tmp_path):
    app = make_app(tmp_path)
    app.state.secure_cookies = True

    response = TestClient(app).post("/api/auth/login", json=LOGIN)

    assert "Secure" in response.headers["set-cookie"]


def test_wrong_password_and_unknown_user_look_the_same(client):
    wrong = client.post("/api/auth/login", json=LOGIN | {"password": "wrong password"})
    unknown = client.post("/api/auth/login", json=LOGIN | {"username": "boris"})

    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json()
    assert "set-cookie" not in wrong.headers


def test_logout_clears_cookie(client):
    client.post("/api/auth/login", json=LOGIN)

    response = client.post("/api/auth/logout")

    assert response.status_code == 204
    assert client.get("/api/settings").status_code == 401


def test_too_many_failures_block_login(client):
    for _ in range(10):
        client.post("/api/auth/login", json=LOGIN | {"password": "wrong password"})

    response = client.post("/api/auth/login", json=LOGIN)

    assert response.status_code == 429


def test_limiter_window_and_reset():
    limiter = LoginLimiter(attempts=2, window=60)
    limiter.failed("ip", now=0)
    limiter.failed("ip", now=10)

    assert limiter.blocked("ip", now=30)
    assert not limiter.blocked("ip", now=61)
    limiter.failed("ip", now=62)
    limiter.succeeded("ip")
    assert not limiter.blocked("ip", now=63)


def test_session_is_invalid_after_password_change_removal_or_expiry(tmp_path):
    store = UserStore(tmp_path / "users.json")
    account = store.add("anna", PASSWORD)
    sessions = SessionManager(b"x" * 32, store, seconds=100)
    token = sessions.issue(account, now=1000)

    assert sessions.verify(token, now=1050) == account
    assert sessions.verify(token, now=1101) is None
    store.set_password("anna", "another long password")
    assert sessions.verify(token, now=1050) is None
    token = sessions.issue(store.get("anna"), now=1000)
    store.remove("anna")
    assert sessions.verify(token, now=1050) is None


@pytest.mark.parametrize("token", ["", "abc", "a.b.c", "YWJj.ZGVm"])
def test_garbage_tokens_are_rejected(tmp_path, token):
    sessions = SessionManager(b"x" * 32, UserStore(tmp_path / "users.json"))

    assert sessions.verify(token) is None


def test_forged_signature_is_rejected(tmp_path):
    store = UserStore(tmp_path / "users.json")
    account = store.add("anna", PASSWORD)
    token = SessionManager(b"x" * 32, store).issue(account)

    assert SessionManager(b"y" * 32, store).verify(token) is None


def test_cross_site_changes_are_rejected(client):
    client.post("/api/auth/login", json=LOGIN)

    response = client.put(
        "/api/settings", json={}, headers={"origin": "https://evil.example"}
    )
    login = client.post(
        "/api/auth/login", json=LOGIN, headers={"origin": "https://evil.example"}
    )
    same = client.post(
        "/api/auth/login", json=LOGIN, headers={"origin": "http://testserver"}
    )

    assert response.status_code == login.status_code == 403
    assert same.status_code == 200


def test_secret_is_created_once_with_private_permissions(tmp_path):
    path = tmp_path / "runtime" / "session_secret"

    first = load_secret(path)

    assert len(first) == 32
    assert load_secret(path) == first
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_secret_from_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("YOUTUBE_ANALYTICS_SESSION_SECRET", "s" * 40)
    assert load_secret(tmp_path / "secret") == b"s" * 40
    assert not (tmp_path / "secret").exists()

    monkeypatch.setenv("YOUTUBE_ANALYTICS_SESSION_SECRET", "short")
    with pytest.raises(SessionSecretError, match="32"):
        load_secret(tmp_path / "secret")


@pytest.mark.parametrize(
    ("value", "expected"), [(None, True), ("0", False), ("1", True)]
)
def test_secure_cookies_default_from_environment(monkeypatch, value, expected):
    from youtube_analytics.api.app import _secure_cookies

    if value is None:
        monkeypatch.delenv("YOUTUBE_ANALYTICS_COOKIE_SECURE", raising=False)
    else:
        monkeypatch.setenv("YOUTUBE_ANALYTICS_COOKIE_SECURE", value)

    assert _secure_cookies() is expected
