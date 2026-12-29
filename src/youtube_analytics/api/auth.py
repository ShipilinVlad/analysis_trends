import base64
import hashlib
import hmac
import os
import secrets
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from youtube_analytics.api.users import UserAccount, UserStore
from youtube_analytics.errors import ParserError
from youtube_analytics.settings import PROJECT_ROOT

COOKIE_NAME = "ya_session"
SESSION_SECONDS = 30 * 24 * 60 * 60
SECRET_PATH = PROJECT_ROOT / "runtime" / "session_secret"
LOGIN_ATTEMPTS = 10
LOGIN_WINDOW_SECONDS = 15 * 60


class SessionSecretError(ParserError):
    pass


def load_secret(path: Path = SECRET_PATH) -> bytes:
    configured = os.environ.get("YOUTUBE_ANALYTICS_SESSION_SECRET")
    if configured:
        if len(configured) < 32:
            raise SessionSecretError(
                "YOUTUBE_ANALYTICS_SESSION_SECRET должен быть не короче 32 символов"
            )
        return configured.encode("utf-8")
    try:
        return bytes.fromhex(path.read_text(encoding="ascii").strip())
    except FileNotFoundError:
        pass
    except (OSError, ValueError):
        raise SessionSecretError(f"Не удалось прочитать {path}") from None
    secret = secrets.token_bytes(32)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="ascii") as file:
            file.write(secret.hex() + "\n")
    except FileExistsError:
        return load_secret(path)
    except OSError:
        raise SessionSecretError(f"Не удалось сохранить {path}") from None
    return secret


def _encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def _decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def _fingerprint(account: UserAccount) -> str:
    return hashlib.sha256(account.password_hash.encode("ascii")).hexdigest()[:16]


@dataclass
class SessionManager:
    secret: bytes
    store: UserStore
    seconds: int = SESSION_SECONDS

    def _sign(self, payload: bytes) -> str:
        return _encode(hmac.new(self.secret, payload, hashlib.sha256).digest())

    def issue(self, account: UserAccount, now: float | None = None) -> str:
        issued = int(time.time() if now is None else now)
        payload = (
            f"{account.username}|{issued}|{issued + self.seconds}|{_fingerprint(account)}"
        ).encode()
        return f"{_encode(payload)}.{self._sign(payload)}"

    def verify(self, token: str, now: float | None = None) -> UserAccount | None:
        try:
            encoded, signature = token.split(".")
            payload = _decode(encoded)
            if not hmac.compare_digest(self._sign(payload), signature):
                return None
            username, _, expires, fingerprint = payload.decode().split("|")
            if int(expires) < (time.time() if now is None else now):
                return None
        except (ValueError, UnicodeError):
            return None
        account = self.store.get(username)
        if account is None or not hmac.compare_digest(
            _fingerprint(account), fingerprint
        ):
            return None
        return account


class LoginLimiter:
    def __init__(
        self, attempts: int = LOGIN_ATTEMPTS, window: float = LOGIN_WINDOW_SECONDS
    ) -> None:
        self.attempts = attempts
        self.window = window
        self.failures: defaultdict[str, deque[float]] = defaultdict(deque)

    def _recent(self, key: str, now: float) -> deque[float]:
        failures = self.failures[key]
        while failures and failures[0] <= now - self.window:
            failures.popleft()
        return failures

    def blocked(self, key: str, now: float | None = None) -> bool:
        return len(self._recent(key, time.time() if now is None else now)) >= (
            self.attempts
        )

    def failed(self, key: str, now: float | None = None) -> None:
        moment = time.time() if now is None else now
        self._recent(key, moment).append(moment)

    def succeeded(self, key: str) -> None:
        self.failures.pop(key, None)


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class CurrentUser(BaseModel):
    username: str


def current_user(request: Request) -> UserAccount:
    token = request.cookies.get(COOKIE_NAME)
    account = None if token is None else request.app.state.sessions.verify(token)
    if account is None:
        raise HTTPException(status_code=401, detail="Нужен вход")
    return account


def same_origin(request: Request) -> None:
    if request.method in ("GET", "HEAD", "OPTIONS"):
        return
    origin = request.headers.get("origin")
    if origin is None:
        return
    host = request.headers.get("x-forwarded-host") or request.headers.get("host")
    if urlsplit(origin).netloc != host:
        raise HTTPException(status_code=403, detail="Запрос с чужого сайта")


router = APIRouter(prefix="/auth", tags=["auth"], dependencies=[Depends(same_origin)])


def _client_key(request: Request) -> str:
    return request.client.host if request.client is not None else "unknown"


@router.post("/login")
def login(payload: LoginRequest, request: Request, response: Response) -> CurrentUser:
    limiter: LoginLimiter = request.app.state.login_limiter
    key = _client_key(request)
    if limiter.blocked(key):
        raise HTTPException(
            status_code=429, detail="Слишком много попыток входа, попробуйте позже"
        )
    account = request.app.state.sessions.store.authenticate(
        payload.username, payload.password
    )
    if account is None:
        limiter.failed(key)
        raise HTTPException(status_code=401, detail="Неверное имя или пароль")
    limiter.succeeded(key)
    response.set_cookie(
        COOKIE_NAME,
        request.app.state.sessions.issue(account),
        max_age=request.app.state.sessions.seconds,
        httponly=True,
        secure=request.app.state.secure_cookies,
        samesite="strict",
        path="/",
    )
    return CurrentUser(username=account.username)


@router.post("/logout", status_code=204)
def logout(request: Request, response: Response) -> None:
    response.delete_cookie(
        COOKIE_NAME,
        httponly=True,
        secure=request.app.state.secure_cookies,
        samesite="strict",
        path="/",
    )


@router.get("/me")
def me(account: Annotated[UserAccount, Depends(current_user)]) -> CurrentUser:
    return CurrentUser(username=account.username)
