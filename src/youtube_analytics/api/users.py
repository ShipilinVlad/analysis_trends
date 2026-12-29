import base64
import hashlib
import hmac
import os
import re
import secrets
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from youtube_analytics.errors import ParserError
from youtube_analytics.models import UtcDatetime
from youtube_analytics.settings import PROJECT_ROOT

USERS_PATH = PROJECT_ROOT / "runtime" / "users.json"
USERNAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_.-]{2,31}$")
MINIMUM_PASSWORD_LENGTH = 10
SCRYPT_N = 2**15
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_MEMORY = 64 * 1024 * 1024


class UsersError(ParserError):
    pass


class UserAccount(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    username: str = Field(pattern=USERNAME_PATTERN.pattern)
    password_hash: str = Field(
        pattern=r"^scrypt\$\d+\$\d+\$\d+\$[A-Za-z0-9_-]+\$[A-Za-z0-9_-]+$"
    )
    created_at: UtcDatetime


class UsersFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = Field(default=1, ge=1, le=1, strict=True)
    users: list[UserAccount] = Field(default_factory=list)


def _encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def _decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def _scrypt(password: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    return hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=n,
        r=r,
        p=p,
        maxmem=SCRYPT_MEMORY,
        dklen=32,
    )


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = _scrypt(password, salt, SCRYPT_N, SCRYPT_R, SCRYPT_P)
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${_encode(salt)}${_encode(digest)}"


def verify_password(password: str, password_hash: str) -> bool:
    try:
        _, n, r, p, salt, digest = password_hash.split("$")
        expected = _decode(digest)
        actual = _scrypt(password, _decode(salt), int(n), int(r), int(p))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(actual, expected)


DUMMY_HASH = hash_password(secrets.token_urlsafe(16))


def normalize_username(value: str) -> str:
    username = value.strip().casefold()
    if not USERNAME_PATTERN.fullmatch(username):
        raise UsersError(
            "Имя пользователя: 3-32 символа, латиница, цифры, точка, дефис, подчёркивание"
        )
    return username


def check_password(password: str) -> None:
    if len(password) < MINIMUM_PASSWORD_LENGTH:
        raise UsersError(
            f"Пароль должен быть не короче {MINIMUM_PASSWORD_LENGTH} символов"
        )
    if password != password.strip():
        raise UsersError("Пароль не должен начинаться или заканчиваться пробелом")


class UserStore:
    def __init__(self, path: Path = USERS_PATH) -> None:
        self.path = path

    def _read(self) -> UsersFile:
        try:
            content = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return UsersFile()
        except (OSError, UnicodeError):
            raise UsersError(f"Не удалось прочитать {self.path}") from None
        try:
            data = UsersFile.model_validate_json(content)
        except ValidationError:
            raise UsersError(f"Некорректный файл пользователей: {self.path}") from None
        names = [user.username for user in data.users]
        if len(names) != len(set(names)):
            raise UsersError(f"Повтор пользователя в {self.path}")
        return data

    def _write(self, data: UsersFile) -> None:
        temporary = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.path.parent,
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                delete=False,
            ) as file:
                temporary = Path(file.name)
                os.chmod(temporary, 0o600)
                file.write(data.model_dump_json(indent=2) + "\n")
                file.flush()
                os.fsync(file.fileno())
            temporary.replace(self.path)
        except OSError:
            raise UsersError(f"Не удалось сохранить {self.path}") from None
        finally:
            if temporary is not None:
                with suppress(OSError):
                    temporary.unlink(missing_ok=True)

    def list(self) -> list[UserAccount]:
        return sorted(self._read().users, key=lambda user: user.username)

    def get(self, username: str) -> UserAccount | None:
        key = username.strip().casefold()
        return next((user for user in self._read().users if user.username == key), None)

    def add(self, username: str, password: str) -> UserAccount:
        username = normalize_username(username)
        check_password(password)
        data = self._read()
        if any(user.username == username for user in data.users):
            raise UsersError(f"Пользователь {username} уже есть")
        account = UserAccount(
            username=username,
            password_hash=hash_password(password),
            created_at=datetime.now(UTC),
        )
        data.users.append(account)
        self._write(data)
        return account

    def set_password(self, username: str, password: str) -> UserAccount:
        username = normalize_username(username)
        check_password(password)
        data = self._read()
        for index, user in enumerate(data.users):
            if user.username == username:
                account = user.model_copy(
                    update={"password_hash": hash_password(password)}
                )
                data.users[index] = account
                self._write(data)
                return account
        raise UsersError(f"Пользователя {username} нет")

    def remove(self, username: str) -> None:
        username = normalize_username(username)
        data = self._read()
        remaining = [user for user in data.users if user.username != username]
        if len(remaining) == len(data.users):
            raise UsersError(f"Пользователя {username} нет")
        data.users = remaining
        self._write(data)

    def authenticate(self, username: str, password: str) -> UserAccount | None:
        account = self.get(username)
        if account is None:
            verify_password(password, DUMMY_HASH)
            return None
        return account if verify_password(password, account.password_hash) else None
