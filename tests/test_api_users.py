import json
import stat

import pytest

from youtube_analytics.api import users as users_module
from youtube_analytics.api.accounts import main
from youtube_analytics.api.users import (
    UsersError,
    UserStore,
    hash_password,
    verify_password,
)

PASSWORD = "correct horse battery"


@pytest.fixture(autouse=True)
def fast_hash(monkeypatch):
    monkeypatch.setattr(users_module, "SCRYPT_N", 2**10)


@pytest.fixture
def store(tmp_path):
    return UserStore(tmp_path / "runtime" / "users.json")


def test_password_hash_round_trip():
    hashed = hash_password(PASSWORD)

    assert hashed.startswith("scrypt$1024$8$1$")
    assert PASSWORD not in hashed
    assert verify_password(PASSWORD, hashed)
    assert not verify_password(PASSWORD + "!", hashed)
    assert hash_password(PASSWORD) != hashed
    assert not verify_password(PASSWORD, "broken")


def test_add_authenticate_and_file_permissions(store):
    account = store.add("  Ivan.Petrov ", PASSWORD)

    assert account.username == "ivan.petrov"
    assert store.authenticate("IVAN.PETROV", PASSWORD) == account
    assert store.authenticate("ivan.petrov", "wrong password") is None
    assert store.authenticate("nobody", PASSWORD) is None
    content = store.path.read_text()
    assert PASSWORD not in content
    assert json.loads(content)["users"][0]["username"] == "ivan.petrov"
    assert stat.S_IMODE(store.path.stat().st_mode) == 0o600


def test_password_change_and_removal(store):
    store.add("anna", PASSWORD)
    old = store.get("anna").password_hash

    store.set_password("anna", "another long password")

    assert store.get("anna").password_hash != old
    assert store.authenticate("anna", PASSWORD) is None
    assert store.authenticate("anna", "another long password") is not None
    store.remove("anna")
    assert store.list() == []


@pytest.mark.parametrize(
    ("username", "password", "message"),
    [
        ("ab", PASSWORD, "3-32"),
        ("иван", PASSWORD, "латиница"),
        ("ivan petrov", PASSWORD, "латиница"),
        ("ivan", "short", "не короче"),
        ("ivan", " padded password ", "пробелом"),
    ],
)
def test_invalid_accounts_are_rejected(store, username, password, message):
    with pytest.raises(UsersError, match=message):
        store.add(username, password)
    assert not store.path.exists()


def test_duplicates_and_missing_users(store):
    store.add("anna", PASSWORD)

    with pytest.raises(UsersError, match="уже есть"):
        store.add("ANNA", PASSWORD)
    with pytest.raises(UsersError, match="нет"):
        store.remove("boris")
    with pytest.raises(UsersError, match="нет"):
        store.set_password("boris", PASSWORD)


def test_broken_file_is_reported(store):
    store.path.parent.mkdir(parents=True)
    store.path.write_text("{}")
    assert store.list() == []
    store.path.write_text('{"users": [{"username": "x"}]}')

    with pytest.raises(UsersError, match="Некорректный"):
        store.list()


def test_accounts_command(store, capsys):
    passwords = iter([PASSWORD, PASSWORD, PASSWORD, "different password"])

    def read(prompt):
        return next(passwords)

    file = ["--file", str(store.path)]
    assert main([*file, "list"], read_password=read) == 0
    assert main([*file, "add", "anna"], read_password=read) == 0
    assert main([*file, "passwd", "anna"], read_password=read) == 1
    assert main([*file, "list"], read_password=read) == 0
    assert main([*file, "remove", "anna"], read_password=read) == 0
    assert main([*file, "remove", "anna"], read_password=read) == 1

    captured = capsys.readouterr()
    assert "Пользователей нет" in captured.out
    assert "Пользователь anna добавлен." in captured.out
    assert "Пароли не совпадают" in captured.err
    assert "anna  создан" in captured.out
    assert "Пользователь anna удалён." in captured.out
    assert "Пользователя anna нет" in captured.err
