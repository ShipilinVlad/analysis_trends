import argparse
import getpass
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from youtube_analytics.api.users import USERS_PATH, UsersError, UserStore


def _ask_password(read: Callable[[str], str]) -> str:
    first = read("Пароль: ")
    second = read("Пароль ещё раз: ")
    if first != second:
        raise UsersError("Пароли не совпадают")
    return first


def main(
    arguments: Sequence[str] | None = None,
    *,
    read_password: Callable[[str], str] = getpass.getpass,
) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m youtube_analytics.api.accounts",
        description="Учётные записи команды для веб-интерфейса",
    )
    parser.add_argument("--file", type=Path, default=USERS_PATH)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="показать пользователей")
    for name, text in (
        ("add", "добавить пользователя"),
        ("passwd", "сменить пароль"),
        ("remove", "удалить пользователя"),
    ):
        commands.add_parser(name, help=text).add_argument("username")
    options = parser.parse_args(arguments)
    store = UserStore(options.file)
    try:
        if options.command == "list":
            users = store.list()
            if not users:
                print("Пользователей нет. Добавьте: add <имя>")
            for user in users:
                print(f"{user.username}  создан {user.created_at:%Y-%m-%d %H:%M} UTC")
        elif options.command == "add":
            account = store.add(options.username, _ask_password(read_password))
            print(f"Пользователь {account.username} добавлен.")
        elif options.command == "passwd":
            account = store.set_password(options.username, _ask_password(read_password))
            print(
                f"Пароль {account.username} изменён. Старые входы этого пользователя больше не действуют."
            )
        else:
            store.remove(options.username)
            print(f"Пользователь {options.username} удалён.")
    except UsersError as error:
        print(error, file=sys.stderr)
        return 1
    except (EOFError, KeyboardInterrupt):
        print("Отменено.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
