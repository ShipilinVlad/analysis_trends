import argparse
import hashlib
import re
import shlex
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from youtube_analytics.analysis.finetune import latest_finetuned
from youtube_analytics.analysis.transformers_sentiment import models_dir
from youtube_analytics.analysis.vector_sentiment import latest_model
from youtube_analytics.errors import ParserError

MODEL_TYPES = ("xlmr-finetuned", "embeddings-logreg")
LATEST: dict[str, Callable[[Path], Path | None]] = {
    "xlmr-finetuned": latest_finetuned,
    "embeddings-logreg": latest_model,
}
HOST_PATTERN = re.compile(r"^[A-Za-z0-9_.@-]+$")
CHUNK = 1024 * 1024


class TransferError(ParserError):
    pass


@dataclass(frozen=True)
class Target:
    host: str | None
    root: PurePosixPath

    def models_path(self, model_type: str) -> PurePosixPath:
        return self.root / "models" / "sentiment" / model_type

    def command(self, script: str) -> list[str]:
        if self.host is None:
            return ["sh", "-c", script]
        return ["ssh", "-o", "BatchMode=yes", self.host, f"sh -c {shlex.quote(script)}"]

    def describe(self) -> str:
        return str(self.root) if self.host is None else f"{self.host}:{self.root}"


@dataclass(frozen=True)
class TransferResult:
    model_type: str
    train_id: str
    files: int
    size: int
    copied: bool


def parse_target(value: str) -> Target:
    host, separator, path = value.partition(":")
    if not separator or "/" in host:
        host, path = "", value
    if host and (host.startswith("-") or not HOST_PATTERN.fullmatch(host)):
        raise TransferError("Сервер указывается так: user@host:/путь/к/проекту")
    if not path.strip():
        raise TransferError("Нужен путь к папке проекта на сервере")
    return Target(host=host or None, root=PurePosixPath(path.strip()))


def select_models(
    root: Path, model_types: Sequence[str], train_id: str | None = None
) -> list[tuple[str, Path]]:
    selected: list[tuple[str, Path]] = []
    for model_type in model_types:
        if model_type not in MODEL_TYPES:
            raise TransferError(
                f"Неизвестная модель {model_type}. Переносятся: {', '.join(MODEL_TYPES)}"
            )
        directory = root / "sentiment" / model_type
        if train_id is not None:
            candidate = directory / train_id
            if (
                train_id.startswith(".")
                or "/" in train_id
                or not (candidate / "card.json").is_file()
            ):
                continue
            selected.append((model_type, candidate))
            continue
        latest = LATEST[model_type](directory)
        if latest is not None:
            selected.append((model_type, latest))
    if not selected:
        wanted = train_id or ", ".join(model_types)
        raise TransferError(f"Нет обученных моделей для переноса: {wanted}")
    return selected


def manifest(directory: Path) -> tuple[str, int, int]:
    lines: list[str] = []
    size = 0
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise TransferError(f"В папке модели есть ссылка: {path.name}")
        if not path.is_file():
            continue
        digest = hashlib.sha256()
        with path.open("rb") as file:
            while chunk := file.read(CHUNK):
                digest.update(chunk)
        size += path.stat().st_size
        lines.append(
            f"{digest.hexdigest()}  ./{path.relative_to(directory).as_posix()}"
        )
    if not lines:
        raise TransferError(f"Папка модели пуста: {directory.name}")
    return "\n".join(lines) + "\n", len(lines), size


def _run(target: Target, script: str, stdin: bytes | None = None) -> bool:
    completed = subprocess.run(
        target.command(script), input=stdin, capture_output=True, check=False
    )
    return completed.returncode == 0


def _stream(directory: Path, target: Target, script: str) -> bool:
    with subprocess.Popen(
        ["tar", "-cf", "-", "-C", str(directory), "."], stdout=subprocess.PIPE
    ) as source:
        receiver = subprocess.run(
            target.command(script),
            stdin=source.stdout,
            capture_output=True,
            check=False,
        )
        if source.stdout is not None:
            source.stdout.close()
        source.wait()
    return source.returncode == 0 and receiver.returncode == 0


def transfer(
    model_type: str,
    directory: Path,
    target: Target,
    *,
    on_step: Callable[[str], None] | None = None,
) -> TransferResult:
    notify = on_step or (lambda message: None)
    checksums, files, size = manifest(directory)
    parent = target.models_path(model_type)
    final = parent / directory.name
    partial = parent / f".{directory.name}.partial"
    check = f"cd {shlex.quote(str(final))} && sha256sum -c --quiet -"
    if _run(target, f"test -d {shlex.quote(str(final))}"):
        notify("Модель уже на сервере, сверяю контрольные суммы.")
        if not _run(target, check, checksums.encode()):
            raise TransferError(
                f"На сервере уже есть {directory.name}, но файлы отличаются. Удалите её на сервере и повторите"
            )
        return TransferResult(model_type, directory.name, files, size, copied=False)
    quoted = shlex.quote(str(partial))
    notify(f"Копирую {files} файлов, {size / 1024 / 1024:.1f} МБ.")
    if not _stream(
        directory,
        target,
        f"rm -rf {quoted} && mkdir -p {quoted} && tar -xf - -C {quoted}",
    ):
        _run(target, f"rm -rf {quoted}")
        raise TransferError(
            "Не удалось скопировать модель. Проверьте доступ по SSH и место на диске"
        )
    notify("Сверяю контрольные суммы на сервере.")
    if not _run(target, f"cd {quoted} && sha256sum -c --quiet -", checksums.encode()):
        _run(target, f"rm -rf {quoted}")
        raise TransferError(
            "Контрольные суммы не совпали, копия удалена. Повторите перенос"
        )
    if not _run(
        target,
        f"chmod -R a+rX {quoted} && mv {quoted} {shlex.quote(str(final))}",
    ):
        _run(target, f"rm -rf {quoted}")
        raise TransferError("Не удалось переименовать папку модели на сервере")
    return TransferResult(model_type, directory.name, files, size, copied=True)


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m youtube_analytics.model_transfer",
        description="Перенос обученных моделей тональности на сервер по SSH со сверкой SHA-256",
    )
    parser.add_argument("target", help="user@host:/путь/к/проекту на сервере")
    parser.add_argument(
        "--model",
        action="append",
        choices=MODEL_TYPES,
        help="какую модель переносить, можно повторить; по умолчанию обе",
    )
    parser.add_argument(
        "--id", dest="train_id", help="конкретная модель вместо последней"
    )
    parser.add_argument("--models-dir", type=Path, default=None)
    options = parser.parse_args(arguments)
    try:
        target = parse_target(options.target)
        selected = select_models(
            options.models_dir or models_dir(),
            options.model or list(MODEL_TYPES),
            options.train_id,
        )
        for model_type, directory in selected:
            print(f"{model_type}/{directory.name} -> {target.describe()}")
            result = transfer(
                model_type,
                directory,
                target,
                on_step=lambda message: print(f"  {message}"),
            )
            state = (
                "скопирована и проверена" if result.copied else "уже была, совпадает"
            )
            print(f"  Готово: {state}.")
    except TransferError as error:
        print(error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(
            "Перенос прерван. Недокопированная папка на сервере игнорируется.",
            file=sys.stderr,
        )
        return 1
    print("Сервер возьмёт новую модель при следующем анализе.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
