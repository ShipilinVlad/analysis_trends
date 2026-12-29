import shutil
import stat
import subprocess
from pathlib import PurePosixPath

import pytest

from youtube_analytics import model_transfer
from youtube_analytics.model_transfer import (
    Target,
    TransferError,
    main,
    manifest,
    parse_target,
    select_models,
    transfer,
)

pytestmark = pytest.mark.skipif(
    shutil.which("tar") is None or shutil.which("sha256sum") is None,
    reason="Нужны tar и sha256sum",
)


def model(root, model_type, train_id, content=b"weights"):
    directory = root / "sentiment" / model_type / train_id
    (directory / "nested").mkdir(parents=True)
    (directory / "card.json").write_text("{}")
    (directory / "nested" / "model.safetensors").write_bytes(content)
    return directory


@pytest.fixture
def local(tmp_path):
    root = tmp_path / "local"
    model(root, "xlmr-finetuned", "xlmr_20261201T000000Z_aaaaaaaa", b"old")
    model(root, "xlmr-finetuned", "xlmr_20261202T000000Z_bbbbbbbb", b"new" * 1000)
    model(root, "embeddings-logreg", "logreg_20261202T000000Z_cccccccc")
    return root


@pytest.mark.parametrize(
    ("value", "host", "root"),
    [
        (
            "deploy@1.2.3.4:/srv/youtube_analytics",
            "deploy@1.2.3.4",
            "/srv/youtube_analytics",
        ),
        ("vps:apps/yt", "vps", "apps/yt"),
        ("/tmp/server", None, "/tmp/server"),
        ("./server:copy", None, "./server:copy"),
    ],
)
def test_targets(value, host, root):
    target = parse_target(value)

    assert (target.host, target.root) == (host, PurePosixPath(root))


@pytest.mark.parametrize(
    "value", ["-oProxyCommand=x:/srv", "a b:/srv", "host:", "host:  "]
)
def test_unsafe_targets_are_rejected(value):
    with pytest.raises(TransferError):
        parse_target(value)


def test_ssh_command_quotes_remote_script():
    target = parse_target("deploy@vps:/srv/my app")

    command = target.command("test -d '/srv/my app'")

    assert command[:4] == ["ssh", "-o", "BatchMode=yes", "deploy@vps"]
    assert command[4] == "sh -c 'test -d '\"'\"'/srv/my app'\"'\"''"


def test_latest_models_are_selected(local):
    selected = select_models(local, ["xlmr-finetuned", "embeddings-logreg"])

    assert [(kind, path.name) for kind, path in selected] == [
        ("xlmr-finetuned", "xlmr_20261202T000000Z_bbbbbbbb"),
        ("embeddings-logreg", "logreg_20261202T000000Z_cccccccc"),
    ]
    assert [
        path.name
        for _, path in select_models(
            local, ["xlmr-finetuned"], "xlmr_20261201T000000Z_aaaaaaaa"
        )
    ] == ["xlmr_20261201T000000Z_aaaaaaaa"]


@pytest.mark.parametrize(
    ("types", "train_id", "message"),
    [
        (["bert"], None, "Неизвестная модель"),
        (["xlmr-finetuned"], "../escape", "Нет обученных"),
        (["xlmr-finetuned"], "missing", "Нет обученных"),
    ],
)
def test_bad_selection(local, types, train_id, message):
    with pytest.raises(TransferError, match=message):
        select_models(local, types, train_id)


def test_manifest_matches_sha256sum(local):
    directory = (
        local / "sentiment" / "xlmr-finetuned" / "xlmr_20261202T000000Z_bbbbbbbb"
    )

    checksums, files, size = manifest(directory)

    assert files == 2
    assert size == 3002
    result = subprocess.run(
        ["sha256sum", "-c", "--quiet", "-"],
        input=checksums.encode(),
        cwd=directory,
        check=False,
    )
    assert result.returncode == 0


def test_transfer_copies_verifies_and_is_idempotent(local, tmp_path):
    server = tmp_path / "server"
    target = Target(host=None, root=PurePosixPath(server))
    directory = (
        local / "sentiment" / "xlmr-finetuned" / "xlmr_20261202T000000Z_bbbbbbbb"
    )
    steps = []

    first = transfer("xlmr-finetuned", directory, target, on_step=steps.append)
    second = transfer("xlmr-finetuned", directory, target)

    copied = server / "models" / "sentiment" / "xlmr-finetuned" / directory.name
    assert first.copied and not second.copied
    assert (copied / "nested" / "model.safetensors").read_bytes() == b"new" * 1000
    assert stat.S_IMODE((copied / "card.json").stat().st_mode) & 0o444 == 0o444
    assert not list(copied.parent.glob(".*"))
    assert steps[0].startswith("Копирую 2 файлов")


def test_changed_model_on_server_is_reported(local, tmp_path):
    server = tmp_path / "server"
    target = Target(host=None, root=PurePosixPath(server))
    directory = (
        local / "sentiment" / "embeddings-logreg" / "logreg_20261202T000000Z_cccccccc"
    )
    transfer("embeddings-logreg", directory, target)
    (
        server
        / "models"
        / "sentiment"
        / "embeddings-logreg"
        / directory.name
        / "card.json"
    ).write_text("changed")

    with pytest.raises(TransferError, match="отличаются"):
        transfer("embeddings-logreg", directory, target)


def test_corrupted_copy_never_becomes_visible(local, tmp_path, monkeypatch):
    server = tmp_path / "server"
    target = Target(host=None, root=PurePosixPath(server))
    directory = (
        local / "sentiment" / "embeddings-logreg" / "logreg_20261202T000000Z_cccccccc"
    )
    original = model_transfer.manifest

    def corrupted(path):
        checksums, files, size = original(path)
        return checksums.replace(checksums[:8], "00000000", 1), files, size

    monkeypatch.setattr(model_transfer, "manifest", corrupted)

    with pytest.raises(TransferError, match="не совпали"):
        transfer("embeddings-logreg", directory, target)
    assert list((server / "models" / "sentiment" / "embeddings-logreg").iterdir()) == []


def test_command_line(local, tmp_path, capsys):
    server = tmp_path / "server"

    code = main([str(server), "--models-dir", str(local)])
    again = main(
        [str(server), "--models-dir", str(local), "--model", "embeddings-logreg"]
    )
    missing = main([str(server), "--models-dir", str(tmp_path / "none")])

    output = capsys.readouterr()
    assert (code, again, missing) == (0, 0, 1)
    assert "xlmr-finetuned/xlmr_20261202T000000Z_bbbbbbbb ->" in output.out
    assert output.out.count("скопирована и проверена") == 2
    assert "уже была, совпадает" in output.out
    assert "Нет обученных моделей" in output.err
