from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import SecretStr

from youtube_analytics import cli
from youtube_analytics.errors import (
    AccessError,
    QuotaExceededError,
    VideoUnavailableError,
)
from youtube_analytics.models import (
    CollectionSettings,
    CommentRecord,
    CommentThread,
    Page,
    RunReport,
    RunStatus,
    VideoRecord,
)
from youtube_analytics.settings import save_settings


@pytest.fixture
def settings_path(tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    save_settings(
        CollectionSettings(output_dir=tmp_path / "output", max_videos_per_language=1),
        path,
    )
    monkeypatch.setattr(
        cli,
        "EnvironmentSettings",
        lambda: SimpleNamespace(
            youtube_api_key=SecretStr("secret-test-key"), in_docker=False
        ),
    )
    return path


def commands(monkeypatch, values):
    values = iter(values)

    def read(prompt):
        value = next(values)
        if isinstance(value, BaseException):
            raise value
        return value

    monkeypatch.setattr("builtins.input", read)


class Client:
    def __init__(self):
        self.queries = []
        self.parents_calls = 0
        self.replies_calls = 0
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True

    def search_videos(self, query, settings, page_token=None):
        self.queries.append(query)
        return Page(
            items=(
                VideoRecord(
                    video_id="shared",
                    title="Видео",
                    published_at=datetime(2026, 11, 11, tzinfo=UTC),
                ),
            )
        )

    def fetch_comment_threads(self, video_id, page_token=None):
        self.parents_calls += 1
        timestamp = datetime(2026, 11, 11, tzinfo=UTC)
        return Page(
            items=(
                CommentThread(
                    comment=CommentRecord(
                        comment_id="parent",
                        video_id=video_id,
                        text="",
                        published_at=timestamp,
                        updated_at=timestamp,
                        collected_at=timestamp,
                    ),
                    total_reply_count=1,
                ),
            )
        )

    def fetch_replies(self, video_id, parent_id, page_token=None):
        self.replies_calls += 1
        timestamp = datetime(2026, 11, 11, tzinfo=UTC)
        return Page(
            items=(
                CommentRecord(
                    comment_id="reply",
                    video_id=video_id,
                    parent_id=parent_id,
                    text="Ответ",
                    published_at=timestamp,
                    updated_at=timestamp,
                    collected_at=timestamp,
                ),
            )
        )


def test_collect_runs_shared_collection_and_returns_to_prompt(
    settings_path, monkeypatch, capsys
):
    client = Client()
    constructor = Mock(return_value=client)
    monkeypatch.setattr(cli, "YouTubeClient", constructor)
    commands(
        monkeypatch,
        [
            "collect",
            "",
            "  русский запрос | текст  ",
            " ",
            "english query",
            "",
            "help",
            "exit",
        ],
    )

    cli.run_console(settings_path)

    output = capsys.readouterr().out
    assert "Поисковый запрос не должен быть пустым" in output
    assert "Сбор завершён." in output
    assert "Родителей: 1, ответов: 1" in output
    assert "help - показать справку" in output
    assert "report:" in output and "comments_journal:" in output
    assert "secret-test-key" not in output
    constructor.assert_called_once()
    assert [(query.language_hint, query.text) for query in client.queries] == [
        ("ru", "русский запрос | текст"),
        ("en", "english query"),
    ]
    assert client.parents_calls == client.replies_calls == 1
    assert client.closed
    report_path = next((settings_path.parent / "output").glob("*/report.json"))
    report = RunReport.model_validate_json(report_path.read_text())
    assert report.status == RunStatus.COMPLETED
    assert report.queries == tuple(client.queries)
    assert all(result.shortfall == 0 for result in report.search_results)


def test_invalid_unicode_input_is_rejected_and_requested_again(
    settings_path, monkeypatch, capsys
):
    client = Client()
    monkeypatch.setattr(cli, "YouTubeClient", Mock(return_value=client))
    commands(
        monkeypatch,
        [
            "collect",
            "запрос \udcd0\udcb0",
            "русский запрос",
            "english query",
            "",
            "help",
            "exit",
        ],
    )

    cli.run_console(settings_path)

    output = capsys.readouterr().out
    assert "Ввод содержит некорректные символы. Повторите ввод." in output
    assert "Сбор завершён." in output
    assert [query.text for query in client.queries] == [
        "русский запрос",
        "english query",
    ]


@pytest.mark.parametrize("values", [["BACK"], ["русский запрос", "back"]])
def test_back_cancels_before_client_creation(
    settings_path, monkeypatch, capsys, values
):
    constructor = Mock()
    monkeypatch.setattr(cli, "YouTubeClient", constructor)
    commands(monkeypatch, ["collect", *values, "help", "exit"])
    cli.run_console(settings_path)
    constructor.assert_not_called()
    assert not (settings_path.parent / "output").exists()
    output = capsys.readouterr().out
    assert "Сбор отменён." in output
    assert "help - показать справку" in output


@pytest.mark.parametrize("key", [None, SecretStr("   ")])
def test_missing_key_keeps_settings_and_help_available(
    settings_path, monkeypatch, capsys, key
):
    monkeypatch.setattr(
        cli,
        "EnvironmentSettings",
        lambda: SimpleNamespace(youtube_api_key=key, in_docker=False),
    )
    constructor = Mock()
    monkeypatch.setattr(cli, "YouTubeClient", constructor)
    commands(monkeypatch, ["collect", "settings", "back", "help", "exit"])
    cli.run_console(settings_path)
    constructor.assert_not_called()
    output = capsys.readouterr().out
    assert "Не задан YOUTUBE_API_KEY" in output
    assert "Максимум видео на язык" in output
    assert "help - показать справку" in output


@pytest.mark.parametrize(
    "mode,values",
    [
        ("collect", ["тест", "test", ""]),
        ("collect-video", ["e_fYtlqpqjs"]),
        ("collect-videos", ["e_fYtlqpqjs", ""]),
    ],
)
def test_csv_collection_exports_selected_format(
    settings_path, monkeypatch, capsys, mode, values
):
    save_settings(
        CollectionSettings(
            output_dir=settings_path.parent / "output",
            export_format="csv",
            max_videos_per_language=1,
        ),
        settings_path,
    )
    constructor = Mock(return_value=Client())
    monkeypatch.setattr(cli, "YouTubeClient", constructor)
    commands(monkeypatch, [mode, *values, "help", "exit"])
    cli.run_console(settings_path)
    constructor.assert_called_once()
    output = capsys.readouterr().out
    assert "Сбор завершён." in output
    assert "comments.csv" in output
    assert "help - показать справку" in output
    report_path = next((settings_path.parent / "output").glob("*/report.json"))
    report = RunReport.model_validate_json(report_path.read_text())
    assert report.settings.export_format == "csv"
    assert report.files["comments"].suffix == ".csv"
    assert report.files["comments"].exists()


def test_corrupt_settings_are_not_replaced_by_collect(
    settings_path, monkeypatch, capsys
):
    settings_path.write_text("{invalid")
    constructor = Mock()
    monkeypatch.setattr(cli, "YouTubeClient", constructor)
    commands(monkeypatch, ["collect", "help", "exit"])
    cli.run_console(settings_path)
    constructor.assert_not_called()
    assert settings_path.read_text() == "{invalid"
    assert "Некорректный файл настроек" in capsys.readouterr().out


def test_keyboard_interrupt_during_input_returns_to_prompt(
    settings_path, monkeypatch, capsys
):
    constructor = Mock()
    monkeypatch.setattr(cli, "YouTubeClient", constructor)
    commands(
        monkeypatch, ["collect", "русский запрос", KeyboardInterrupt(), "help", "exit"]
    )
    cli.run_console(settings_path)
    constructor.assert_not_called()
    output = capsys.readouterr().out
    assert "Сбор отменён." in output
    assert "help - показать справку" in output


def test_client_setup_error_returns_to_prompt(settings_path, monkeypatch, capsys):
    monkeypatch.setattr(
        cli, "YouTubeClient", Mock(side_effect=AccessError("Проверьте API-ключ"))
    )
    commands(monkeypatch, ["collect", "тест", "test", "", "help", "exit"])
    cli.run_console(settings_path)
    output = capsys.readouterr().out
    assert "Проверьте API-ключ" in output
    assert "help - показать справку" in output
    assert "secret-test-key" not in output


@pytest.mark.parametrize("export_format", ["json", "csv"])
def test_keyboard_interrupt_during_collection_shows_saved_report(
    settings_path, monkeypatch, capsys, export_format
):
    save_settings(
        CollectionSettings(
            output_dir=settings_path.parent / "output", export_format=export_format
        ),
        settings_path,
    )
    client = Client()
    client.fetch_comment_threads = Mock(side_effect=KeyboardInterrupt())
    monkeypatch.setattr(cli, "YouTubeClient", Mock(return_value=client))
    commands(monkeypatch, ["collect", "тест", "test", "", "help", "exit"])
    cli.run_console(settings_path)
    output = capsys.readouterr().out
    assert "Сбор прерван." in output
    assert "report:" in output
    assert "help - показать справку" in output
    assert client.closed
    report_path = next((settings_path.parent / "output").glob("*/report.json"))
    assert (
        RunReport.model_validate_json(report_path.read_text()).status
        == RunStatus.INTERRUPTED
    )
    report = RunReport.model_validate_json(report_path.read_text())
    assert report.files["comments"].suffix == f".{export_format}"
    assert report.files["comments"].exists()


def test_quota_summary_shows_shortfall_and_reason(settings_path, monkeypatch, capsys):
    client = Client()
    client.search_videos = Mock(
        side_effect=QuotaExceededError("Квота исчерпана", reason="quotaExceeded")
    )
    monkeypatch.setattr(cli, "YouTubeClient", Mock(return_value=client))
    commands(monkeypatch, ["collect", "тест", "test", "", "help", "exit"])
    cli.run_console(settings_path)
    output = capsys.readouterr().out
    assert "Сбор завершился с ошибкой." in output
    assert "Недобор: 1." in output
    assert "Причина остановки: quota_exceeded" in output
    assert "Ошибка search: quotaExceeded" in output
    assert "secret-test-key" not in output
    assert client.closed


def test_collect_reloads_settings_changed_in_console(
    settings_path, monkeypatch, capsys
):
    client = Client()
    monkeypatch.setattr(cli, "YouTubeClient", Mock(return_value=client))
    commands(
        monkeypatch,
        ["settings", "2", "2", "back", "collect", "тест", "test", "", "exit"],
    )
    cli.run_console(settings_path)
    assert "Недобор: 1." in capsys.readouterr().out
    report_path = next((settings_path.parent / "output").glob("*/report.json"))
    report = RunReport.model_validate_json(report_path.read_text())
    assert report.settings.max_videos_per_language == 2
    assert all(result.target == 2 for result in report.search_results)


@pytest.mark.parametrize(
    "value", ["e_fYtlqpqjs", "https://www.youtube.com/watch?v=e_fYtlqpqjs&t=10"]
)
def test_collect_video_skips_search_and_exports_comments(
    settings_path, monkeypatch, capsys, value
):
    client = Client()
    monkeypatch.setattr(cli, "YouTubeClient", Mock(return_value=client))
    commands(monkeypatch, ["collect-video", value, "help", "exit"])
    cli.run_console(settings_path)
    assert not client.queries
    assert client.parents_calls == client.replies_calls == 1
    assert client.closed
    output = capsys.readouterr().out
    assert "Сбор завершён." in output
    assert "Видео e_fYtlqpqjs: exhausted" in output
    assert "help - показать справку" in output
    assert "secret-test-key" not in output
    report_path = next((settings_path.parent / "output").glob("*/report.json"))
    report = RunReport.model_validate_json(report_path.read_text())
    assert report.queries == report.search_results == ()
    assert report.counters.requests.search == 0
    assert report.counters.top_level_comments == report.counters.replies == 1
    assert report.files["comments"].exists()


def test_collect_video_invalid_input_can_be_corrected(
    settings_path, monkeypatch, capsys
):
    client = Client()
    constructor = Mock(return_value=client)
    monkeypatch.setattr(cli, "YouTubeClient", constructor)
    commands(
        monkeypatch,
        [
            "collect-video",
            "",
            "https://example.com/watch?v=e_fYtlqpqjs",
            "e_fYtlqpqjs",
            "exit",
        ],
    )
    cli.run_console(settings_path)
    constructor.assert_called_once()
    assert not client.queries
    output = capsys.readouterr().out
    assert output.count("Введите ID видео из 11 символов") == 2
    assert "Сбор завершён." in output


@pytest.mark.parametrize(
    "values", [["back"], ["invalid", "BACK"], [KeyboardInterrupt()]]
)
def test_collect_video_cancels_before_client_creation(
    settings_path, monkeypatch, capsys, values
):
    constructor = Mock()
    monkeypatch.setattr(cli, "YouTubeClient", constructor)
    commands(monkeypatch, ["collect-video", *values, "help", "exit"])
    cli.run_console(settings_path)
    constructor.assert_not_called()
    assert not (settings_path.parent / "output").exists()
    output = capsys.readouterr().out
    assert "Сбор отменён." in output
    assert "help - показать справку" in output


def test_collect_video_reports_disabled_comments_without_replacement(
    settings_path, monkeypatch, capsys
):
    client = Client()
    client.fetch_comment_threads = Mock(
        side_effect=VideoUnavailableError(
            "Комментарии отключены", reason="commentsDisabled"
        )
    )
    monkeypatch.setattr(cli, "YouTubeClient", Mock(return_value=client))
    commands(monkeypatch, ["collect-video", "e_fYtlqpqjs", "help", "exit"])
    cli.run_console(settings_path)
    client.fetch_comment_threads.assert_called_once_with("e_fYtlqpqjs", None)
    assert not client.queries
    output = capsys.readouterr().out
    assert "Видео e_fYtlqpqjs: disabled" in output
    assert "Ошибка top_level_comments: commentsDisabled" in output
    assert "help - показать справку" in output


def test_collect_video_uses_comment_limits_and_period(
    settings_path, monkeypatch, capsys
):
    save_settings(
        CollectionSettings(
            output_dir=settings_path.parent / "output",
            include_replies=False,
            max_videos_per_language=50,
            max_top_level_comments_per_video=1,
            comment_published_from=datetime(2027, 1, 1, tzinfo=UTC),
        ),
        settings_path,
    )
    client = Client()
    monkeypatch.setattr(cli, "YouTubeClient", Mock(return_value=client))
    commands(monkeypatch, ["collect-video", "e_fYtlqpqjs", "exit"])
    cli.run_console(settings_path)
    assert not client.queries
    assert client.parents_calls == 1
    assert client.replies_calls == 0
    report_path = next((settings_path.parent / "output").glob("*/report.json"))
    report = RunReport.model_validate_json(report_path.read_text())
    assert report.counters.top_level_comments == 0
    assert report.counters.item_counts.excluded_by_period == 1
    assert report.settings.max_top_level_comments_per_video == 1
    assert "Недобор" not in capsys.readouterr().out


class GroupClient(Client):
    def __init__(self):
        super().__init__()
        self.visited = []

    def fetch_comment_threads(self, video_id, page_token=None):
        self.visited.append(video_id)
        page = super().fetch_comment_threads(video_id, page_token)
        thread = page.items[0]
        record = thread.comment.model_copy(update={"comment_id": f"parent-{video_id}"})
        return page.model_copy(
            update={"items": (thread.model_copy(update={"comment": record}),)}
        )

    def fetch_replies(self, video_id, parent_id, page_token=None):
        page = super().fetch_replies(video_id, parent_id, page_token)
        return page.model_copy(
            update={
                "items": (
                    page.items[0].model_copy(
                        update={"comment_id": f"reply-{video_id}"}
                    ),
                )
            }
        )


def test_collect_videos_validates_whole_input_before_client_and_uses_one_run(
    settings_path, monkeypatch, capsys
):
    client = GroupClient()
    constructor = Mock(return_value=client)
    monkeypatch.setattr(cli, "YouTubeClient", constructor)
    values = iter(
        [
            "collect-videos",
            "AbC_12-xyZ9",
            "Z0123456789 invalid",
            "https://youtu.be/e_fYtlqpqjs AbC_12-xyZ9",
            "",
            "help",
            "exit",
        ]
    )

    def read(prompt):
        if prompt == "Видео: ":
            constructor.assert_not_called()
        return next(values)

    monkeypatch.setattr("builtins.input", read)
    cli.run_console(settings_path)
    constructor.assert_called_once()
    assert client.visited == ["AbC_12-xyZ9", "e_fYtlqpqjs"]
    assert not client.queries
    assert client.closed
    output = capsys.readouterr().out
    assert "Строка не добавлена" in output
    assert "Уникальных видео: 2" in output
    assert "Родителей: 2, ответов: 2" in output
    assert "help - показать справку" in output
    assert "secret-test-key" not in output
    paths = list((settings_path.parent / "output").glob("*/report.json"))
    assert len(paths) == 1
    report = RunReport.model_validate_json(paths[0].read_text())
    assert report.status == RunStatus.COMPLETED
    assert report.requested_video_ids == ("AbC_12-xyZ9", "e_fYtlqpqjs")
    assert report.counters.requests.search == 0
    assert report.counters.videos_processed == 2
    assert report.settings.max_videos_per_language == 1


@pytest.mark.parametrize(
    "values",
    [
        ["back"],
        ["e_fYtlqpqjs", "back"],
        ["invalid", "back"],
        ["", "back"],
        ["e_fYtlqpqjs", KeyboardInterrupt()],
    ],
)
def test_collect_videos_cancel_discards_entire_list(
    settings_path, monkeypatch, capsys, values
):
    constructor = Mock()
    monkeypatch.setattr(cli, "YouTubeClient", constructor)
    commands(monkeypatch, ["collect-videos", *values, "help", "exit"])
    cli.run_console(settings_path)
    constructor.assert_not_called()
    assert not (settings_path.parent / "output").exists()
    output = capsys.readouterr().out
    assert "Сбор отменён." in output
    assert "help - показать справку" in output


def test_collect_videos_quota_shows_unprocessed_video(
    settings_path, monkeypatch, capsys
):
    client = GroupClient()
    client.fetch_replies = Mock(
        side_effect=QuotaExceededError("quota", reason="quotaExceeded")
    )
    monkeypatch.setattr(cli, "YouTubeClient", Mock(return_value=client))
    commands(
        monkeypatch, ["collect-videos", "e_fYtlqpqjs AbC_12-xyZ9", "", "help", "exit"]
    )
    cli.run_console(settings_path)
    assert client.visited == ["e_fYtlqpqjs"]
    output = capsys.readouterr().out
    assert "Сбор завершён частично" in output
    assert "Видео AbC_12-xyZ9: quota_exceeded" in output
    assert "Ошибка replies: quotaExceeded" in output
    assert "help - показать справку" in output


def test_optional_german_query_is_collected_as_third_language(
    settings_path, monkeypatch, capsys
):
    client = Client()
    monkeypatch.setattr(cli, "YouTubeClient", Mock(return_value=client))
    commands(
        monkeypatch,
        ["collect", "русский запрос", "english query", "deutsche Suche", "exit"],
    )

    cli.run_console(settings_path)

    output = capsys.readouterr().out
    assert "Сбор завершён." in output
    assert [
        (query.query_id, query.language_hint, query.text) for query in client.queries
    ] == [
        ("ru", "ru", "русский запрос"),
        ("en", "en", "english query"),
        ("de", "de", "deutsche Suche"),
    ]
    report_path = next((settings_path.parent / "output").glob("*/report.json"))
    report = RunReport.model_validate_json(report_path.read_text())
    assert [result.query_id for result in report.search_results] == ["ru", "en", "de"]
