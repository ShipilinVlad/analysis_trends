import json
from datetime import UTC, datetime
from unittest.mock import MagicMock

import pytest
from pydantic import SecretStr

from youtube_analytics import youtube_client
from youtube_analytics.errors import ApiError, InvalidRequestError, QuotaExceededError
from youtube_analytics.group_runner import run_video_group
from youtube_analytics.models import (
    CollectionSettings,
    CommentRecord,
    CommentThread,
    Page,
    RequestCounts,
    RunStatus,
    VideoRecord,
)
from youtube_analytics.preprocessing import PreprocessingSettings, process_export
from youtube_analytics.runner import run_video_collection
from youtube_analytics.youtube_client import YouTubeClient

TIMESTAMP = datetime(2026, 11, 11, tzinfo=UTC)
VIDEO = "e_fYtlqpqjs"
OTHER = "AbC_12-xyZ9"


@pytest.fixture
def service(monkeypatch):
    monkeypatch.setattr(youtube_client, "sleep", MagicMock())
    resource = MagicMock()
    monkeypatch.setattr(youtube_client, "build", MagicMock(return_value=resource))
    return resource


def item(video_id, title):
    return {
        "id": video_id,
        "snippet": {"title": title, "publishedAt": "2026-11-11T00:00:00Z"},
    }


def test_fetch_videos_parameters_and_counts(service):
    service.videos.return_value.list.return_value.execute.return_value = {
        "items": [item(OTHER, "Второе"), item(VIDEO, "Наруто против Мадары")]
    }

    with YouTubeClient(SecretStr("test-key")) as client:
        videos = client.fetch_videos((VIDEO, OTHER))
        assert client.request_counts == RequestCounts(videos=1)

    assert service.videos.return_value.list.call_args.kwargs == {
        "part": "snippet",
        "id": f"{VIDEO},{OTHER}",
        "maxResults": 50,
        "fields": "items(id,snippet(title,publishedAt))",
    }
    assert [(video.video_id, video.title) for video in videos] == [
        (OTHER, "Второе"),
        (VIDEO, "Наруто против Мадары"),
    ]


@pytest.mark.parametrize("ids", [(), tuple(f"v{number}" for number in range(51))])
def test_fetch_videos_rejects_bad_id_count(service, ids):
    with YouTubeClient(SecretStr("test-key")) as client:
        with pytest.raises(InvalidRequestError):
            client.fetch_videos(ids)
        assert client.request_counts == RequestCounts()


@pytest.mark.parametrize(
    "response",
    [[], {"items": {}}, {"items": [{"id": VIDEO}]}, {"items": [item(VIDEO, 5)]}],
)
def test_fetch_videos_rejects_bad_response(service, response):
    service.videos.return_value.list.return_value.execute.return_value = response

    with (
        YouTubeClient(SecretStr("test-key")) as client,
        pytest.raises(ApiError, match="некорректные данные видео"),
    ):
        client.fetch_videos((VIDEO,))


class FakeYouTube:
    def __init__(self, titles=None, error=None):
        self.titles = titles or {}
        self.error = error
        self.calls = []
        self.request_counts = RequestCounts()

    def _count(self, name):
        self.request_counts = self.request_counts.model_copy(
            update={name: getattr(self.request_counts, name) + 1}
        )

    def fetch_videos(self, video_ids):
        self.calls.append(video_ids)
        self._count("videos")
        if self.error is not None:
            raise self.error
        return tuple(
            VideoRecord(
                video_id=video_id, title=self.titles[video_id], published_at=TIMESTAMP
            )
            for video_id in video_ids
            if video_id in self.titles
        )

    def fetch_comment_threads(self, video_id, page_token=None):
        self._count("top_level_comments")
        return Page(
            items=(
                CommentThread(
                    comment=CommentRecord(
                        comment_id=f"{video_id}-1",
                        video_id=video_id,
                        text="Мадара сильнее всех, это точно",
                        published_at=TIMESTAMP,
                        updated_at=TIMESTAMP,
                        collected_at=TIMESTAMP,
                    )
                ),
            )
        )

    def fetch_replies(self, video_id, parent_id, page_token=None):
        self._count("replies")
        return Page()


def settings(tmp_path):
    return CollectionSettings(output_dir=tmp_path, include_replies=False)


def test_single_video_run_saves_title_and_counts_request(tmp_path):
    client = FakeYouTube({VIDEO: "Мадара &amp; Наруто"})

    report = run_video_collection(client, VIDEO, settings(tmp_path))

    videos = json.loads(report.files["videos"].read_text())
    assert report.status == RunStatus.COMPLETED
    assert [video["title"] for video in videos] == ["Мадара &amp; Наруто"]
    assert report.counters.requests == RequestCounts(videos=1, top_level_comments=1)
    assert "search_hits" not in report.files


def test_group_run_asks_titles_in_chunks_of_50_and_keeps_order(tmp_path, monkeypatch):
    ids = tuple(f"{number:011d}" for number in range(60))
    monkeypatch.setattr(
        "youtube_analytics.group_runner.parse_video_id", lambda value: value
    )
    client = FakeYouTube({video_id: f"Видео {video_id}" for video_id in ids[::-1]})

    report = run_video_group(client, ids, settings(tmp_path))

    assert [len(call) for call in client.calls] == [50, 10]
    videos = json.loads(report.files["videos"].read_text())
    assert [video["video_id"] for video in videos] == list(ids)
    assert report.counters.requests.videos == 2
    assert report.counters.requests.top_level_comments == 60


@pytest.mark.parametrize("error", [QuotaExceededError("квота"), ApiError("сбой")])
def test_title_errors_do_not_break_collection(tmp_path, error):
    client = FakeYouTube(error=error)

    report = run_video_collection(client, VIDEO, settings(tmp_path))

    assert report.status == RunStatus.COMPLETED
    assert "videos" not in report.files
    assert report.counters.top_level_comments == 1
    assert report.counters.requests.videos == 1


def test_interrupt_during_title_request_interrupts_run(tmp_path):
    client = FakeYouTube(error=KeyboardInterrupt())

    report = run_video_collection(client, VIDEO, settings(tmp_path))

    assert report.status == RunStatus.INTERRUPTED
    assert report.counters.top_level_comments == 0


def test_titles_from_video_run_keep_names_in_preprocessing(tmp_path):
    client = FakeYouTube({VIDEO: "Мадара против Хаширамы"})
    report = run_video_collection(client, VIDEO, settings(tmp_path))

    prepared = process_export(
        tmp_path / report.run_id / "report.json",
        settings=PreprocessingSettings(frequent_names_min_comments=0),
    )

    assert prepared.counters.public_name_rules == {"titles": 1}
    assert prepared.counters.mask_counts.get("persons", 0) == 0
