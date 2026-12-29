import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

IMPORT_GUARD = """
from importlib.abc import MetaPathFinder

class BlockProvider(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if any(fullname == name or fullname.startswith(name + '.') for name in blocked):
            raise AssertionError(f'Forbidden provider import: {fullname}')

sys.meta_path.insert(0, BlockProvider())
"""

VK_PROBE = """
from unittest.mock import patch

from comment_sources.collection import collect_comment_pages
from comment_sources.contracts import PageReadError
from comment_sources.vk_client import VkCommentsClient
from comment_sources.vk_page_reader import VkCommentPageReader

with patch('comment_sources.vk_client.HTTPSConnection') as connect:
    response = connect.return_value.getresponse.return_value.__enter__.return_value
    response.status = 200
    response.read.side_effect = (
        b'{"response": {"count": 2, "items": [{"id": 7, "date": 0, "text": "VK"}]}}',
        b'{"response": {"count": 2, "items": [{"id": 7, "date": 0, "text": "VK"}, {"id": 8, "date": 1, "text": "VK"}]}}',
        b'{"error": {"error_code": 5}}',
    )
    reader = VkCommentPageReader(
        VkCommentsClient('test-token'), owner_id=-123, post_id=456, page_size=1,
    )
    saved = []
    result = collect_comment_pages(reader, saved.extend)
    assert [record.record_id for record in saved] == ['vk_-123_456_7', 'vk_-123_456_8']
    assert result.item_counts.saved_comments == result.requests == 2
    try:
        reader.fetch_page(None)
    except PageReadError as error:
        assert error.code == 5
    else:
        raise AssertionError('Expected VK API error')
"""

YOUTUBE_PROBE = """
import runpy

runpy.run_module('youtube_analytics', run_name='__main__')
"""


@pytest.mark.parametrize(
    ("blocked", "probe"),
    [
        (("youtube_analytics",), VK_PROBE),
        (
            (
                "comment_sources.vk_comments",
                "comment_sources.vk_client",
                "comment_sources.vk_page_reader",
                "comment_sources.postgres_storage",
                "psycopg",
            ),
            YOUTUBE_PROBE,
        ),
    ],
    ids=["vk-without-youtube", "youtube-without-vk"],
)
def test_provider_boundary(
    blocked: tuple[str, ...], probe: str, tmp_path: Path
) -> None:
    script = f"import sys\nsys.path[:0] = {sys.path!r}\nblocked = {blocked!r}\n"
    result = subprocess.run(
        [sys.executable, "-IB", "-c", script + IMPORT_GUARD + probe],
        cwd=tmp_path,
        input="exit\n",
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_build_declares_both_runtime_packages() -> None:
    project = Path(__file__).resolve().parents[1]
    with (project / "pyproject.toml").open("rb") as config:
        backend = tomllib.load(config)["tool"]["uv"]["build-backend"]

    assert {"youtube_analytics", "comment_sources"} <= set(backend["module-name"])
