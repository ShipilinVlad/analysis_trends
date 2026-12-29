"""Совместимые импорты общего обхода страниц комментариев."""

from comment_sources.collection import CommentScanResult, collect_comment_pages
from comment_sources.contracts import (
    CommentPage,
    CommentPageReader,
    ItemCounts,
    PageComment,
    PageReadError,
    StopReason,
)
from comment_sources.errors import ApiError, StorageError

__all__ = [
    "ApiError",
    "CommentPage",
    "CommentPageReader",
    "CommentScanResult",
    "ItemCounts",
    "PageComment",
    "PageReadError",
    "StopReason",
    "StorageError",
    "collect_comment_pages",
]
