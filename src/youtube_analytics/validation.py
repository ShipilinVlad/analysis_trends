from datetime import datetime
from math import isfinite

from pydantic import BaseModel, ValidationError

from youtube_analytics.models import (
    CommentRecord,
    CommentThread,
    InvalidRecord,
    Operation,
    RecordIssue,
)

FIELD_NAMES = {
    "comment_id": "comment_id",
    "video_id": "video_id",
    "parent_id": "parent_id",
    "text": "textDisplay",
    "published_at": "publishedAt",
    "updated_at": "updatedAt",
    "total_reply_count": "totalReplyCount",
}


def _mapping(value: object, field: str, issues: list[RecordIssue]) -> dict:
    if not isinstance(value, dict):
        issues.append(RecordIssue(field=field, code="invalid_structure"))
        return {}
    return value


def _child(parent: dict, key: str, field: str, issues: list[RecordIssue]) -> dict:
    if key not in parent:
        issues.append(RecordIssue(field=field, code="missing"))
        return {}
    return _mapping(parent[key], field, issues)


def parse_comment_thread(
    item: object,
    video_id: str,
    collected_at: datetime,
    item_index: int,
    *,
    secrets: tuple[str, ...] = (),
) -> CommentThread | InvalidRecord:
    issues = []

    item = _mapping(item, "item", issues)
    snippet = _child(item, "snippet", "snippet", issues)
    top_level = _child(snippet, "topLevelComment", "topLevelComment", issues)
    comment = _child(top_level, "snippet", "commentSnippet", issues)
    raw = {}
    for source, source_key, field in (
        (top_level, "id", "comment_id"),
        (snippet, "videoId", "video_id"),
        (comment, "parentId", "parent_id"),
        (comment, "textDisplay", "textDisplay"),
        (comment, "publishedAt", "publishedAt"),
        (comment, "updatedAt", "updatedAt"),
        (snippet, "totalReplyCount", "totalReplyCount"),
    ):
        if source_key in source:
            raw[field] = source[source_key]
    return _validate_record(
        raw, issues, video_id, collected_at, item_index, CommentThread, secrets=secrets
    )


def parse_reply(
    item: object,
    video_id: str,
    parent_id: str,
    collected_at: datetime,
    item_index: int,
    *,
    secrets: tuple[str, ...] = (),
) -> CommentRecord | InvalidRecord:
    issues = []
    item = _mapping(item, "item", issues)
    snippet = _child(item, "snippet", "snippet", issues)
    raw = {}
    if "id" in item:
        raw["comment_id"] = item["id"]
    for source_key, field in (
        ("videoId", "video_id"),
        ("parentId", "parent_id"),
        ("textDisplay", "textDisplay"),
        ("publishedAt", "publishedAt"),
        ("updatedAt", "updatedAt"),
    ):
        if source_key in snippet:
            raw[field] = snippet[source_key]
    return _validate_record(
        raw,
        issues,
        video_id,
        collected_at,
        item_index,
        CommentRecord,
        parent_id=parent_id,
        secrets=secrets,
    )


def _validate_record[T: BaseModel](
    raw: dict,
    issues: list[RecordIssue],
    video_id: str,
    collected_at: datetime,
    item_index: int,
    model: type[T],
    *,
    parent_id: str | None = None,
    secrets: tuple[str, ...] = (),
) -> T | InvalidRecord:

    fields = {}
    for field, value in raw.items():
        if (
            value is None
            or type(value) in (str, int, bool)
            or type(value) is float
            and isfinite(value)
        ):
            fields[field] = value
        else:
            issues.append(RecordIssue(field=field, code="invalid_type"))
    if parent_id is None and "totalReplyCount" not in raw:
        issues.append(RecordIssue(field="totalReplyCount", code="missing"))
    for field in ("publishedAt", "updatedAt"):
        if field in raw and not isinstance(raw[field], str):
            issues.append(RecordIssue(field=field, code="invalid_type"))
    if "video_id" in raw and raw["video_id"] != video_id:
        issues.append(RecordIssue(field="video_id", code="mismatch"))
    if parent_id is None and raw.get("parent_id") is not None:
        issues.append(RecordIssue(field="parent_id", code="invalid_value"))
    if parent_id is not None:
        if "parent_id" not in raw:
            issues.append(RecordIssue(field="parent_id", code="missing"))
        elif raw["parent_id"] != parent_id:
            issues.append(RecordIssue(field="parent_id", code="mismatch"))

    values = {
        target: raw[source]
        for target, source in FIELD_NAMES.items()
        if target != "total_reply_count" and source in raw
    }
    values["collected_at"] = collected_at
    if parent_id is not None and "video_id" not in raw:
        values["video_id"] = video_id
    if model is CommentThread:
        data = {"comment": values}
        if "totalReplyCount" in raw:
            data["total_reply_count"] = raw["totalReplyCount"]
    else:
        data = values
    try:
        record = model.model_validate(data)
    except ValidationError as error:
        for detail in error.errors(
            include_url=False, include_input=False, include_context=False
        ):
            location = detail["loc"]
            field = (
                FIELD_NAMES.get(location[-1], "parent_id") if location else "parent_id"
            )
            kind = detail["type"]
            if kind == "missing":
                code = "missing"
            elif kind.endswith("_type"):
                code = "invalid_type"
            elif field in ("publishedAt", "updatedAt"):
                code = "invalid_datetime"
            else:
                code = "invalid_value"
            issues.append(RecordIssue(field=field, code=code))
    else:
        if not issues:
            return record
    for field, value in tuple(fields.items()):
        if isinstance(value, str) and any(
            secret and secret in value for secret in secrets
        ):
            del fields[field]
            issues.append(RecordIssue(field=field, code="unsafe_value"))
    unique = {(issue.field, issue.code): issue for issue in issues}
    return InvalidRecord(
        operation=Operation.TOP_LEVEL_COMMENTS
        if parent_id is None
        else Operation.REPLIES,
        video_id=video_id,
        parent_id=parent_id,
        collected_at=collected_at,
        item_index=item_index,
        fields=fields,
        issues=tuple(unique.values()),
    )
