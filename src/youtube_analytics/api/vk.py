from collections.abc import Callable
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query
from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from comment_sources.collection import collect_comment_pages
from comment_sources.contracts import ItemCounts, SourceRecord, StopReason
from comment_sources.errors import StorageError
from youtube_analytics.api.jobs import JobContext
from youtube_analytics.settings import EnvironmentSettings

router = APIRouter(prefix="/vk", tags=["vk"])


def _nonzero(value: int) -> int:
    if value == 0:
        raise ValueError("ID владельца поста должен быть ненулевым")
    return value


OwnerId = Annotated[int, Field(ge=-(2**63), lt=2**63), AfterValidator(_nonzero)]
PostId = Annotated[int, Field(gt=0, lt=2**63)]


class VkPostRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    owner_id: OwnerId
    post_id: PostId


class VkStoredPage(BaseModel):
    comments: tuple[SourceRecord, ...]
    next_offset: int | None


def _db_dsn(settings: EnvironmentSettings) -> str:
    configured = settings.comments_postgres_dsn
    dsn = configured.get_secret_value() if configured else ""
    if not dsn.strip():
        raise HTTPException(
            status_code=409, detail="На сервере не задан COMMENTS_POSTGRES_DSN"
        )
    return dsn


def check_vk_storage() -> None:
    configured = EnvironmentSettings().comments_postgres_dsn
    if configured is None:
        return

    from comment_sources.postgres_storage import check_comment_db

    check_comment_db(configured.get_secret_value())


def vk_collection_work(payload: VkPostRequest) -> Callable[[JobContext], None]:
    settings = EnvironmentSettings()
    dsn = _db_dsn(settings)
    token = settings.vk_access_token
    if token is None or not token.get_secret_value().strip():
        raise HTTPException(
            status_code=409, detail="На сервере не задан VK_ACCESS_TOKEN"
        )

    from comment_sources.postgres_storage import save_comment_page
    from comment_sources.vk_client import VkCommentsClient
    from comment_sources.vk_page_reader import VkCommentPageReader

    def work(context: JobContext) -> None:
        inserted = database_duplicates = pages = 0
        context.result(owner_id=payload.owner_id, post_id=payload.post_id)

        def save_page(records: tuple[SourceRecord, ...]) -> None:
            nonlocal inserted, database_duplicates
            count = save_comment_page(dsn, "vk", records)
            inserted += count
            database_duplicates += len(records) - count

        def report(counts: ItemCounts) -> None:
            context.report(
                pages_processed=pages,
                received_items=counts.received_items,
                saved_comments=inserted,
                duplicate_ids=counts.duplicate_ids + database_duplicates,
            )

        def on_progress(counts: ItemCounts) -> None:
            nonlocal pages
            pages += 1
            report(counts)

        reader = VkCommentPageReader(
            VkCommentsClient(token.get_secret_value()),
            owner_id=payload.owner_id,
            post_id=payload.post_id,
        )
        try:
            report(ItemCounts())
            scan = collect_comment_pages(reader, save_page, on_progress=on_progress)
        except KeyboardInterrupt:
            context.result(stop_reason=StopReason.INTERRUPTED)
            raise
        except StorageError:
            context.result(stop_reason=StopReason.ERROR, error_reason="storageError")
            raise

        context.result(stop_reason=scan.stop_reason, requests=scan.requests)
        if scan.error is not None:
            context.result(
                error_reason=scan.error.reason, provider_code=scan.error.code
            )
            raise scan.error

    return work


@router.get("/posts/{owner_id}/{post_id}/comments")
def read_vk_comments(
    owner_id: OwnerId,
    post_id: PostId,
    offset: Annotated[int, Query(ge=0, lt=2**63)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> VkStoredPage:
    dsn = _db_dsn(EnvironmentSettings())

    from comment_sources.postgres_storage import read_comment_page

    comments = read_comment_page(
        dsn, "vk", f"vk_{owner_id}_{post_id}", offset=offset, limit=limit + 1
    )
    return VkStoredPage(
        comments=comments[:limit],
        next_offset=offset + limit if len(comments) > limit else None,
    )
