from comment_sources.errors import ApiError, ParserError, StorageError

__all__ = [
    "AccessError",
    "ApiError",
    "CommentUnavailableError",
    "InvalidRequestError",
    "ParserError",
    "QuotaExceededError",
    "SettingsError",
    "StorageError",
    "TemporaryApiError",
    "VideoUnavailableError",
]


class SettingsError(ParserError):
    pass


class AccessError(ApiError):
    pass


class QuotaExceededError(ApiError):
    pass


class VideoUnavailableError(ApiError):
    pass


class CommentUnavailableError(ApiError):
    pass


class TemporaryApiError(ApiError):
    pass


class InvalidRequestError(ApiError):
    pass
