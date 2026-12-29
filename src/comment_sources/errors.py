class ParserError(Exception):
    pass


class ApiError(ParserError):
    def __init__(
        self, message: str, *, code: int | None = None, reason: str | None = None
    ) -> None:
        super().__init__(message)
        self.code = code
        self.reason = reason


class StorageError(ParserError):
    pass
