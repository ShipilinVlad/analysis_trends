from re import fullmatch
from urllib.parse import parse_qs, urlsplit

from youtube_analytics.errors import InvalidRequestError

YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"}
SHORT_HOSTS = {"youtu.be", "www.youtu.be"}


def parse_video_id(value: str) -> str:
    value = value.strip()
    if fullmatch(r"[A-Za-z0-9_-]{11}", value):
        return value
    message = "Введите ID видео из 11 символов или ссылку на видео YouTube"
    if not value or any(
        character.isspace() or ord(character) < 32 or ord(character) == 127
        for character in value
    ):
        raise InvalidRequestError(message)
    try:
        parsed = urlsplit(value if "://" in value else f"https://{value}")
        if parsed.scheme not in ("http", "https"):
            raise ValueError
        host = parsed.netloc.casefold()
        path = parsed.path.rstrip("/")
        if host in SHORT_HOSTS:
            parts = path.split("/")
            video_id = parts[1] if len(parts) == 2 else ""
        elif host in YOUTUBE_HOSTS:
            if path == "/watch":
                values = parse_qs(parsed.query, keep_blank_values=True).get("v", [])
                video_id = values[0] if len(values) == 1 else ""
            else:
                parts = path.split("/")
                video_id = (
                    parts[2]
                    if len(parts) == 3 and parts[1] in ("shorts", "embed", "live")
                    else ""
                )
        else:
            raise ValueError
        if not fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
            raise ValueError
    except ValueError:
        raise InvalidRequestError(message) from None
    return video_id


def parse_video_ids(value: str) -> tuple[str, ...]:
    parts = value.split()
    if not parts:
        raise InvalidRequestError("Список видео не должен быть пустым")
    video_ids = []
    for index, part in enumerate(parts, start=1):
        try:
            video_ids.append(parse_video_id(part))
        except InvalidRequestError:
            raise InvalidRequestError(
                f"Некорректное видео в позиции {index}. Введите ссылки или ID через пробел."
            ) from None
    return tuple(dict.fromkeys(video_ids))
