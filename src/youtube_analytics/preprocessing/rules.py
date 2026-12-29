import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from itertools import groupby

from pydantic import BaseModel, ConfigDict, Field

RULES_VERSION = "rules-v1"

_URL = re.compile(r"(?i)(?<!\w)(?:https?://|www\.)[^\s<>\"\u200b\u2060\ufeff]+")
_EMAIL = re.compile(
    r"(?<![\w.+-])[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+"
    r"@[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?)+"
    r"(?![\w-])"
)
_PHONE = re.compile(r"(?<![\w+])\+?[0-9](?:[0-9 ()\-]*[0-9])?(?!\w)")
_MENTION = re.compile(r"(?<![\w@])@[\w][\w.-]*", re.UNICODE)
_HORIZONTAL_SPACE = re.compile(r"[^\S\n]+")


class TextFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    characters: int = Field(ge=0)
    letters: int = Field(ge=0)
    digits: int = Field(ge=0)
    symbols: int = Field(ge=0)
    urls: int = Field(ge=0)
    emails: int = Field(ge=0)
    phone_candidates: int = Field(ge=0)
    mentions: int = Field(ge=0)
    longest_character_run: int = Field(ge=0)
    is_empty: bool
    symbols_only: bool


class RuleResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rules_version: str = RULES_VERSION
    masked_text: str
    features: TextFeatures
    flags: tuple[str, ...]
    excluded_from_text_models: bool
    exclusion_reason: str | None
    privacy_status: str = "rules_only_unverified"


def normalize_text(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError("Текст должен быть строкой")
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    return "\n".join(
        _HORIZONTAL_SPACE.sub(" ", line).strip() for line in text.split("\n")
    ).strip()


def _visible(character: str) -> bool:
    return unicodedata.category(character)[0] in "LNPS"


def _mask(text: str) -> tuple[str, Counter[str]]:
    spans: list[tuple[int, int, str]] = []
    for pattern, kind in (
        (_URL, "URL"),
        (_EMAIL, "EMAIL"),
        (_PHONE, "PHONE"),
        (_MENTION, "MENTION"),
    ):
        for match in pattern.finditer(text):
            start, end = match.span()
            if kind == "URL":
                end = start + len(match.group().rstrip(".,!?;:"))
                while end > start and text[end - 1] == ")":
                    value = text[start:end]
                    if value.count(")") <= value.count("("):
                        break
                    end -= 1
            elif kind == "MENTION":
                end = start + len(match.group().rstrip(".-"))
            elif kind == "PHONE":
                digits = sum(character.isdecimal() for character in match.group())
                if not 10 <= digits <= 15:
                    continue
            if any(
                start < other_end and end > other_start
                for other_start, other_end, _ in spans
            ):
                continue
            spans.append((start, end, kind))
    counts: Counter[str] = Counter()
    parts: list[str] = []
    position = 0
    for start, end, kind in sorted(spans):
        parts.extend((text[position:start], f"[{kind}]"))
        counts[kind] += 1
        position = end
    parts.append(text[position:])
    return "".join(parts), counts


def prepare_text(text: str) -> RuleResult:
    normalized = normalize_text(text)
    masked, counts = _mask(normalized)
    visible = [character for character in normalized if _visible(character)]
    letters = sum(character.isalpha() for character in normalized)
    digits = sum(character.isdecimal() for character in normalized)
    symbols = sum(
        unicodedata.category(character).startswith("S") for character in normalized
    )
    features = TextFeatures(
        characters=len(normalized),
        letters=letters,
        digits=digits,
        symbols=symbols,
        urls=counts["URL"],
        emails=counts["EMAIL"],
        phone_candidates=counts["PHONE"],
        mentions=counts["MENTION"],
        longest_character_run=max(
            (sum(1 for _ in run) for _, run in groupby(normalized)), default=0
        ),
        is_empty=not visible,
        symbols_only=bool(visible)
        and all(
            unicodedata.category(character).startswith("S") for character in visible
        ),
    )
    flags = tuple(
        flag
        for flag, present in (
            ("empty_text", features.is_empty),
            ("symbols_only", features.symbols_only),
            ("has_url", bool(features.urls)),
            ("has_email", bool(features.emails)),
            ("has_phone_candidate", bool(features.phone_candidates)),
            ("has_mention", bool(features.mentions)),
        )
        if present
    )
    return RuleResult(
        masked_text=masked,
        features=features,
        flags=flags,
        excluded_from_text_models=features.is_empty,
        exclusion_reason="empty_text" if features.is_empty else None,
    )


def exact_duplicate_groups(texts: Iterable[str]) -> tuple[str | None, ...]:
    normalized = [normalize_text(text) for text in texts]
    counts = Counter(normalized)
    group_ids: dict[str, str] = {}
    result: list[str | None] = []
    for text in normalized:
        if counts[text] < 2 or not any(_visible(character) for character in text):
            result.append(None)
            continue
        if text not in group_ids:
            group_ids[text] = f"exact-{len(group_ids) + 1:06d}"
        result.append(group_ids[text])
    return tuple(result)
