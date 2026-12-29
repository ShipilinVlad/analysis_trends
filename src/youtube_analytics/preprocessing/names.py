import re
from collections.abc import Iterable, Mapping
from functools import lru_cache
from typing import Literal

import snowballstemmer

PublicNameRule = Literal["list", "titles", "frequent"]
STEMMERS = {"ru": "russian", "en": "english", "de": "german"}
_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")


@lru_cache(maxsize=8)
def _stemmer(language: str | None):
    name = STEMMERS.get(language or "")
    return None if name is None else snowballstemmer.stemmer(name)


def name_words(text: str, language: str | None) -> tuple[str, ...]:
    stemmer = _stemmer(language)
    words = (word.casefold().replace("ё", "е") for word in _WORD.findall(text))
    if stemmer is None:
        return tuple(words)
    return tuple(stemmer.stemWord(word) for word in words)


def name_key(text: str, language: str | None) -> str:
    return " ".join(name_words(text, language))


class PublicNames:
    def __init__(self, names: Iterable[str]) -> None:
        self._names = tuple(names)
        self._entries: dict[str | None, tuple[frozenset[str], ...]] = {}

    def __bool__(self) -> bool:
        return bool(self._names)

    def _for(self, language: str | None) -> tuple[frozenset[str], ...]:
        if language not in self._entries:
            self._entries[language] = tuple(
                frozenset(words)
                for name in self._names
                if (words := name_words(name, language))
            )
        return self._entries[language]

    def contains(self, key: str, language: str | None) -> bool:
        words = set(key.split())
        return bool(words) and any(words <= entry for entry in self._for(language))


class TitleWords:
    def __init__(self, titles: Iterable[str]) -> None:
        self._titles = tuple(titles)
        self._words: dict[str | None, frozenset[str]] = {}

    def __bool__(self) -> bool:
        return bool(self._titles)

    def contains(self, key: str, language: str | None) -> bool:
        if language not in self._words:
            self._words[language] = frozenset(
                word for title in self._titles for word in name_words(title, language)
            )
        words = key.split()
        return bool(words) and all(word in self._words[language] for word in words)


class PublicNameRules:
    def __init__(
        self,
        listed: PublicNames,
        titles: TitleWords | None = None,
        frequent: Mapping[str, frozenset[str]] | None = None,
    ) -> None:
        self.listed = listed
        self.titles = titles
        self.frequent = frequent or {}

    def __bool__(self) -> bool:
        return bool(self.listed or self.titles or self.frequent)

    def rule(self, key: str, language: str | None) -> PublicNameRule | None:
        if self.listed and self.listed.contains(key, language):
            return "list"
        if self.titles and self.titles.contains(key, language):
            return "titles"
        if key and key in self.frequent.get(language or "", frozenset()):
            return "frequent"
        return None
