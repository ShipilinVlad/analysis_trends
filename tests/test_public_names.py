from datetime import UTC, datetime

import pytest
from pydantic import ValidationError
from test_source_adapters import MemorySource

from youtube_analytics.models import CollectionSettings
from youtube_analytics.preprocessing import (
    PreparedComment,
    PreprocessingSettings,
    SourceRecord,
    prepare_record,
    process_source,
)
from youtube_analytics.preprocessing.adapters import (
    LanguageGuess,
    LinguisticResult,
    NameSpan,
    create_linguistic_analyzer,
)
from youtube_analytics.preprocessing.names import (
    PublicNameRules,
    PublicNames,
    TitleWords,
    name_key,
)

TIMESTAMP = datetime(2026, 11, 11, tzinfo=UTC)


@pytest.fixture(scope="module")
def analyzer():
    return create_linguistic_analyzer("spacy")


class FixedDetector:
    adapter_id = "fixed"

    def __init__(self, language):
        self.language = language

    def detect(self, text):
        return LanguageGuess(language=self.language, confidence=0.9)


class FakeAnalyzer:
    adapter_id = "fake"

    def __init__(self, result):
        self.result = result

    def analyze(self, text, language):
        return self.result


def record(text, record_id="c"):
    return SourceRecord(
        record_id=record_id,
        group_id="v",
        text=text,
        published_at=TIMESTAMP,
        updated_at=TIMESTAMP,
        collected_at=TIMESTAMP,
    )


def prepare(text, names=(), language="ru", analyzer=None):
    return prepare_record(
        record(text),
        "run",
        PreprocessingSettings(public_names=names),
        detector=FixedDetector(language),
        analyzer=analyzer,
    )


@pytest.mark.parametrize(
    ("forms", "language"),
    [
        (("Мадара", "Мадару", "Мадары", "Мадарой", "МАДАРА"), "ru"),
        (("Гай", "Гая", "Гаю"), "ru"),
        (("Серёга", "Сереге"), "ru"),
        (("Trump", "Trumps"), "en"),
        (("Müller", "Müllers"), "de"),
    ],
)
def test_name_forms_share_one_key(forms, language):
    assert len({name_key(form, language) for form in forms}) == 1


def test_key_without_stemmer_is_casefolded_words():
    assert name_key("  Рок   Ли! ", None) == "рок ли"
    assert name_key("123 !!", "ru") == ""


def test_public_names_match_whole_entry_or_its_part():
    names = PublicNames(["Мадара Учиха", "Lightning McQueen"])

    assert names.contains(name_key("Мадару Учиху", "ru"), "ru")
    assert names.contains(name_key("Мадару", "ru"), "ru")
    assert names.contains(name_key("McQueen", "en"), "en")
    assert not names.contains(name_key("Мадара Петров", "ru"), "ru")
    assert not names.contains(name_key("Иван", "ru"), "ru")
    assert not names.contains("", "ru")
    assert not PublicNames([])


def test_public_name_entries_are_normalized_for_stable_hash():
    first = PreprocessingSettings(public_names=("  Наруто ", "Мадара", "наруто"))
    second = PreprocessingSettings(public_names=("Мадара", "Наруто"))

    assert first.public_names == ("Мадара", "Наруто")
    assert first.config_hash == second.config_hash
    assert first.config_hash != PreprocessingSettings().config_hash


@pytest.mark.parametrize("names", [("",), ("   ",), ("x" * 101,), ("a",) * 1001])
def test_bad_public_name_entries_are_rejected(names):
    with pytest.raises(ValidationError):
        PreprocessingSettings(public_names=names)


def test_spacy_spans_carry_key_and_lemmas(analyzer):
    result = analyzer.analyze("Иван Петров снова снял отличные видео", "ru")

    assert [(span.key, span.lemmas) for span in result.names] == [
        (name_key("Иван Петров", "ru"), ("иван", "петров"))
    ]


def test_listed_name_is_kept_and_other_names_masked():
    text = "Мадара сильнее, чем Иван думает"
    fake = FakeAnalyzer(
        LinguisticResult(
            names=(
                NameSpan(
                    start=0, end=6, key=name_key("Мадара", "ru"), lemmas=("мадара",)
                ),
                NameSpan(
                    start=20, end=24, key=name_key("Иван", "ru"), lemmas=("иван",)
                ),
            ),
            lemmas=("сильный", "думать"),
        )
    )

    prepared = prepare(text, ("Мадара",), analyzer=fake)

    assert prepared.masked_text == "Мадара сильнее, чем [PERSON] думает"
    assert prepared.masked_persons == 1
    assert prepared.public_names == 1
    assert prepared.lemmas == ("сильный", "думать", "мадара")
    assert "has_person" in prepared.quality_flags


def test_only_public_names_leave_no_person_flag():
    fake = FakeAnalyzer(
        LinguisticResult(
            names=(NameSpan(start=0, end=6, key=name_key("Мадара", "ru")),),
            lemmas=(),
        )
    )

    prepared = prepare("Мадара вернулся", ("Мадара",), analyzer=fake)

    assert prepared.masked_text == "Мадара вернулся"
    assert prepared.masked_persons == 0
    assert prepared.public_names == 1
    assert "has_person" not in prepared.quality_flags


def test_without_list_names_are_masked_as_before(analyzer):
    prepared = prepare("Иван Петров снова снял отличные видео", analyzer=analyzer)

    assert prepared.masked_text.startswith("[PERSON]")
    assert prepared.public_names == 0


def test_public_names_require_ner():
    prepared = prepare("Супер")

    with pytest.raises(ValidationError):
        PreparedComment.model_validate(prepared.model_dump() | {"public_names": 1})


def test_pipeline_counts_kept_public_names(tmp_path):
    records = [
        record("Иван Петров снова снял отличные видео про кошек"),
        record("Angela Merkel hat gute Videos über Katzen gemacht", "d"),
    ]

    report = process_source(
        MemorySource(tmp_path, records),
        settings=PreprocessingSettings(public_names=("Angela Merkel",)),
    )

    assert report.counters.mask_counts.get("persons") == 1
    assert report.counters.public_names == 1


def test_title_words_match_all_name_words_in_any_form():
    titles = TitleWords(
        ["Мадара против Хаширамы", "Lightning McQueen's Greatest Moments"]
    )

    assert titles.contains(name_key("Мадару", "ru"), "ru")
    assert titles.contains(name_key("Хаширама", "ru"), "ru")
    assert titles.contains(name_key("McQueen", "en"), "en")
    assert not titles.contains(name_key("Мадара Петров", "ru"), "ru")
    assert not titles.contains("", "ru")
    assert not TitleWords([])


def test_rules_report_which_rule_kept_the_name():
    rules = PublicNameRules(
        PublicNames(["Наруто"]),
        TitleWords(["Наруто и Мадара"]),
        {"ru": frozenset({name_key("Гай", "ru")})},
    )

    assert rules.rule(name_key("Наруто", "ru"), "ru") == "list"
    assert rules.rule(name_key("Мадару", "ru"), "ru") == "titles"
    assert rules.rule(name_key("Гая", "ru"), "ru") == "frequent"
    assert rules.rule(name_key("Гая", "ru"), "en") is None
    assert rules.rule(name_key("Иван", "ru"), "ru") is None
    assert not PublicNameRules(PublicNames([]))


def test_rules_must_match_kept_names():
    fake = FakeAnalyzer(
        LinguisticResult(
            names=(NameSpan(start=0, end=6, key=name_key("Мадара", "ru")),),
            lemmas=(),
        )
    )
    prepared = prepare("Мадара вернулся", ("Мадара",), analyzer=fake)

    assert prepared.public_name_rules == ("list",)
    with pytest.raises(ValidationError):
        PreparedComment.model_validate(
            prepared.model_dump() | {"public_name_rules": ()}
        )


@pytest.mark.parametrize(("title_names", "kept"), [(True, 1), (False, 0)])
def test_pipeline_keeps_names_from_video_titles(tmp_path, title_names, kept):
    records = [record("Angela Merkel hat gute Videos über Katzen gemacht")]

    report = process_source(
        MemorySource(tmp_path, records, titles=("Interview mit Angela Merkel",)),
        settings=PreprocessingSettings(title_names=title_names),
    )

    assert report.counters.public_names == kept
    assert report.counters.public_name_rules == ({"titles": 1} if kept else {})
    assert report.counters.mask_counts.get("persons", 0) == 1 - kept


class CountingAnalyzer:
    adapter_id = "counting"

    def __init__(self, inner):
        self.inner = inner
        self.calls = 0

    def analyze(self, text, language):
        self.calls += 1
        return self.inner.analyze(text, language)


def frequent_records():
    texts = [
        ("Мадара был сильнее всех в этой серии", "v1"),
        ("Без Мадары эта арка была бы скучной", "v1"),
        ("Мадару победить никто не мог вообще", "v2"),
        ("Мадару победить никто не мог вообще", "v2"),
        ("Моя сестра Алёна смотрит эту серию", "v1"),
    ]
    return [
        record(text, f"c{number}").model_copy(update={"group_id": video})
        for number, (text, video) in enumerate(texts)
    ]


@pytest.mark.parametrize(
    ("comments", "videos", "kept"),
    [(0, 1, 0), (3, 1, 4), (3, 2, 4), (3, 3, 0), (4, 1, 0)],
)
def test_frequent_names_use_distinct_texts_and_videos(
    tmp_path, analyzer, comments, videos, kept
):
    settings = PreprocessingSettings(
        frequent_names_min_comments=comments, frequent_names_min_videos=videos
    )

    report = process_source(
        MemorySource(tmp_path / str(comments) / str(videos), frequent_records()),
        settings=settings,
    )

    assert report.counters.public_names == kept
    assert report.counters.public_name_rules == ({"frequent": kept} if kept else {})
    assert report.counters.mask_counts["persons"] == 5 - kept


def test_frequency_pass_reuses_analysis(tmp_path, analyzer, monkeypatch):
    counting = CountingAnalyzer(analyzer)
    monkeypatch.setattr(
        "youtube_analytics.preprocessing.pipeline.linguistic_analyzer",
        lambda settings: counting,
    )

    report = process_source(
        MemorySource(tmp_path, frequent_records()),
        settings=PreprocessingSettings(frequent_names_min_comments=3),
    )

    assert report.counters.public_names == 4
    assert counting.calls == 4
    rows = [
        PreparedComment.model_validate_json(line)
        for line in report.files["prepared_comments"].read_text().splitlines()
    ]
    assert "Алёна" not in " ".join(row.masked_text for row in rows)
    assert sum("Мадар" in row.masked_text for row in rows) == 4


def test_frequency_settings_come_from_collection_settings():
    collection = CollectionSettings(
        public_names=("Наруто",),
        frequent_names_min_comments=5,
        frequent_names_min_videos=2,
    )

    settings = PreprocessingSettings.from_collection(collection)

    assert settings.public_names == ("Наруто",)
    assert settings.frequent_names_min_comments == 5
    assert settings.frequent_names_min_videos == 2
    with pytest.raises(ValidationError):
        CollectionSettings(frequent_names_min_videos=0)
