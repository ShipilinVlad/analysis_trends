from datetime import UTC, datetime

import pytest
from pydantic import ValidationError
from test_source_adapters import MemorySource

from youtube_analytics.preprocessing import (
    PreparedComment,
    PreprocessingSettings,
    SourceRecord,
    SpacyLinguisticAnalyzer,
    prepare_record,
    process_source,
)
from youtube_analytics.preprocessing.adapters import (
    LanguageGuess,
    LinguisticAnalyzer,
    LinguisticResult,
    NameSpan,
    create_linguistic_analyzer,
)
from youtube_analytics.preprocessing.linguistics import looks_like_name
from youtube_analytics.preprocessing.records import linguistic_analyzer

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
        self.calls = []

    def analyze(self, text, language):
        self.calls.append((text, language))
        return self.result


def record(text):
    return SourceRecord(
        record_id="c",
        group_id="v",
        text=text,
        published_at=TIMESTAMP,
        updated_at=TIMESTAMP,
        collected_at=TIMESTAMP,
    )


def prepare(text, language="ru", analyzer=None):
    return prepare_record(
        record(text),
        "run",
        detector=FixedDetector(language),
        analyzer=analyzer,
    )


def test_spacy_is_registered_and_shared(analyzer):
    assert isinstance(analyzer, LinguisticAnalyzer)
    assert isinstance(analyzer, SpacyLinguisticAnalyzer)
    assert analyzer.adapter_id == "spacy"
    settings = PreprocessingSettings()
    assert linguistic_analyzer(settings) is linguistic_analyzer(settings)


@pytest.mark.parametrize(
    ("language", "text", "name"),
    [
        ("ru", "Иван Петров снова снял отличные видео про кошек", "Иван Петров"),
        ("en", "John Smith made great videos about cats", "John Smith"),
        ("de", "Angela Merkel hat gute Videos über Katzen gemacht", "Angela Merkel"),
    ],
)
def test_names_are_found_and_lemmas_skip_them(analyzer, language, text, name):
    result = analyzer.analyze(text, language)

    assert [text[span.start : span.end] for span in result.names] == [name]
    assert result.lemmas
    assert not {part.casefold() for part in name.split()} & set(result.lemmas)


def test_lemmas_are_lowercase_base_forms_without_stop_words_and_placeholders(
    analyzer,
):
    result = analyzer.analyze(
        "[MENTION] снял отличные видео про кошек [URL] 2026", "ru"
    )

    assert result.lemmas == ("снять", "отличный", "видео", "кошка")
    assert result.names == ()


def test_unsupported_language_is_not_analyzed(analyzer):
    assert analyzer.analyze("Muy buen video", "es") == LinguisticResult()
    assert analyzer.analyze("Текст", None) == LinguisticResult()


def test_working_language_record_gets_names_masked_and_lemmas(analyzer):
    prepared = prepare(
        "Иван Петров снова снял отличные видео, пишите на a@example.com",
        analyzer=analyzer,
    )

    assert prepared.masked_text.startswith("[PERSON] снова снял")
    assert prepared.masked_text.endswith("[EMAIL]")
    assert prepared.masked_persons == 1
    assert "has_person" in prepared.quality_flags
    assert prepared.privacy_status == "rules_and_ner"
    assert "иван" not in prepared.lemmas
    assert "Иван" not in prepared.model_dump_json()


def test_masked_names_are_reported_by_pipeline_counters(tmp_path):
    records = [
        record("Иван Петров снова снял отличные видео про кошек"),
        record("Спасибо автору, очень полезное и интересное видео").model_copy(
            update={"record_id": "d"}
        ),
    ]

    report = process_source(MemorySource(tmp_path, records))

    assert report.counters.mask_counts.get("persons") == 1
    assert report.counters.flag_counts.get("has_person") == 1


def test_excluded_or_foreign_records_are_not_analyzed():
    fake = FakeAnalyzer(LinguisticResult(lemmas=("x",)))

    foreign = prepare("Muy buen video, gracias por todo", "es", fake)
    unknown = prepare("Супер", "ru", fake)

    assert fake.calls == []
    assert foreign.privacy_status == unknown.privacy_status == "rules_only_unverified"
    assert foreign.lemmas is unknown.lemmas is None


def test_analyzer_without_model_keeps_rules_only_privacy():
    fake = FakeAnalyzer(LinguisticResult())

    prepared = prepare("Иван Петров снял отличные видео", "ru", fake)

    assert fake.calls == [("Иван Петров снял отличные видео", "ru")]
    assert prepared.privacy_status == "rules_only_unverified"
    assert prepared.lemmas is None
    assert prepared.masked_text == "Иван Петров снял отличные видео"


def test_bad_analyzer_span_becomes_processing_error():
    fake = FakeAnalyzer(
        LinguisticResult(names=(NameSpan(start=0, end=500),), lemmas=())
    )

    prepared = prepare("Иван Петров снял отличные видео", "ru", fake)

    assert prepared.status == "processing_error"
    assert prepared.masked_text is None


def test_stub_analyzer_setting_disables_ner():
    settings = PreprocessingSettings(linguistic_analyzer="none")

    prepared = prepare_record(
        record("Иван Петров снял отличные видео"),
        "run",
        settings,
        detector=FixedDetector("ru"),
    )

    assert prepared.privacy_status == "rules_only_unverified"
    assert prepared.lemmas is None


@pytest.mark.parametrize(
    "updates",
    [
        {"lemmas": None},
        {"privacy_status": "rules_only_unverified"},
        {"masked_persons": 0},
        {"quality_flags": ()},
    ],
)
def test_contract_keeps_ner_fields_consistent(updates):
    prepared = prepare(
        "Иван Петров снова снял отличные видео",
        analyzer=create_linguistic_analyzer("spacy"),
    )

    with pytest.raises(ValidationError):
        PreparedComment.model_validate(prepared.model_dump() | updates)


def test_ner_is_rejected_for_unknown_language():
    prepared = prepare("Супер")

    with pytest.raises(ValidationError):
        PreparedComment.model_validate(
            prepared.model_dump() | {"privacy_status": "rules_and_ner", "lemmas": ()}
        )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Иван Петров", True),
        ("Анна-Мария", True),
        ("O'Connor", True),
        ("goofballs 😹", False),
        ("да уш", False),
        ("Иван petrov", False),
        ("Агент 007", False),
        ("❤", False),
        ("", False),
    ],
)
def test_name_candidates_must_look_like_names(text, expected):
    assert looks_like_name(text) is expected


@pytest.mark.parametrize(
    "text",
    [
        "Danke für den klaren und hilfreichen Überblick!",
        "Tolles Video von deinem süßen Kätzchen. Ich habe es geteilt",
        "Sehr schlecht gemacht die Doku. Mehr Gedudel als alles andere.",
        "Haha! Glad it made you laugh! Thanks for watching!",
    ],
)
def test_capitalized_common_words_are_not_names(analyzer, text):
    language = "en" if text.startswith("Haha") else "de"

    assert analyzer.analyze(text, language).names == ()
