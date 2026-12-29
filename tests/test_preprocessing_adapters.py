import pytest
from pydantic import ValidationError

from youtube_analytics.errors import ParserError
from youtube_analytics.preprocessing import adapters
from youtube_analytics.preprocessing.adapters import (
    LanguageDetector,
    LanguageGuess,
    LinguisticAnalyzer,
    LinguisticResult,
    NameSpan,
    apply_name_mask,
    create_language_detector,
    create_linguistic_analyzer,
    register_language_detector,
    register_linguistic_analyzer,
)


def spans(*pairs):
    return [NameSpan(start=start, end=end) for start, end in pairs]


def test_stub_adapters_satisfy_protocols_and_evaluate_nothing():
    detector = create_language_detector("none")
    analyzer = create_linguistic_analyzer("none")

    assert isinstance(detector, LanguageDetector)
    assert isinstance(analyzer, LinguisticAnalyzer)
    assert detector.adapter_id == analyzer.adapter_id == "none"
    assert detector.detect("Привет") == LanguageGuess(language=None, confidence=0)
    assert analyzer.analyze("Привет, Иван", "ru") == LinguisticResult()
    assert LinguisticResult().lemmas is None


def test_unknown_adapter_is_reported():
    with pytest.raises(ParserError, match="Неизвестный адаптер"):
        create_language_detector("missing")
    with pytest.raises(ParserError, match="Неизвестный адаптер"):
        create_linguistic_analyzer("missing")


def test_adapters_are_registered_once(monkeypatch):
    monkeypatch.setattr(adapters, "_DETECTORS", {})
    monkeypatch.setattr(adapters, "_ANALYZERS", {})

    class Detector:
        adapter_id = "fake"

        def detect(self, text):
            return LanguageGuess(language="de", confidence=0.9)

    register_language_detector("fake")(Detector)
    register_linguistic_analyzer("fake")(adapters.NoLinguisticAnalyzer)

    assert create_language_detector("fake").detect("Hallo").language == "de"
    assert create_linguistic_analyzer("fake").analyze("x", None) == LinguisticResult()
    with pytest.raises(ValueError):
        register_language_detector("fake")(Detector)
    with pytest.raises(ValueError):
        register_linguistic_analyzer("fake")(adapters.NoLinguisticAnalyzer)


@pytest.mark.parametrize(
    "values",
    [
        {"language": "rus", "confidence": 0.5},
        {"language": "RU", "confidence": 0.5},
        {"language": "ru", "confidence": 1.5},
        {"language": "ru", "confidence": -0.1},
        {"language": "ru", "confidence": float("nan")},
        {"language": None, "confidence": 0.3},
    ],
)
def test_language_guess_rejects_invalid_values(values):
    with pytest.raises(ValidationError):
        LanguageGuess.model_validate(values)


@pytest.mark.parametrize("bounds", [(3, 3), (5, 2), (-1, 2)])
def test_name_span_requires_positive_length(bounds):
    with pytest.raises(ValidationError):
        NameSpan(start=bounds[0], end=bounds[1])


def test_names_are_replaced_with_placeholder():
    text = "Иван Петров сказал Анне правду"

    masked, count = apply_name_mask(text, spans((19, 23), (0, 11)))

    assert masked == "[PERSON] сказал [PERSON] правду"
    assert count == 2


def test_overlapping_and_touching_spans_are_merged():
    overlapping = apply_name_mask("Анна-Мария пришла", spans((0, 6), (2, 10)))
    masked, count = apply_name_mask("Анна-Мария пришла", spans((0, 4), (4, 10)))

    assert overlapping == (masked, count)
    assert masked == "[PERSON] пришла"
    assert count == 1


def test_span_whitespace_is_kept_outside_placeholder():
    masked, count = apply_name_mask("Привет,  Олег !", spans((7, 14)))

    assert masked == "Привет,  [PERSON] !"
    assert count == 1


def test_existing_placeholders_are_not_masked_again():
    text = "[MENTION] и Олег, пишите на [EMAIL]"

    masked, count = apply_name_mask(text, spans((0, 9), (12, 16), (28, 35), (27, 30)))

    assert masked == "[MENTION] и [PERSON], пишите на [EMAIL]"
    assert count == 1


def test_whitespace_only_span_is_ignored():
    assert apply_name_mask("a   b", spans((1, 4))) == ("a   b", 0)


def test_span_outside_text_is_an_adapter_error():
    with pytest.raises(ValueError):
        apply_name_mask("Олег", spans((0, 10)))
