import pytest

from youtube_analytics.preprocessing import CANDIDATE_LANGUAGES, LinguaLanguageDetector
from youtube_analytics.preprocessing.adapters import (
    LanguageDetector,
    create_language_detector,
)


@pytest.fixture(scope="module")
def detector():
    return create_language_detector("lingua")


def test_lingua_is_registered_adapter(detector):
    assert isinstance(detector, LanguageDetector)
    assert isinstance(detector, LinguaLanguageDetector)
    assert detector.adapter_id == "lingua"


def test_candidates_cover_working_and_neighbour_languages():
    assert {"ru", "en", "de"} <= set(CANDIDATE_LANGUAGES)
    assert {"uk", "kk", "es", "sv", "cs", "id"} <= set(CANDIDATE_LANGUAGES)
    assert not {"bg", "be"} & set(CANDIDATE_LANGUAGES)


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("Спасибо автору, очень полезное и интересное видео", "ru"),
        ("Thanks for the video, it was really helpful and interesting", "en"),
        ("Danke für das Video, es war wirklich hilfreich und interessant", "de"),
        ("Дякую автору, дуже корисне та цікаве відео", "uk"),
        ("Gracias por el vídeo, fue muy útil e interesante", "es"),
    ],
)
def test_clear_sentences_are_detected_with_confidence(detector, text, language):
    guess = detector.detect(text)

    assert guess.language == language
    assert 0 < guess.confidence <= 1


@pytest.mark.parametrize("text", ["", "ок", "da", "😀😀", "12345"])
def test_ambiguous_or_short_text_stays_unknown(detector, text):
    guess = detector.detect(text)

    assert guess.language is None
    assert guess.confidence == 0


@pytest.mark.parametrize(
    ("languages", "distance"),
    [(("ru",), 0.25), (("ru", "ru"), 0.25), (("ru", "xx"), 0.25), (("ru", "en"), 1.0)],
)
def test_invalid_configuration_is_rejected(languages, distance):
    with pytest.raises(ValueError):
        LinguaLanguageDetector(languages, distance)


def test_restricted_candidates_force_closest_language():
    detector = LinguaLanguageDetector(("ru", "en"), 0.0)

    assert (
        detector.detect("Дякую автору, дуже корисне та цікаве відео").language == "ru"
    )


@pytest.mark.parametrize(
    "text",
    [
        "Хахахахахаххахахаха 😂😂😂",
        "Кому вообще смешно с пердежа котёнка",
        "В животе вообще ужасно",
    ],
)
def test_russian_slang_and_laughter_stay_russian(detector, text):
    assert detector.detect(text).language == "ru"


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("De där små kattungarna har en magisk förmåga att förvandla", "sv"),
        ("Nádhera. Miluju kotiky, malá koťátka", "cs"),
        ("Bagian anak kucing putih yang meluncur di lantai itu bikin ngakak", "id"),
    ],
)
def test_frequent_foreign_languages_do_not_fall_into_working_ones(
    detector, text, language
):
    assert detector.detect(text).language == language
