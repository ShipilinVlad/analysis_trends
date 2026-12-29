from functools import lru_cache

from youtube_analytics.models import CommentRecord
from youtube_analytics.preprocessing.adapters import (
    LanguageDetector,
    LinguisticAnalyzer,
    apply_name_mask,
    create_language_detector,
    create_linguistic_analyzer,
)
from youtube_analytics.preprocessing.filters import apply_filters
from youtube_analytics.preprocessing.models import (
    PreparedComment,
    PreprocessingSettings,
)
from youtube_analytics.preprocessing.names import (
    PublicNameRule,
    PublicNameRules,
    PublicNames,
)
from youtube_analytics.preprocessing.rules import prepare_text
from youtube_analytics.preprocessing.sources.base import SourceRecord


def prepare_comment(
    comment: CommentRecord,
    source_run_id: str,
    settings: PreprocessingSettings | None = None,
    *,
    parent_in_corpus: bool | None = None,
    duplicate_group_id: str | None = None,
) -> PreparedComment:
    return prepare_record(
        SourceRecord(
            record_id=comment.comment_id,
            group_id=comment.video_id,
            parent_id=comment.parent_id,
            text=comment.text,
            published_at=comment.published_at,
            updated_at=comment.updated_at,
            collected_at=comment.collected_at,
        ),
        source_run_id,
        settings,
        parent_in_corpus=parent_in_corpus,
        duplicate_group_id=duplicate_group_id,
    )


@lru_cache(maxsize=4)
def _cached_detector(
    name: str, languages: tuple[str, ...], distance: float
) -> LanguageDetector:
    return create_language_detector(
        name, languages=languages, minimum_relative_distance=distance
    )


def language_detector(settings: PreprocessingSettings) -> LanguageDetector:
    return _cached_detector(
        settings.language_detector,
        settings.candidate_languages,
        settings.minimum_relative_distance,
    )


@lru_cache(maxsize=2)
def _cached_analyzer(name: str) -> LinguisticAnalyzer:
    return create_linguistic_analyzer(name)


def linguistic_analyzer(settings: PreprocessingSettings) -> LinguisticAnalyzer:
    return _cached_analyzer(settings.linguistic_analyzer)


@lru_cache(maxsize=4)
def public_names(names: tuple[str, ...]) -> PublicNames:
    return PublicNames(names)


def public_name_rules(settings: PreprocessingSettings) -> PublicNameRules:
    return PublicNameRules(public_names(settings.public_names))


def prepare_record(
    record: SourceRecord,
    source_run_id: str,
    settings: PreprocessingSettings | None = None,
    *,
    parent_in_corpus: bool | None = None,
    duplicate_group_id: str | None = None,
    duplicate_group_size: int = 1,
    source_type: str = "youtube",
    detector: LanguageDetector | None = None,
    analyzer: LinguisticAnalyzer | None = None,
    public: PublicNameRules | None = None,
) -> PreparedComment:
    settings = PreprocessingSettings() if settings is None else settings
    identity = {
        "source_type": source_type,
        "source_run_id": source_run_id,
        "comment_id": record.record_id,
        "video_id": record.group_id,
        "parent_id": record.parent_id,
        "published_at": record.published_at,
        "source_updated_at": record.updated_at,
        "source_collected_at": record.collected_at,
        "config_hash": settings.config_hash,
        "parent_in_corpus": parent_in_corpus,
        "duplicate_group_id": duplicate_group_id,
        "dataset_label": record.label,
    }
    try:
        result = prepare_text(record.text)
        flags = result.flags
        if result.features.longest_character_run >= settings.long_run_length:
            flags = (*flags, "long_character_run")
        decision = apply_filters(
            result.masked_text,
            result.features,
            thresholds=settings.thresholds,
            detector=language_detector(settings) if detector is None else detector,
            duplicate_group_size=duplicate_group_size,
        )
        masked_text = result.masked_text
        privacy_status = result.privacy_status
        persons = 0
        rules: list[PublicNameRule] = []
        lemmas = None
        if decision.language in settings.working_languages:
            analysis = (
                linguistic_analyzer(settings) if analyzer is None else analyzer
            ).analyze(masked_text, decision.language)
            if analysis.lemmas is not None:
                known = public_name_rules(settings) if public is None else public
                kept = []
                hidden = []
                for name in analysis.names:
                    rule = known.rule(name.key, decision.language) if known else None
                    if rule is None:
                        hidden.append(name)
                    else:
                        kept.append(name)
                        rules.append(rule)
                masked_text, persons = apply_name_mask(masked_text, hidden)
                lemmas = analysis.lemmas + tuple(
                    lemma for name in kept for lemma in name.lemmas
                )
                privacy_status = "rules_and_ner"
                if persons:
                    flags = (*flags, "has_person")
        return PreparedComment(
            **identity,
            rules_version=result.rules_version,
            masked_text=masked_text,
            features=result.features,
            quality_flags=flags,
            privacy_status=privacy_status,
            masked_persons=persons,
            public_names=len(rules),
            public_name_rules=tuple(rules),
            lemmas=lemmas,
            language=decision.language,
            language_confidence=decision.language_confidence,
            language_status=decision.language_status,
            spam_status=decision.spam_status,
            topic_decision="excluded"
            if decision.topic_exclusion_reason
            else "included",
            sentiment_decision="excluded"
            if decision.sentiment_exclusion_reason
            else "included",
            topic_exclusion_reason=decision.topic_exclusion_reason,
            sentiment_exclusion_reason=decision.sentiment_exclusion_reason,
        )
    except RecursionError:
        raise
    except (
        ArithmeticError,
        AttributeError,
        LookupError,
        RuntimeError,
        TypeError,
        ValueError,
    ):
        return PreparedComment(
            **identity,
            status="processing_error",
            error_code="rule_processing_failed",
            masked_text=None,
            features=None,
            privacy_status="not_evaluated",
            topic_decision="processing_error",
            sentiment_decision="processing_error",
        )
