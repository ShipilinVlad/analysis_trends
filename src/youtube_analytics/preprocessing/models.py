from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictStr,
    StringConstraints,
    field_validator,
    model_validator,
)

from youtube_analytics.models import (
    DATA_RETENTION_PERIOD,
    CollectionSettings,
    Count,
    Identifier,
    PublicNames,
    RetentionInfo,
    RunReport,
    RunStatus,
    UtcDatetime,
    normalize_public_names,
)
from youtube_analytics.preprocessing.adapters import LanguageCode
from youtube_analytics.preprocessing.filters import (
    SPAM_REASONS,
    TOPIC_ONLY_REASONS,
    FilterReason,
    FilterThresholds,
)
from youtube_analytics.preprocessing.language import (
    CANDIDATE_LANGUAGES,
    MINIMUM_RELATIVE_DISTANCE,
)
from youtube_analytics.preprocessing.names import PublicNameRule
from youtube_analytics.preprocessing.rules import RULES_VERSION, TextFeatures

PIPELINE_VERSION = "preprocessing-v2"
SourceType = Literal["youtube", "csv", "json"]
ConfigHash = Annotated[str, StringConstraints(strict=True, pattern=r"^[0-9a-f]{64}$")]
RuleFlag = Literal[
    "empty_text",
    "symbols_only",
    "has_url",
    "has_email",
    "has_phone_candidate",
    "has_mention",
    "long_character_run",
    "has_person",
]
WORKING_LANGUAGES = ("ru", "en", "de")


class _PreprocessingRecord(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, validate_default=True, allow_inf_nan=False
    )


class PreprocessingSettings(_PreprocessingRecord):
    mode: Literal["rules_and_filters"] = "rules_and_filters"
    rules_version: Literal["rules-v1"] = RULES_VERSION
    normalization: Literal["nfc_whitespace"] = "nfc_whitespace"
    duplicate_strategy: Literal["exact_normalized"] = "exact_normalized"
    parent_context: Literal["reference_only"] = "reference_only"
    language_detector: Literal["none", "lingua"] = "lingua"
    linguistic_analyzer: Literal["none", "spacy"] = "spacy"
    candidate_languages: tuple[LanguageCode, ...] = CANDIDATE_LANGUAGES
    working_languages: tuple[LanguageCode, ...] = WORKING_LANGUAGES
    minimum_relative_distance: float = Field(
        default=MINIMUM_RELATIVE_DISTANCE, ge=0, lt=1
    )
    min_language_letters: int = Field(default=10, ge=1, strict=True)
    link_spam_min_letters: int = Field(default=20, ge=0, strict=True)
    link_spam_placeholders: int = Field(default=3, ge=1, strict=True)
    copypasta_min_records: int = Field(default=3, ge=2, strict=True)
    copypasta_min_words: int = Field(default=5, ge=1, strict=True)
    min_topic_words: int = Field(default=3, ge=1, strict=True)
    long_run_length: int = Field(default=10, ge=2, strict=True)
    emoji_for_sentiment: bool = Field(default=True, strict=True)
    public_names: PublicNames = ()
    title_names: bool = Field(default=True, strict=True)
    frequent_names_min_comments: int = Field(default=3, ge=0, strict=True)
    frequent_names_min_videos: int = Field(default=1, ge=1, strict=True)

    @field_validator("public_names")
    @classmethod
    def normalize_names(cls, names: tuple[str, ...]) -> tuple[str, ...]:
        return normalize_public_names(names)

    @model_validator(mode="after")
    def validate_languages(self) -> Self:
        if (
            len(set(self.candidate_languages)) != len(self.candidate_languages)
            or len(self.candidate_languages) < 2
            or not self.working_languages
            or not set(self.working_languages) <= set(self.candidate_languages)
        ):
            raise ValueError(
                "Рабочие языки должны входить в список уникальных кандидатов"
            )
        return self

    @classmethod
    def from_collection(cls, settings: CollectionSettings) -> Self:
        return cls(
            public_names=settings.public_names,
            frequent_names_min_comments=settings.frequent_names_min_comments,
            frequent_names_min_videos=settings.frequent_names_min_videos,
        )

    @property
    def thresholds(self) -> FilterThresholds:
        return FilterThresholds(
            working_languages=self.working_languages,
            min_language_letters=self.min_language_letters,
            link_spam_min_letters=self.link_spam_min_letters,
            link_spam_placeholders=self.link_spam_placeholders,
            copypasta_min_records=self.copypasta_min_records,
            copypasta_min_words=self.copypasta_min_words,
            min_topic_words=self.min_topic_words,
            emoji_for_sentiment=self.emoji_for_sentiment,
        )

    @property
    def config_hash(self) -> str:
        return sha256(self.model_dump_json().encode("utf-8")).hexdigest()


class PreparedComment(_PreprocessingRecord):
    schema_version: int = Field(default=2, ge=2, le=2, strict=True)
    source_type: SourceType = "youtube"
    source_run_id: Identifier
    comment_id: Identifier
    video_id: Identifier
    parent_id: Identifier | None = None
    published_at: UtcDatetime | None
    source_updated_at: UtcDatetime | None
    source_collected_at: UtcDatetime | None
    dataset_label: StrictStr | None = None
    pipeline_version: Literal["preprocessing-v2"] = PIPELINE_VERSION
    rules_version: Literal["rules-v1"] = RULES_VERSION
    config_hash: ConfigHash
    status: Literal["prepared", "processing_error"] = "prepared"
    error_code: Literal["rule_processing_failed"] | None = None
    masked_text: StrictStr | None
    features: TextFeatures | None
    quality_flags: tuple[RuleFlag, ...] = ()
    privacy_status: Literal[
        "rules_only_unverified", "rules_and_ner", "not_evaluated"
    ] = "rules_only_unverified"
    masked_persons: Count = 0
    public_names: Count = 0
    public_name_rules: tuple[PublicNameRule, ...] = ()
    lemmas: tuple[StrictStr, ...] | None = None
    language: LanguageCode | None = None
    language_confidence: float = Field(default=0.0, ge=0, le=1)
    language_status: Literal["detected", "unknown", "not_evaluated"] = "not_evaluated"
    spam_status: Literal["clean", "spam", "not_evaluated"] = "not_evaluated"
    topic_decision: Literal["included", "excluded", "processing_error"]
    sentiment_decision: Literal["included", "excluded", "processing_error"]
    topic_exclusion_reason: FilterReason | None = None
    sentiment_exclusion_reason: FilterReason | None = None
    duplicate_group_id: Identifier | None = None
    parent_in_corpus: StrictBool | None = None
    parent_context_used: Literal[False] = False

    @model_validator(mode="after")
    def validate_decisions(self) -> Self:
        if self.source_type == "youtube" and (
            self.published_at is None
            or self.source_updated_at is None
            or self.source_collected_at is None
            or self.dataset_label is not None
        ):
            raise ValueError("Запись YouTube должна содержать даты и не иметь метки")
        if self.parent_id is None and self.parent_in_corpus is not None:
            raise ValueError("У родительского комментария нет ссылки на родителя")
        if (self.language is None) != (self.language_status != "detected"):
            raise ValueError("Язык указывается только при статусе detected")
        if self.language is None and self.language_confidence != 0:
            raise ValueError("Неопределённый язык не имеет уверенности")
        if self.status == "processing_error":
            if (
                self.error_code != "rule_processing_failed"
                or self.lemmas is not None
                or self.masked_persons
                or self.public_names
                or self.masked_text is not None
                or self.features is not None
                or self.quality_flags
                or self.privacy_status != "not_evaluated"
                or self.language_status != "not_evaluated"
                or self.spam_status != "not_evaluated"
                or self.topic_decision != "processing_error"
                or self.sentiment_decision != "processing_error"
                or self.topic_exclusion_reason is not None
                or self.sentiment_exclusion_reason is not None
            ):
                raise ValueError(
                    "Ошибка обработки не должна содержать частичный результат"
                )
            return self
        if (
            self.features is None
            or self.masked_text is None
            or self.error_code is not None
            or self.privacy_status == "not_evaluated"
        ):
            raise ValueError("Подготовленная запись должна содержать результат правил")
        if (self.privacy_status == "rules_and_ner") != (self.lemmas is not None):
            raise ValueError("Начальные формы есть только после поиска имён")
        if self.privacy_status != "rules_and_ner" and (
            self.masked_persons or self.public_names
        ):
            raise ValueError("Имена маскируются только после поиска имён")
        if len(self.public_name_rules) != self.public_names:
            raise ValueError("Для каждого оставленного имени указывается правило")
        if (self.masked_persons > 0) != ("has_person" in self.quality_flags):
            raise ValueError("Признак имени должен соответствовать числу масок")
        if self.privacy_status == "rules_and_ner" and (
            self.language_status != "detected"
            or self.topic_exclusion_reason == "unsupported_language"
        ):
            raise ValueError("Имена ищутся только для рабочих языков")
        topic = self.topic_exclusion_reason
        sentiment = self.sentiment_exclusion_reason
        if (
            "processing_error" in (self.topic_decision, self.sentiment_decision)
            or (self.topic_decision == "excluded") != (topic is not None)
            or (self.sentiment_decision == "excluded") != (sentiment is not None)
        ):
            raise ValueError("Решение об исключении должно иметь причину")
        if sentiment is not None and sentiment != topic:
            raise ValueError("Исключение из тональности исключает и из тем")
        if sentiment is None and topic is not None and topic not in TOPIC_ONLY_REASONS:
            raise ValueError("Только короткий текст и эмодзи исключаются лишь из тем")
        if sentiment in TOPIC_ONLY_REASONS:
            raise ValueError("Короткий текст и эмодзи остаются для тональности")
        if self.features.is_empty != (topic == "empty_text"):
            raise ValueError("Пустой текст исключается причиной empty_text")
        expected_language = {
            "empty_text": "not_evaluated",
            "no_letters": "not_evaluated",
            "link_spam": "not_evaluated",
            "copypasta": "not_evaluated",
            "emoji_only": "not_evaluated",
            "language_unknown": "unknown",
        }.get(topic, "detected")
        expected_spam = (
            "not_evaluated"
            if topic in ("empty_text", "no_letters")
            else "spam"
            if topic in SPAM_REASONS
            else "clean"
        )
        if (
            self.language_status != expected_language
            or self.spam_status != expected_spam
        ):
            raise ValueError("Статусы языка и спама должны соответствовать причине")
        return self


class PreprocessingSource(_PreprocessingRecord):
    source_type: SourceType = "youtube"
    run_id: Identifier
    report_path: Path | None
    comments_path: Path
    report_schema_version: int | None = Field(default=2, ge=2, le=2, strict=True)
    status: RunStatus
    started_at: UtcDatetime
    finished_at: UtcDatetime | None
    saved_comments: Count
    invalid_records: Count
    data_errors: StrictBool
    retention: RetentionInfo | None = None

    @classmethod
    def from_report(
        cls, report: RunReport, report_path: Path, comments_path: Path
    ) -> Self:
        return cls(
            run_id=report.run_id,
            report_path=report_path,
            comments_path=comments_path,
            report_schema_version=report.schema_version,
            status=report.status,
            started_at=report.started_at,
            finished_at=report.finished_at,
            saved_comments=report.counters.item_counts.saved_comments,
            invalid_records=report.counters.item_counts.invalid_records,
            data_errors=report.data_errors,
            retention=report.retention,
        )

    @property
    def effective_retention(self) -> RetentionInfo | None:
        if self.source_type != "youtube":
            return None
        if self.retention is not None:
            return self.retention
        return RetentionInfo(
            data_refreshed_at=self.started_at,
            review_due_at=self.started_at + DATA_RETENTION_PERIOD,
        )

    @model_validator(mode="after")
    def validate_source(self) -> Self:
        if self.source_type == "youtube":
            if self.report_path is None or self.report_schema_version is None:
                raise ValueError("Источнику YouTube нужен отчёт сборщика")
        elif (
            self.report_path is not None
            or self.report_schema_version is not None
            or self.retention is not None
        ):
            raise ValueError("Импортированный набор не имеет отчёта и срока хранения")
        if self.data_errors != bool(self.invalid_records):
            raise ValueError("Признак ошибок источника должен соответствовать счётчику")
        if self.status == RunStatus.RUNNING:
            if self.finished_at is not None:
                raise ValueError("Незавершённый источник не имеет даты окончания")
        elif self.finished_at is None or self.finished_at < self.started_at:
            raise ValueError("Нужна корректная дата окончания исходного запуска")
        if self.status == RunStatus.COMPLETED and self.data_errors:
            raise ValueError("Источник с ошибками данных не может быть completed")
        return self


class PreprocessingCounters(_PreprocessingRecord):
    input_records: Count = 0
    output_records: Count = 0
    prepared_records: Count = 0
    excluded_records: Count = 0
    processing_errors: Count = 0
    duplicate_ids: Count = 0
    duplicate_text_groups: Count = 0
    duplicate_text_records: Count = 0
    replies_with_parent: Count = 0
    replies_without_parent: Count = 0
    topic_included: Count = 0
    sentiment_included: Count = 0
    public_names: Count = 0
    public_name_rules: dict[PublicNameRule, Count] = Field(default_factory=dict)
    topic_exclusions: dict[FilterReason, Count] = Field(default_factory=dict)
    sentiment_exclusions: dict[FilterReason, Count] = Field(default_factory=dict)
    language_counts: dict[LanguageCode, Count] = Field(default_factory=dict)
    flag_counts: dict[RuleFlag, Count] = Field(default_factory=dict)
    mask_counts: dict[
        Literal["urls", "emails", "phone_candidates", "mentions", "persons"], Count
    ] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_counts(self) -> Self:
        if self.input_records != self.output_records + self.duplicate_ids:
            raise ValueError("Входные записи должны учитываться в выходе или дублях ID")
        if self.output_records != self.prepared_records + self.processing_errors:
            raise ValueError(
                "Каждый результат должен быть подготовленной записью или ошибкой"
            )
        if self.excluded_records > self.prepared_records:
            raise ValueError("Исключённые пустые записи входят в число подготовленных")
        if (
            self.duplicate_text_groups > self.duplicate_text_records
            or self.duplicate_text_records > self.output_records
            or (self.duplicate_text_groups == 0) != (self.duplicate_text_records == 0)
        ):
            raise ValueError("Некорректные счётчики повторов текста")
        if self.replies_with_parent + self.replies_without_parent > self.output_records:
            raise ValueError("Счётчики ответов превышают число результатов")
        for included, exclusions in (
            (self.topic_included, self.topic_exclusions),
            (self.sentiment_included, self.sentiment_exclusions),
        ):
            if included + sum(exclusions.values()) != self.prepared_records:
                raise ValueError(
                    "Каждая подготовленная запись включена или исключена по причине"
                )
        if any(self.sentiment_exclusions.get(reason) for reason in TOPIC_ONLY_REASONS):
            raise ValueError("Короткий текст и эмодзи не исключаются из тональности")
        if sum(self.language_counts.values()) > self.prepared_records:
            raise ValueError("Счётчик языков превышает число подготовленных записей")
        if sum(self.public_name_rules.values()) != self.public_names:
            raise ValueError("Счётчики правил должны давать число оставленных имён")
        if any(count > self.prepared_records for count in self.flag_counts.values()):
            raise ValueError("Счётчик признака превышает число подготовленных записей")
        return self


class PreprocessingIssue(_PreprocessingRecord):
    stage: Literal["source", "preparation", "storage"]
    code: Literal[
        "invalid_dataset_file",
        "invalid_source_report",
        "invalid_source_record",
        "source_changed",
        "source_count_mismatch",
        "output_write_failed",
        "preparation_failed",
    ]
    line_number: int | None = Field(default=None, gt=0, strict=True)


class PreprocessingReport(_PreprocessingRecord):
    schema_version: int = Field(default=2, ge=2, le=2, strict=True)
    processing_id: Identifier
    source: PreprocessingSource
    settings: PreprocessingSettings
    config_hash: ConfigHash
    pipeline_version: Literal["preprocessing-v2"] = PIPELINE_VERSION
    rules_version: Literal["rules-v1"] = RULES_VERSION
    started_at: UtcDatetime
    finished_at: UtcDatetime | None = None
    status: RunStatus = RunStatus.RUNNING
    input_complete: StrictBool = False
    retention: RetentionInfo | None
    counters: PreprocessingCounters = Field(default_factory=PreprocessingCounters)
    files: dict[str, Path] = Field(default_factory=dict)
    errors: tuple[PreprocessingIssue, ...] = ()

    @model_validator(mode="after")
    def validate_report(self) -> Self:
        if self.config_hash != self.settings.config_hash:
            raise ValueError(
                "Хеш настроек должен соответствовать сохранённым настройкам"
            )
        if self.retention != self.source.effective_retention:
            raise ValueError("Предобработка не должна изменять срок хранения источника")
        if self.status == RunStatus.RUNNING:
            if self.finished_at is not None:
                raise ValueError("Незавершённая обработка не имеет даты окончания")
        elif self.finished_at is None or self.finished_at < self.started_at:
            raise ValueError("Нужна корректная дата окончания обработки")
        if (
            self.input_complete
            and self.counters.input_records != self.source.saved_comments
        ):
            raise ValueError(
                "Полный проход должен соответствовать числу записей источника"
            )
        if self.status == RunStatus.COMPLETED and (
            not self.input_complete
            or self.source.status != RunStatus.COMPLETED
            or self.source.data_errors
            or self.errors
            or self.counters.processing_errors
            or self.counters.duplicate_ids
        ):
            raise ValueError("Неполную обработку или ошибки нельзя объявлять completed")
        return self
