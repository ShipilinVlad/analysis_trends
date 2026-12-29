import importlib
from collections.abc import Callable
from contextlib import suppress
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

from pydantic import ValidationError

from youtube_analytics.analysis import (
    COMMENT_SCOPES,
    COMPARED_MODELS,
    FALLBACK_MODEL,
    SENTIMENT_LABELS,
    EvaluationReport,
    FinetuneCard,
    FinetuneProgress,
    ModelCard,
    SentimentLabel,
    SentimentProgress,
    SentimentReport,
    SplitMetrics,
    TrainingData,
    analyze_sentiment,
    collect_examples,
    compare_sentiment_models,
    default_model,
    evaluate_sentiment,
    export_labeling_task,
    finetune_sentiment,
    import_labels,
    label_counts,
    labels_path,
    load_labels,
    ordered_models,
    parse_label_mapping,
    parse_quotas,
    sentiment_analyzers,
    train_embeddings_logreg,
)
from youtube_analytics.errors import InvalidRequestError, ParserError, SettingsError
from youtube_analytics.group_runner import run_video_group
from youtube_analytics.models import (
    CollectionSettings,
    Operation,
    RunReport,
    RunStatus,
    SearchQuery,
)
from youtube_analytics.preprocessing import (
    DatasetColumns,
    PreprocessingProgress,
    PreprocessingReport,
    PreprocessingSettings,
    open_dataset,
    process_export,
    process_source,
)
from youtube_analytics.retention import delete_expired_runs, scan_retention
from youtube_analytics.runner import run_video_collection
from youtube_analytics.search_runner import run_search_collection
from youtube_analytics.settings import (
    SETTINGS_PATH,
    EnvironmentSettings,
    load_settings,
    parse_limit,
    parse_period,
    resolve_output_dir,
    save_settings,
)
from youtube_analytics.video_input import parse_video_id, parse_video_ids
from youtube_analytics.youtube_client import YouTubeClient


def _format_period(start: datetime | None, end: datetime | None) -> str:
    if start is None and end is None:
        return "не задан"
    first = start.date().isoformat() if start is not None else "без начала"
    last = (
        (end - timedelta(days=1)).date().isoformat() if end is not None else "без конца"
    )
    return f"{first} - {last}, включительно по UTC"


def _show_settings(settings: CollectionSettings) -> None:
    def limit(value: int | None) -> str:
        return str(value) if value is not None else "без лимита"

    print(f"1. Собирать ответы: {'да' if settings.include_replies else 'нет'}")
    print(f"2. Максимум видео на язык: {limit(settings.max_videos_per_language)}")
    print(
        "3. Максимум комментариев верхнего уровня на видео: "
        f"{limit(settings.max_top_level_comments_per_video)}"
    )
    print(
        f"4. Максимум ответов на комментарий: {limit(settings.max_replies_per_thread)}"
    )
    print(f"5. Порядок видео: {settings.video_order}")
    print(
        "6. Период публикации видео: "
        f"{_format_period(settings.video_published_from, settings.video_published_to)}"
    )
    print(
        "7. Период публикации комментариев: "
        f"{_format_period(settings.comment_published_from, settings.comment_published_to)}"
    )
    print(f"8. Формат экспорта: {settings.export_format.upper()}")
    print(f"9. Папка результатов: {resolve_output_dir(settings.output_dir)}")
    if EnvironmentSettings().in_docker:
        print("/app/data в контейнере соответствует папке data на компьютере.")
        print("Выбирайте /app/data или её подкаталог.")


def _read_value(prompt: str) -> str | None:
    while True:
        value = input(prompt).strip()
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            print("Ввод содержит некорректные символы. Повторите ввод.")
            continue
        return None if value.casefold() == "back" else value


def _edit_settings(settings: CollectionSettings, choice: str) -> CollectionSettings:
    limits = {
        "2": "max_videos_per_language",
        "3": "max_top_level_comments_per_video",
        "4": "max_replies_per_thread",
    }
    updates = {}
    if choice in ("6", "7"):
        period = "video" if choice == "6" else "comment"
        start = _read_value("Начальная дата (ГГГГ-ММ-ДД, all - без границы): ")
        if start is None:
            return settings
        end = _read_value(
            "Конечная дата включительно (ГГГГ-ММ-ДД, all - без границы): "
        )
        if end is None:
            return settings
        start_field = f"{period}_published_from"
        end_field = f"{period}_published_to"
        updates[start_field], updates[end_field] = parse_period(
            start, end, getattr(settings, start_field), getattr(settings, end_field)
        )
    else:
        prompts = {
            "1": "Собирать ответы (да/нет): ",
            "2": "Максимум видео на язык (число или all): ",
            "3": "Максимум родителей на видео (число или all): ",
            "4": "Максимум ответов на родителя (число или all): ",
            "5": "Порядок видео (relevance/date/viewCount): ",
            "8": "Формат экспорта (json/csv): ",
            "9": "Папка результатов: ",
        }
        value = _read_value(prompts[choice])
        if value is None or not value:
            return settings
        if choice in limits:
            field = limits[choice]
            updates[field] = parse_limit(value, getattr(settings, field))
        elif choice == "1":
            answers = {"да": True, "нет": False, "yes": True, "no": False}
            if value.casefold() not in answers:
                raise SettingsError("Введите да или нет")
            updates["include_replies"] = answers[value.casefold()]
        elif choice == "5":
            orders = {
                "relevance": "relevance",
                "date": "date",
                "viewcount": "viewCount",
            }
            if value.casefold() not in orders:
                raise SettingsError("Введите relevance, date или viewCount")
            updates["video_order"] = orders[value.casefold()]
        elif choice == "8":
            if value.casefold() not in ("json", "csv"):
                raise SettingsError("Введите json или csv")
            updates["export_format"] = value.casefold()
        elif choice == "9":
            updates["output_dir"] = value
    try:
        return CollectionSettings.model_validate(settings.model_dump() | updates)
    except ValidationError:
        raise SettingsError("Некорректное значение настройки") from None


def _settings_menu(path: Path) -> None:
    try:
        settings = load_settings(path)
    except SettingsError as error:
        print(error)
        answer = (
            input("Редактировать значения по умолчанию? (да/нет): ").strip().casefold()
        )
        if answer != "да":
            return
        settings = CollectionSettings()
        print("Файл будет заменён только после сохранения изменения.")
    _show_settings(settings)
    print(
        "Выберите номер настройки. Пустой ввод сохраняет значение, back отменяет ввод."
    )
    while True:
        command = input("settings> ").strip().casefold()
        if command == "back":
            return
        if not command:
            continue
        if command not in {str(number) for number in range(1, 10)}:
            print("Выберите номер от 1 до 9 или back для возврата.")
            continue
        try:
            updated = _edit_settings(settings, command)
            if updated == settings:
                print("Настройки не изменены.")
                continue
            save_settings(updated, path)
        except SettingsError as error:
            print(error)
            continue
        settings = updated
        print("Настройки сохранены.")
        _show_settings(settings)


def _show_help() -> None:
    print(
        "Результаты process-export хранятся внутри исходного запуска и удаляются вместе с ним через cleanup."
    )
    print(
        "Маскировка правилами не гарантирует анонимизацию; срок хранения источника не продлевается."
    )
    print(
        "process-export - отдельно подготовить comments.jsonl по report.json без API и изменения источника."
    )
    print(
        "process-dataset - подготовить открытый набор CSV, TSV, JSON или JSONL, срок хранения YouTube к нему не относится."
    )
    print(
        "analyze-sentiment - оценить тональность по preprocessing_report.json; результат хранится внутри исходного запуска."
    )
    print(
        "evaluate-sentiment - сравнить метки модели с разметкой набора: accuracy, macro F1, матрица ошибок."
    )
    print(
        "export-labeling - выбрать неразмеченные комментарии из отчётов предобработки в CSV для разметки."
    )
    print(
        "import-labels - перенести метки из размеченного CSV в хранилище без текстов (data/labeling/labels.csv)."
    )
    print(
        "train-sentiment - обучить на разметке embeddings-logreg (векторы bge-m3 и логистическая регрессия) или дообучить xlmr-finetuned на видеокарте."
    )
    print(
        "compare-sentiment - сравнить модели на тестовой части: macro F1 по языкам, доверительные интервалы, таблица для записки."
    )
    print("cleanup - выбрать просроченные папки и удалить их после подтверждения.")
    print(
        "collect-videos - собрать комментарии списка видео без поиска; пустая строка завершает список."
    )
    print(
        "collect-video - собрать комментарии одного видео по ссылке или ID без поиска."
    )
    print(
        "collect - собрать комментарии по русскому, английскому и, по желанию, немецкому поисковым запросам."
    )
    print(
        "settings - показать и изменить настройки; back - отменить ввод или вернуться."
    )
    print(
        "public-names - список публичных имён, которые не скрываются при предобработке."
    )
    print("help - показать справку; exit - завершить программу.")
    print("Лимит родителей задаётся на видео, лимит ответов - на родителя.")
    print(
        "Ответы не расходуют лимит родителей и собираются только для выбранных родителей."
    )
    print("all снимает лимит, пустой ввод при редактировании сохраняет значение.")
    print("Даты: ГГГГ-ММ-ДД, обе даты включаются целиком по UTC.")
    print("Ответы к родителям вне выбранного периода не собираются.")
    print("Цель по числу пригодных видео задаётся на каждый поисковый запрос.")
    print("Язык запроса влияет на поиск и не определяет язык комментариев.")
    print(
        "Ссылки на видео: watch, youtu.be, shorts, embed, live. Лимит видео на язык к ним не применяется."
    )


def _show_collection_result(report: RunReport) -> None:
    statuses = {
        RunStatus.COMPLETED: "завершён",
        RunStatus.PARTIAL: "завершён частично",
        RunStatus.FAILED: "завершился с ошибкой",
        RunStatus.INTERRUPTED: "прерван",
    }
    print(f"Сбор {statuses[report.status]}.")
    counters = report.counters
    print(
        f"Видео найдено: {counters.videos_found}, обработано: {counters.videos_processed}."
    )
    print(f"Родителей: {counters.top_level_comments}, ответов: {counters.replies}.")
    print(f"Некорректных записей: {counters.item_counts.invalid_records}.")
    if not report.search_results:
        for operation in report.operations:
            if (
                operation.operation == Operation.TOP_LEVEL_COMMENTS
                and operation.stop_reason is not None
            ):
                print(f"Видео {operation.video_id}: {operation.stop_reason.value}.")
    for result in report.search_results:
        target = "без лимита" if result.target is None else str(result.target)
        print(
            f"Запрос {result.query_id}: пригодных видео {len(result.usable_video_ids)}, цель {target}."
        )
        if result.shortfall:
            print(f"Недобор: {result.shortfall}.")
        if result.stop_reason is not None:
            print(f"Причина остановки: {result.stop_reason.value}.")
    for error in report.errors:
        print(f"Ошибка {error.operation.value}: {error.reason}.")
    shown_paths = set()
    for name, path in report.files.items():
        if path in shown_paths:
            continue
        print(f"{name}: {path}")
        shown_paths.add(path)


def _collect_menu(
    path: Path, *, mode: Literal["search", "video", "videos"] = "search"
) -> None:
    try:
        settings = load_settings(path)
        try:
            environment = EnvironmentSettings()
        except ValidationError:
            print("Некорректные параметры окружения.")
            return
        key = environment.youtube_api_key
        if key is None or not key.get_secret_value().strip():
            print(
                "Не задан YOUTUBE_API_KEY. Добавьте ключ в .env или переменные окружения."
            )
            return
        queries = []
        video_id = None
        video_ids = []
        if mode == "videos":
            print("Введите ссылки или ID через пробел, можно несколькими строками.")
            print("Пустая строка завершает список, back отменяет весь ввод.")
            while True:
                value = _read_value("Видео: ")
                if value is None:
                    print("Сбор отменён.")
                    return
                if not value:
                    if video_ids:
                        video_ids = list(dict.fromkeys(video_ids))
                        print(f"Уникальных видео: {len(video_ids)}.")
                        break
                    print("Список видео не должен быть пустым.")
                    continue
                try:
                    parsed = parse_video_ids(value)
                except InvalidRequestError as error:
                    print(error)
                    print("Строка не добавлена. Исправьте её или введите back.")
                    continue
                video_ids.extend(parsed)
        elif mode == "video":
            print("Введите ссылку или ID видео. back отменяет ввод до начала сбора.")
            while True:
                value = _read_value("Видео: ")
                if value is None:
                    print("Сбор отменён.")
                    return
                try:
                    video_id = parse_video_id(value)
                except InvalidRequestError as error:
                    print(error)
                    continue
                break
        else:
            print(
                "Введите русский и английский запросы, немецкий - по желанию. back отменяет ввод до начала сбора."
            )
            for language, label, required in (
                ("ru", "Русский запрос", True),
                ("en", "Английский запрос", True),
                ("de", "Немецкий запрос (пусто - пропустить)", False),
            ):
                while True:
                    text = _read_value(f"{label}: ")
                    if text is None:
                        print("Сбор отменён.")
                        return
                    if not text and not required:
                        break
                    if text:
                        queries.append(
                            SearchQuery(
                                query_id=language, language_hint=language, text=text
                            )
                        )
                        break
                    print("Поисковый запрос не должен быть пустым.")

        last_progress = None

        def show_progress(report: RunReport) -> None:
            nonlocal last_progress
            counters = report.counters
            progress = (
                counters.videos_found,
                counters.videos_processed,
                counters.top_level_comments,
                counters.replies,
                counters.item_counts.invalid_records,
            )
            if progress == last_progress:
                return
            last_progress = progress
            print(
                f"Видео: найдено {progress[0]}, обработано {progress[1]}; "
                f"родителей {progress[2]}, ответов {progress[3]}, "
                f"некорректных записей {progress[4]}."
            )

        print("Начинаю сбор. Ctrl+C прерывает запуск с сохранением результатов.")
        with YouTubeClient(key) as client:
            if mode == "videos":
                report = run_video_group(
                    client, tuple(video_ids), settings, on_progress=show_progress
                )
            elif video_id is not None:
                report = run_video_collection(
                    client, video_id, settings, on_progress=show_progress
                )
            else:
                report = run_search_collection(
                    client, tuple(queries), settings, on_progress=show_progress
                )
        _show_collection_result(report)
    except ParserError as error:
        print(error)
    except (EOFError, KeyboardInterrupt):
        print("Сбор отменён.")


def _show_retention_status(output_dir: Path) -> None:
    try:
        scan = scan_retention(output_dir)
    except ParserError as error:
        print(f"Не удалось проверить срок хранения: {error}")
        return
    if scan.expired_runs:
        print(
            f"Просроченных папок: {len(scan.expired_runs)}. Требуется обновление или удаление данных."
        )
        for run in scan.expired_runs:
            print(
                f"{run.directory} - срок проверки {run.review_due_at.isoformat()} (UTC)."
            )
            for path in run.files:
                print(f"  {path}")
    for issue in scan.issues:
        print(f"Не удалось проверить {issue.directory}: {issue.message}.")


def _cleanup_menu(path: Path) -> None:
    try:
        settings = load_settings(path)
        scan = scan_retention(settings.output_dir)
        for issue in scan.issues:
            print(f"Не удалось проверить {issue.directory}: {issue.message}.")
        runs = scan.expired_runs
        if not runs:
            print("Нет проверенных просроченных папок для очистки.")
            return
        for index, run in enumerate(runs, start=1):
            print(
                f"{index}. {run.directory} - срок проверки {run.review_due_at.isoformat()} (UTC)."
            )
            for file in run.files:
                print(f"  {file}")
        while True:
            value = _read_value("Номера папок через пробел, all - все, back - отмена: ")
            if value is None:
                print("Очистка отменена.")
                return
            if value.casefold() == "all":
                selected = runs
                break
            try:
                numbers = {int(number) for number in value.split()}
                if not numbers or not numbers <= set(range(1, len(runs) + 1)):
                    raise ValueError
            except ValueError:
                print("Введите номера из списка, all или back.")
                continue
            selected = tuple(
                run for index, run in enumerate(runs, start=1) if index in numbers
            )
            break
        print("Будут удалены папки со всеми файлами:")
        for run in selected:
            print(f"  {run.directory}")
        answer = _read_value("Для подтверждения удаления введите да: ")
        if answer is None or answer.casefold() != "да":
            print("Очистка отменена.")
            return
        result = delete_expired_runs(settings.output_dir, selected)
        for directory in result.deleted:
            print(f"Удалено: {directory}")
        for issue in result.issues:
            print(f"Не удалось очистить {issue.directory}: {issue.message}.")
        if result.interrupted:
            print("Очистка прервана. Остальные папки сохранены.")
    except ParserError as error:
        print(error)
    except (EOFError, KeyboardInterrupt):
        print("Очистка отменена.")


def _preprocessing_progress() -> Callable[[PreprocessingProgress], None]:
    previous_phase = None

    def show_progress(progress: PreprocessingProgress) -> None:
        nonlocal previous_phase
        if (
            progress.phase != previous_phase
            or progress.records % 1000 == 0
            or progress.records == progress.total
        ):
            label = {"index": "Индексирование", "names": "Поиск частых имён"}.get(
                progress.phase, "Подготовка"
            )
            print(f"{label}: {progress.records}/{progress.total}.")
            previous_phase = progress.phase

    return show_progress


def _show_preprocessing_result(report: PreprocessingReport) -> None:
    statuses = {
        RunStatus.COMPLETED: "завершена",
        RunStatus.PARTIAL: "завершена частично",
        RunStatus.FAILED: "завершилась с ошибкой",
        RunStatus.INTERRUPTED: "прервана",
    }
    print(f"Предобработка {statuses[report.status]}.")
    counts = report.counters
    print(
        f"Входных записей: {counts.input_records}, выходных: {counts.output_records}."
    )
    print(
        f"Подготовлено: {counts.prepared_records}, пустых: {counts.excluded_records}, ошибок обработки: {counts.processing_errors}."
    )
    print(
        f"Для тем: включено {counts.topic_included}, исключено {sum(counts.topic_exclusions.values())}. "
        f"Для тональности: включено {counts.sentiment_included}, исключено {sum(counts.sentiment_exclusions.values())}."
    )
    if counts.mask_counts.get("persons") or counts.public_names:
        rules = {"list": "список", "titles": "названия видео", "frequent": "частые"}
        details = ", ".join(
            f"{rules[rule]} {count}"
            for rule, count in sorted(counts.public_name_rules.items())
        )
        print(
            f"Имён скрыто: {counts.mask_counts.get('persons', 0)}, оставлено публичных: {counts.public_names}"
            + (f" ({details})." if details else ".")
        )
    if counts.topic_exclusions:
        reasons = ", ".join(
            f"{reason} {count}"
            for reason, count in sorted(counts.topic_exclusions.items())
        )
        print(f"Причины исключения: {reasons}.")
    if counts.language_counts:
        languages = ", ".join(
            f"{language} {count}"
            for language, count in sorted(
                counts.language_counts.items(), key=lambda item: (-item[1], item[0])
            )
        )
        print(f"Языки: {languages}.")
    print(
        f"Дублей ID: {counts.duplicate_ids}, групп повторов текста: {counts.duplicate_text_groups}."
    )
    if report.retention is not None:
        print(
            f"Исходный сбор: {report.source.status.value}. Срок проверки данных: {report.retention.review_due_at.isoformat()} (UTC)."
        )
    for error in report.errors:
        position = (
            f", строка {error.line_number}" if error.line_number is not None else ""
        )
        print(f"Ошибка {error.stage}: {error.code}{position}.")
    for name, path in report.files.items():
        print(f"{name}: {path}")


def _preprocessing_settings(path: Path) -> PreprocessingSettings:
    try:
        return PreprocessingSettings.from_collection(load_settings(path))
    except SettingsError:
        print("Список публичных имён не прочитан, все найденные имена будут скрыты.")
        return PreprocessingSettings()


def _public_names_menu(path: Path) -> None:
    try:
        settings = load_settings(path)
    except SettingsError as error:
        print(error)
        return
    print(
        "Публичные имена не скрываются при предобработке: персонажи, известные люди, бренды."
    )
    print("Формы слова учитываются: «Мадара» покрывает «Мадару» и «Мадары».")
    print("+Имя - добавить, -Имя - удалить, пустой ввод или back - выход.")
    print(
        "частые N M - не скрывать имена, которые встречаются не меньше чем в N разных комментариях под M видео; частые 0 - выключить."
    )
    while True:
        names = settings.public_names
        print(
            f"Имён в списке: {len(names)}" + (f": {', '.join(names)}" if names else "")
        )
        if settings.frequent_names_min_comments:
            print(
                f"Частые имена: от {settings.frequent_names_min_comments} комментариев под {settings.frequent_names_min_videos} видео."
            )
        else:
            print("Частые имена: выключено.")
        try:
            command = input("public-names> ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if not command or command.casefold() == "back":
            return
        parts = command.split()
        if parts[0].casefold() == "частые":
            try:
                values = [int(value) for value in parts[1:]]
                if len(values) not in (1, 2):
                    raise ValueError
                updated = CollectionSettings.model_validate(
                    settings.model_dump()
                    | {
                        "frequent_names_min_comments": values[0],
                        "frequent_names_min_videos": values[1]
                        if len(values) == 2
                        else settings.frequent_names_min_videos,
                    }
                )
                save_settings(updated, path)
            except (ValueError, ValidationError):
                print("Введите: частые N M, где N от 0, M от 1. Например: частые 5 1")
                continue
            except SettingsError as error:
                print(error)
                continue
            settings = updated
            print("Порог сохранён. Он действует для следующих предобработок.")
            continue
        name = " ".join(command[1:].split())
        if command[0] not in "+-" or not name:
            print("Начните ввод с + или -, например: +Мадара Учиха")
            continue
        if command[0] == "+":
            updated_names = (*names, name)
        else:
            updated_names = tuple(
                item for item in names if item.casefold() != name.casefold()
            )
            if updated_names == names:
                print("Такого имени нет в списке.")
                continue
        try:
            updated = CollectionSettings.model_validate(
                settings.model_dump() | {"public_names": updated_names}
            )
            if updated == settings:
                print("Имя уже есть в списке.")
                continue
            save_settings(updated, path)
        except ValidationError:
            print("Имя должно быть не длиннее 100 символов, в списке - до 1000 имён.")
            continue
        except SettingsError as error:
            print(error)
            continue
        settings = updated
        print("Список сохранён. Он действует для следующих предобработок.")


def _process_dataset_menu(settings_path: Path) -> None:
    try:
        while True:
            value = _read_value("Путь к CSV, TSV, JSON или JSONL, back - отмена: ")
            if value is None:
                print("Импорт отменён.")
                return
            if value:
                break
            print("Нужен путь к файлу набора.")
        path = Path(value)
        while True:
            text = _read_value("Колонка с текстом, back - отмена: ")
            if text is None:
                print("Импорт отменён.")
                return
            if text:
                break
            print("Колонка с текстом обязательна.")
        optional = {}
        for field, label in (
            ("record_id", "Колонка ID (пусто - номер строки)"),
            ("published_at", "Колонка даты ISO 8601 (пусто - без даты)"),
            ("label", "Колонка метки (пусто - без метки)"),
        ):
            column = _read_value(f"{label}, back - отмена: ")
            if column is None:
                print("Импорт отменён.")
                return
            optional[field] = column or None
        source = open_dataset(path, DatasetColumns(text=text, **optional))
        print(f"Записей в наборе: {source.source.saved_comments}.")
        _show_preprocessing_result(
            process_source(
                source,
                settings=_preprocessing_settings(settings_path),
                on_progress=_preprocessing_progress(),
            )
        )
    except ParserError as error:
        print(error)
    except ValidationError:
        print("Некорректное имя колонки.")
    except (EOFError, KeyboardInterrupt):
        print("Импорт отменён.")


def _process_export_menu(settings_path: Path) -> None:
    try:
        while True:
            value = _read_value("Путь к report.json, back - отмена: ")
            if value is None:
                print("Предобработка отменена.")
                return
            if value:
                break
            print("Нужен путь к report.json.")
        report_path = Path(value)
        journal = _read_value(
            "Путь к comments.jsonl, пустой ввод - рядом с отчётом, back - отмена: "
        )
        if journal is None:
            print("Предобработка отменена.")
            return
        report = process_export(
            report_path,
            Path(journal) if journal else None,
            settings=_preprocessing_settings(settings_path),
            on_progress=_preprocessing_progress(),
        )
        _show_preprocessing_result(report)
    except ParserError as error:
        print(error)
    except (EOFError, KeyboardInterrupt):
        print("Предобработка отменена.")


def _label_shares(counts: dict[str, int]) -> str:
    total = sum(counts.values())
    names = {"negative": "негатив", "neutral": "нейтрально", "positive": "позитив"}
    return ", ".join(
        f"{names[label]} {counts.get(label, 0)} ({counts.get(label, 0) * 100 // total}%)"
        for label in SENTIMENT_LABELS
    )


def _show_sentiment_result(report: SentimentReport) -> None:
    statuses = {
        RunStatus.COMPLETED: "завершён",
        RunStatus.PARTIAL: "завершён частично",
        RunStatus.FAILED: "завершился с ошибкой",
        RunStatus.INTERRUPTED: "прерван",
    }
    counters = report.counters
    print(f"Анализ тональности {statuses[report.status]}. Модель: {report.model_id}.")
    print(
        f"Записей: {counters.input_records}, допущено: {counters.eligible_records}, "
        f"проанализировано: {counters.analyzed_records}, пропущено: {counters.skipped_records}."
    )
    if counters.unsupported_records:
        print(f"Не поддержано моделью (язык): {counters.unsupported_records}.")
    for group, counts in sorted(
        counters.label_counts.items(), key=lambda item: -sum(item[1].values())
    ):
        print(f"  {group}: {_label_shares(counts)}")
    scopes = {
        "video": "К видео",
        "reply": "Ответы",
        "mention": "Обращения к @ник",
    }
    for scope in COMMENT_SCOPES:
        if scope in counters.scope_counts:
            print(f"  {scopes[scope]}: {_label_shares(counters.scope_counts[scope])}")
    if report.retention is not None:
        print(
            f"Срок проверки данных: {report.retention.review_due_at.isoformat()} (UTC)."
        )
    for error in report.errors:
        position = (
            f", строка {error.line_number}" if error.line_number is not None else ""
        )
        print(f"Ошибка {error.stage}: {error.code}{position}.")
    for name, path in report.files.items():
        print(f"{name}: {path}")


def _analyze_sentiment_menu() -> None:
    try:
        while True:
            value = _read_value("Путь к preprocessing_report.json, back - отмена: ")
            if value is None:
                print("Анализ отменён.")
                return
            if value:
                break
            print("Нужен путь к preprocessing_report.json.")
        available = ", ".join(ordered_models())
        default = default_model()
        model = _read_value(
            f"Модель ({available}), пустой ввод - {default}, back - отмена: "
        )
        if model is None:
            print("Анализ отменён.")
            return
        model = model.casefold() or default
        if model == FALLBACK_MODEL and default == FALLBACK_MODEL:
            print(
                "Обученных моделей нет, используется готовая xlmr-twitter без дообучения. "
                "Обучить: train-sentiment."
            )
        print("Загружаю модель. Первый запуск скачивает веса в папку models.")
        print("Ctrl+C прерывает анализ с сохранением готовых результатов.")
        previous = 0

        def show_progress(progress: SentimentProgress) -> None:
            nonlocal previous
            if (
                progress.records - previous >= 1000
                or progress.records == progress.total
            ):
                print(f"Обработано записей: {progress.records}/{progress.total}.")
                previous = progress.records

        _show_sentiment_result(
            analyze_sentiment(Path(value), model=model, on_progress=show_progress)
        )
    except ParserError as error:
        print(error)
    except (EOFError, KeyboardInterrupt):
        print("Анализ отменён.")


def _show_evaluation(report: EvaluationReport) -> None:
    counters = report.counters
    source = "хранилище разметки" if report.label_source == "store" else "метки набора"
    who = f", разметчики: {', '.join(report.annotators)}" if report.annotators else ""
    print(f"Оценка модели {report.model_id}. Метки: {source}{who}.")
    print(
        f"Записей: {counters.records}, оценено: {counters.evaluated}, без метки: {counters.unlabeled}, "
        f"skip: {counters.skipped}, неизвестных меток: {counters.unmapped}."
    )
    if counters.unmapped_labels:
        labels = ", ".join(
            f"{label} {count}"
            for label, count in sorted(counters.unmapped_labels.items())
        )
        print(
            f"Неизвестные метки: {labels}. Задайте сопоставление, например 0=negative."
        )
    if report.overall is None:
        print("Нет размеченных примеров для оценки.")
        return
    overall = report.overall
    print(f"Всего: accuracy {overall.accuracy:.3f}, macro F1 {overall.macro_f1:.3f}.")
    for group, metrics in report.groups.items():
        print(
            f"  {group} ({metrics.support}): accuracy {metrics.accuracy:.3f}, macro F1 {metrics.macro_f1:.3f}"
        )
    print("Матрица ошибок (строки - разметка, столбцы - модель):")
    print("            " + "".join(f"{label:>10}" for label in SENTIMENT_LABELS))
    for expected in SENTIMENT_LABELS:
        row = "".join(
            f"{overall.confusion[expected][label]:>10}" for label in SENTIMENT_LABELS
        )
        print(f"{expected:>10}  {row}")
    for label in SENTIMENT_LABELS:
        metrics = overall.classes[label]
        print(
            f"  {label}: precision {metrics.precision:.3f}, recall {metrics.recall:.3f}, F1 {metrics.f1:.3f}, примеров {metrics.support}"
        )


def _evaluate_sentiment_menu() -> None:
    try:
        while True:
            value = _read_value("Путь к sentiment_report.json, back - отмена: ")
            if value is None:
                print("Оценка отменена.")
                return
            if value:
                break
            print("Нужен путь к sentiment_report.json.")
        while True:
            mapping = _read_value(
                "Сопоставление меток (0=negative,1=neutral,2=positive), пусто - по названиям, back - отмена: "
            )
            if mapping is None:
                print("Оценка отменена.")
                return
            try:
                parsed = parse_label_mapping(mapping)
            except ParserError as error:
                print(error)
                continue
            break
        source = _read_value(
            "Метки: пусто - из набора, labels - из хранилища разметки, back - отмена: "
        )
        if source is None:
            print("Оценка отменена.")
            return
        labels = None
        annotators = None
        if source.casefold() == "labels":
            labels = load_labels()
            chosen = _read_value(
                "Разметчики через запятую (например user,adjudicated), пусто - все, back - отмена: "
            )
            if chosen is None:
                print("Оценка отменена.")
                return
            annotators = [
                name.strip() for name in chosen.split(",") if name.strip()
            ] or None
        elif source:
            print("Используются метки набора.")
        report = evaluate_sentiment(
            Path(value), parsed, labels=labels, annotators=annotators
        )
        _show_evaluation(report)
        print(f"evaluation: {Path(value).parent / (report.evaluation_id + '.json')}")
    except ParserError as error:
        print(error)
    except (EOFError, KeyboardInterrupt):
        print("Оценка отменена.")


def _read_report_paths() -> list[Path] | None:
    print("Введите пути к preprocessing_report.json, по одному в строке.")
    print("Пустая строка завершает список, back отменяет ввод.")
    reports: list[Path] = []
    while True:
        value = _read_value("Отчёт: ")
        if value is None:
            return None
        if not value:
            if reports:
                return reports
            print("Нужен хотя бы один отчёт предобработки.")
            continue
        reports.append(Path(value))


def _export_labeling_menu() -> None:
    try:
        reports = _read_report_paths()
        if reports is None:
            print("Выгрузка отменена.")
            return
        while True:
            value = _read_value(
                "Квоты по языкам (пусто - ru=200,en=200), back - отмена: "
            )
            if value is None:
                print("Выгрузка отменена.")
                return
            try:
                quotas = parse_quotas(value or "ru=200,en=200")
            except ParserError as error:
                print(error)
                continue
            break
        task = export_labeling_task(reports, quotas)
        for language, quota in quotas.items():
            print(
                f"{language}: выбрано {task.counts.get(language, 0)} из {quota}, "
                f"доступно новых {task.available.get(language, 0)}."
            )
        print(f"Файл для разметки: {task.path}")
        print("Заполните колонку label: positive, neutral, negative или skip.")
        print("Потом выполните import-labels с этим файлом.")
        if task.review_due_at is not None:
            print(
                "Файл содержит тексты YouTube: удалите его после импорта и не позже "
                f"{task.review_due_at.isoformat()} (UTC)."
            )
    except ParserError as error:
        print(error)
    except (EOFError, KeyboardInterrupt):
        print("Выгрузка отменена.")


TRAINABLE_MODELS = ("embeddings-logreg", "xlmr-finetuned")


def _show_split_metrics(validation: SplitMetrics, test: SplitMetrics | None) -> None:
    for title, metrics in (("Валидация", validation), ("Тест", test)):
        if metrics is None:
            print(f"{title}: нет примеров.")
            continue
        overall = metrics.overall
        print(
            f"{title} ({overall.support}): accuracy {overall.accuracy:.3f}, macro F1 {overall.macro_f1:.3f}"
        )
        for group, item in metrics.groups.items():
            print(
                f"  {group} ({item.support}): accuracy {item.accuracy:.3f}, macro F1 {item.macro_f1:.3f}"
            )


def _show_retention_note(due: datetime | None) -> None:
    if due is not None:
        print(
            "Модель хранит только веса и карточку без текстов. Источники YouTube нужно "
            f"обновить или удалить до {due.isoformat()} (UTC)."
        )


def _show_training(card: ModelCard, directory: Path) -> None:
    print(f"Модель {card.train_id} сохранена: {directory}")
    search = ", ".join(
        f"C={value}: {score:.3f}" for value, score in card.regularization_search.items()
    )
    print(
        f"Подбор регуляризации кросс-валидацией на train и validation, {card.folds} фолдов (macro F1): {search}."
    )
    print(f"Выбрано C={card.regularization}, итоговое обучение на train и validation.")
    _show_split_metrics(card.validation, card.test)
    _show_retention_note(card.youtube_review_due_at)
    print("Модель доступна в analyze-sentiment как embeddings-logreg.")


def _show_finetune(card: FinetuneCard, directory: Path) -> None:
    print(f"Модель {card.train_id} сохранена: {directory}")
    stop = "ранняя остановка" if card.stopped_early else "все эпохи"
    print(
        f"Эпох: {len(card.history)} ({stop}), лучшая по валидации: {card.best_epoch}. "
        f"Устройство: {card.device}, точность: {card.precision}."
    )
    _show_split_metrics(card.validation, card.test)
    _show_retention_note(card.youtube_review_due_at)
    print("Модель доступна в analyze-sentiment как xlmr-finetuned.")


def _read_training_inputs() -> (
    tuple[list[Path], dict[str, SentimentLabel], list[str] | None] | None
):
    reports = _read_report_paths()
    if reports is None:
        return None
    while True:
        mapping = _read_value(
            "Сопоставление меток наборов (0=negative,1=neutral,2=positive), пусто - по названиям, back - отмена: "
        )
        if mapping is None:
            return None
        try:
            parsed = parse_label_mapping(mapping)
        except ParserError as error:
            print(error)
            continue
        break
    chosen = _read_value(
        "Разметчики хранилища через запятую (например user,adjudicated), пусто - все, back - отмена: "
    )
    if chosen is None:
        return None
    annotators = [name.strip() for name in chosen.split(",") if name.strip()] or None
    return reports, parsed, annotators


def _collect_training_data(
    reports: list[Path],
    parsed: dict[str, SentimentLabel],
    annotators: list[str] | None,
) -> TrainingData:
    data = collect_examples(
        reports,
        labels=load_labels(),
        annotators=annotators,
        label_mapping=parsed,
    )
    counters = data.counters
    print(
        f"Примеров: {counters['examples']}, без метки: {counters['unlabeled']}, "
        f"skip: {counters['skipped']}, неизвестных меток: {counters['unmapped']}, "
        f"повторов текста: {counters['duplicates']}."
    )
    print(
        ", ".join(
            f"{split}: {len(data.subset(split))}"
            for split in ("train", "validation", "test")
        )
    )
    return data


def _train_sentiment_menu() -> None:
    try:
        inputs = _read_training_inputs()
        if inputs is None:
            print("Обучение отменено.")
            return
        reports, parsed, annotators = inputs
        while True:
            model = _read_value(
                f"Модель ({', '.join(TRAINABLE_MODELS)}), пусто - {TRAINABLE_MODELS[0]}, back - отмена: "
            )
            if model is None:
                print("Обучение отменено.")
                return
            model = model.casefold() or TRAINABLE_MODELS[0]
            if model in TRAINABLE_MODELS:
                break
            print(f"Можно обучить: {', '.join(TRAINABLE_MODELS)}.")
        data = _collect_training_data(reports, parsed, annotators)
        if model == "xlmr-finetuned":
            print(
                "Дообучаю xlmr-twitter. Лучше на видеокарте: на процессоре это долго."
            )

            def show_epoch(progress: FinetuneProgress) -> None:
                print(
                    f"Эпоха {progress.epoch}/{progress.max_epochs}: loss {progress.train_loss:.4f}, "
                    f"macro F1 на валидации {progress.validation_macro_f1:.3f}, лучшая эпоха {progress.best_epoch}."
                )

            tuned, directory = finetune_sentiment(
                data, annotators=annotators, on_progress=show_epoch
            )
            _show_finetune(tuned, directory)
            return
        print("Считаю векторы bge-m3. Первый запуск скачивает веса в папку models.")
        card, directory = train_embeddings_logreg(data, annotators=annotators)
        _show_training(card, directory)
    except ParserError as error:
        print(error)
    except (EOFError, KeyboardInterrupt):
        print("Обучение отменено.")


def _compare_sentiment_menu() -> None:
    try:
        inputs = _read_training_inputs()
        if inputs is None:
            print("Сравнение отменено.")
            return
        reports, parsed, annotators = inputs
        while True:
            value = _read_value(
                f"Модели через запятую, пусто - все ({', '.join(COMPARED_MODELS)}), back - отмена: "
            )
            if value is None:
                print("Сравнение отменено.")
                return
            models = [
                name.strip().casefold() for name in value.split(",") if name.strip()
            ] or list(COMPARED_MODELS)
            unknown = [name for name in models if name not in sentiment_analyzers()]
            if not unknown:
                break
            print(
                f"Неизвестные модели: {', '.join(unknown)}. Доступны: {', '.join(sentiment_analyzers())}."
            )
        runs = 1
        if "xlmr-finetuned" in models:
            while True:
                value = _read_value(
                    "Прогонов дообучения с разными seed, пусто - 3, back - отмена: "
                )
                if value is None:
                    print("Сравнение отменено.")
                    return
                if not value:
                    runs = 3
                    break
                if value.isdigit() and int(value) > 0:
                    runs = int(value)
                    break
                print("Нужно положительное целое число.")
        data = _collect_training_data(reports, parsed, annotators)
        print("Обучаемые модели не сохраняются, сравнение идёт на тестовой части.")
        report, path = compare_sentiment_models(
            data,
            models,
            finetune_runs=runs,
            annotators=annotators,
            on_progress=print,
        )
        print(f"Тестовая часть: {report.test_size}. Macro F1 и 95% ДИ (бутстреп):")
        for model in report.models:
            spread = f" ± {model.macro_f1_std:.3f}" if len(model.runs) > 1 else ""
            groups = ", ".join(
                f"{group} {item.macro_f1_mean:.3f}"
                for group, item in model.groups.items()
            )
            print(
                f"  {model.model} ({model.coverage}): {model.macro_f1_mean:.3f}{spread}, "
                f"ДИ {model.ci_low:.3f}-{model.ci_high:.3f}; {groups}"
            )
        print(f"Отчёт: {path}")
        print(f"Таблица для записки: {path.with_suffix('.md')}")
    except ParserError as error:
        print(error)
    except (EOFError, KeyboardInterrupt):
        print("Сравнение отменено.")


def _import_labels_menu() -> None:
    try:
        while True:
            value = _read_value("Путь к размеченному CSV, back - отмена: ")
            if value is None:
                print("Импорт разметки отменён.")
                return
            if value:
                break
            print("Нужен путь к файлу с колонками comment_id и label.")
        annotator = _read_value(
            "Разметчик, если в файле нет колонки annotator (пусто - user), back - отмена: "
        )
        if annotator is None:
            print("Импорт разметки отменён.")
            return
        result = import_labels(Path(value), default_annotator=annotator or "user")
        print(
            f"Добавлено: {result.added}, обновлено: {result.updated}, без изменений: {result.unchanged}, "
            f"без метки: {result.empty}. Всего в хранилище: {result.entries}."
        )
        counts = label_counts(load_labels().values())
        for language in sorted({language for language, _ in counts}):
            parts = ", ".join(
                f"{label} {count}"
                for (group, label), count in sorted(counts.items())
                if group == language
            )
            print(f"  {language}: {parts}")
        print(f"Хранилище: {labels_path()}. Тексты в нём не хранятся.")
        print(
            "Файл с текстами после проверки можно удалить: метки уже сохранены по comment_id."
        )
    except ParserError as error:
        print(error)
    except (EOFError, KeyboardInterrupt):
        print("Импорт разметки отменён.")


def run_console(settings_path: Path = SETTINGS_PATH) -> None:
    with suppress(ImportError):
        importlib.import_module("readline")
    print("YouTube Analytics")
    print(f"Файл настроек: {settings_path}")
    print(
        "Команды: collect, collect-video, collect-videos, process-export, process-dataset, analyze-sentiment, evaluate-sentiment, export-labeling, import-labels, train-sentiment, compare-sentiment, cleanup, settings, public-names, help, exit"
    )
    try:
        try:
            settings = load_settings(settings_path)
            print(f"Папка результатов: {resolve_output_dir(settings.output_dir)}")
            _show_retention_status(settings.output_dir)
        except SettingsError as error:
            print(error)
            print("Файл не изменён. Откройте settings для восстановления настроек.")
        while True:
            command = input("> ").strip().casefold()
            if command == "exit":
                return
            if command == "help":
                _show_help()
            elif command == "settings":
                _settings_menu(settings_path)
            elif command == "public-names":
                _public_names_menu(settings_path)
            elif command == "collect":
                _collect_menu(settings_path)
            elif command == "collect-video":
                _collect_menu(settings_path, mode="video")
            elif command == "collect-videos":
                _collect_menu(settings_path, mode="videos")
            elif command == "cleanup":
                _cleanup_menu(settings_path)
            elif command == "process-export":
                _process_export_menu(settings_path)
            elif command == "process-dataset":
                _process_dataset_menu(settings_path)
            elif command == "analyze-sentiment":
                _analyze_sentiment_menu()
            elif command == "evaluate-sentiment":
                _evaluate_sentiment_menu()
            elif command == "export-labeling":
                _export_labeling_menu()
            elif command == "import-labels":
                _import_labels_menu()
            elif command == "train-sentiment":
                _train_sentiment_menu()
            elif command == "compare-sentiment":
                _compare_sentiment_menu()
            elif command:
                print(
                    "Неизвестная команда. Доступны: collect, collect-video, collect-videos, process-export, process-dataset, analyze-sentiment, evaluate-sentiment, export-labeling, import-labels, train-sentiment, compare-sentiment, cleanup, settings, public-names, help, exit."
                )
    except (EOFError, KeyboardInterrupt):
        return
