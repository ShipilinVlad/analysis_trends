# YouTube Analytics

Сбор публичных комментариев YouTube, предобработка текстов и анализ тональности на русском, английском и немецком. Веб-интерфейс устанавливается как приложение (PWA) на компьютер и телефон.

## Локальный запуск

Для сбора YouTube укажите `YOUTUBE_API_KEY` в `.env`. На Linux каталоги
`runtime/`, `data/` и `models/` должны быть доступны на запись пользователю
контейнера с UID 1000.

```bash
DOMAIN=localhost docker compose up -d --build --wait
docker compose exec api python -m youtube_analytics.api.accounts add local
docker compose cp web:/data/caddy/pki/authorities/local/root.crt /tmp/analysis-trends-caddy-root.crt
docker compose run --build --rm parser
```

Для доступа к `https://localhost` добавьте экспортированный корневой сертификат
локального Caddy в доверенное хранилище. [Инструкция Caddy](https://caddyserver.com/docs/running#local-https-with-docker)

`uv sync --locked` использует CPU. Для запуска Python на macOS нужны Apple
Silicon и macOS 14+. Для обучения на поддерживаемой системе с NVIDIA используйте
`uv run --locked --no-default-groups --group cu128 python -m youtube_analytics`.

### Тесты Python

```bash
docker compose -p analysis-trends-test --profile test up --build --exit-code-from test postgres-test test
```

Тестовый образ использует тот же CPU-слой и `uv.lock`, добавляя инструменты
тестирования и драйвер PostgreSQL. Compose поднимает временную базу, а тесты
адаптера VK сами применяют миграцию. Для фронтенда используйте
`cd web && npm ci && npm test`.

## Развёртывание на сервере

### Серверный запуск VK

Для сбора VK задайте в `.env` `VK_ACCESS_TOKEN`, `COMMENTS_POSTGRES_ADMIN_PASSWORD`
и `COMMENTS_POSTGRES_APP_PASSWORD`. Используйте разные пароли для мигратора и приложения.

```bash
docker compose -f compose.yaml -f compose.vk.yaml up -d --build --wait
```

Этот запуск поднимает выделенную PostgreSQL с постоянным томом. Сервис `vk-migrate` из образа
API применяет миграции один раз и записывает их контрольные суммы. API ждёт его
успешного завершения и при старте проверяет доступ к комментариям от своего
пользователя. Пароли в `.env` задаются при инициализации тома. При их смене
обновите и пароль соответствующей роли в PostgreSQL.
Используйте оба Compose-файла и при последующих обновлениях сервера с VK.

#### API для интерфейса VK

Сначала войдите через существующий `POST /api/auth/login`. Все запросы VK
используют ту же сессионную cookie и правила одного источника (same origin).

| Метод | Путь | Результат |
| --- | --- | --- |
| `POST` | `/api/jobs/collect/vk` | Принимает `{"owner_id": -123, "post_id": 456}` и возвращает `202` с `job_id` и `kind: "collect_vk"`. Для сообщества `owner_id` отрицательный. |
| `GET` | `/api/jobs/{job_id}` | Возвращает `running`, `completed`, `failed` или `cancelled` в `status`. |
| `POST` | `/api/jobs/{job_id}/cancel` | Запрашивает отмену. Вызов VK в работе может завершиться записью текущей страницы. |
| `GET` | `/api/vk/posts/{owner_id}/{post_id}/comments?offset=0&limit=50` | Возвращает `comments` и `next_offset`. Следующей страницы нет при `next_offset: null`. Максимальный `limit` равен 100. |

В `progress` у задачи есть `pages_processed`, `received_items`, `saved_comments`
и `duplicate_ids`. `saved_comments` считает только новые строки, подтверждённые
PostgreSQL. Повторный запуск оставляет первоначальный текст с тем же ID.
`completed` с `result.stop_reason: "exhausted"` означает, что прочитаны все
страницы. При сбое или сдвиге страницы задача получает `failed`, а ранее
зафиксированные комментарии доступны через GET. `result.error_reason` содержит
машиночитаемую причину, а `error` — сообщение для интерфейса. Запуск возвращает
`409`, если занята очередь задач или не задана серверная конфигурация VK.

Сбор читает комментарии верхнего уровня. Эндпоинт комментариев отдаёт накопленные
записи поста в порядке даты и ID. Для последовательной постраничной выдачи
запрашивайте их после завершения сбора.

Статус задачи хранится в памяти API. После перезапуска API или вытеснения задачи
из истории её `job_id` возвращает `404`. Записанные комментарии доступны по ID
поста. Машиночитаемый контракт запросов доступен через `/api/openapi.json`.

### Что работает на сервере

- `web` - Caddy: раздаёт интерфейс, проксирует `/api/*`, сам получает и продлевает HTTPS-сертификат. Наружу открыты только порты 80 и 443.
- `api` - FastAPI. Наружу не открыт, доступен только для Caddy.
- `parser` - консоль для администрирования, запускается по требованию.

Данные лежат на сервере в папках проекта: `runtime/` (настройки, пользователи, секрет сессий), `data/` (сборы), `models/` (веса моделей).

### Требования

- VPS с Linux, 4 ГБ памяти и больше (модели тональности работают на процессоре), 20 ГБ диска.
- Docker с Compose.
- Домен, A-запись которого указывает на IP сервера.
- Открытые порты 80 и 443, SSH - только по ключам.

### Первый запуск

```bash
git clone <адрес репозитория> youtube_analytics
cd youtube_analytics
cp .env.example .env
nano .env                       # YOUTUBE_API_KEY и DOMAIN
sudo chown -R 1000:1000 runtime data models
docker compose up -d --build
docker compose ps               # api и web в состоянии running, api - healthy
```

Через минуту сайт открывается по `https://<домен>`. Сертификат Caddy получает сам при первом обращении.

### Учётные записи команды

Регистрации нет, пользователей добавляет администратор по SSH:

```bash
docker compose exec api python -m youtube_analytics.api.accounts add ivan      # пароль спросит дважды
docker compose exec api python -m youtube_analytics.api.accounts list
docker compose exec api python -m youtube_analytics.api.accounts passwd ivan   # старые входы перестают действовать
docker compose exec api python -m youtube_analytics.api.accounts remove ivan
```

Пароль - от 10 символов. После первого входа на устройстве откроется страница «Установить приложение».

### Обновление

```bash
git pull
docker compose up -d --build
```

Установленные приложения обновятся сами при следующем открытии.

### Модели тональности

Готовые модели (`xlmr-twitter`, `bge-m3`) сервер скачивает сам в `models/` при первом анализе.

Дообученные модели в git не хранятся (дообученная xlmr весит около 1.1 ГБ). Их обучают локально на видеокарте командой `train-sentiment` и переносят на сервер:

```bash
uv run python -m youtube_analytics.model_transfer deploy@<сервер>:/путь/к/youtube_analytics
uv run python -m youtube_analytics.model_transfer deploy@<сервер>:/путь/к/youtube_analytics --model xlmr-finetuned
uv run python -m youtube_analytics.model_transfer deploy@<сервер>:/путь/к/youtube_analytics --id xlmr_20261202T100614Z_5362f938
```

- По умолчанию переносятся последние `xlmr-finetuned` и `embeddings-logreg`.
- Нужен вход на сервер по SSH-ключу и права на запись в `models/sentiment/`. На сервере используются только `tar` и `sha256sum`.
- Модель сначала копируется во временную папку, затем каждый файл сверяется по SHA-256 и только после этого папка становится рабочей. Испорченная или недокопированная модель на сервере не появится.
- Если модель уже есть на сервере, она только сверяется. Если файлы отличаются, перенос остановится с ошибкой.
- Сервер сам переключается на новую модель при следующем анализе, перезапуск не нужен. Порядок выбора по умолчанию: `xlmr-finetuned`, затем `embeddings-logreg`, затем готовая `xlmr-twitter`.

### Публичные имена

При предобработке имена людей заменяются на `[PERSON]`. Персонажи, известные люди и бренды остаются в тексте, если имя:

- есть в названии одного из видео сбора (при сборе по ID видео названия запрашиваются через `videos.list`: 1 единица квоты на 50 видео);
- есть в ручном списке;
- встречается не меньше чем в N разных комментариях под M видео (по умолчанию от 3 комментариев под 1 видео, повторы одного текста считаются один раз).

Список и пороги правятся на странице «Имена» в интерфейсе или командой `public-names` в консоли и хранятся в `runtime/settings.json`. Падежи учитываются, настройки действуют для следующих предобработок.

### Консоль на сервере

```bash
docker compose run --rm parser
```

### Резервная копия и срок хранения

- Копировать нужно `runtime/` (пользователи и настройки). Дообученные модели есть на компьютере, где их обучали, и переносятся заново командой выше.
- Данные YouTube в `data/exports/` нужно обновлять или удалять в течение 30 дней: в интерфейсе у сборов с близким сроком появляется предупреждение, удаление - командой `cleanup` в консоли.

### Если что-то не работает

```bash
docker compose logs -f web     # сертификат, домен, порты
docker compose logs -f api     # ошибки приложения
```

- Сертификат не выдаётся: проверьте A-запись домена и что порты 80 и 443 открыты в файрволе.
- «Нужен вход» сразу после входа: сайт открыт не по HTTPS, cookie входа передаётся только по защищённому соединению.
