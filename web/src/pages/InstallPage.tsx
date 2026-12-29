import { useState } from "react";
import { Link } from "react-router";

import { Button, Card } from "../components/ui";
import { useInstall } from "../install";

function Steps({ items }: { items: string[] }) {
  return (
    <ol className="list-decimal space-y-1 pl-5 text-sm">
      {items.map((item) => (
        <li key={item}>{item}</li>
      ))}
    </ol>
  );
}

export function InstallPage() {
  const install = useInstall();
  const [dismissed, setDismissed] = useState(false);
  return (
    <div className="mx-auto max-w-xl space-y-4">
      <div className="flex items-center gap-3">
        <img src="/pwa-192.png" alt="" className="h-14 w-14 rounded-2xl" />
        <div>
          <h1 className="text-xl font-semibold">Установить приложение</h1>
          <p className="text-sm text-slate-500">Иконка на рабочем столе или экране телефона, отдельное окно, обновляется само.</p>
        </div>
      </div>
      <Card>
        {install.installed ? (
          <p className="text-sm">Приложение уже установлено. Его можно открывать с иконки.</p>
        ) : install.canPrompt ? (
          <div className="space-y-3">
            <p className="text-sm">Браузер готов установить приложение.</p>
            <Button
              variant="primary"
              onClick={async () => {
                const outcome = await install.prompt();
                if (outcome === "dismissed") setDismissed(true);
              }}
            >
              Установить приложение
            </Button>
            {dismissed && <p className="text-sm text-slate-500">Установка отменена. Можно вернуться к ней позже.</p>}
          </div>
        ) : install.platform === "ios" ? (
          <div className="space-y-2">
            <p className="text-sm font-medium">iPhone и iPad (Safari)</p>
            <Steps
              items={[
                "Откройте этот адрес в Safari.",
                "Нажмите «Поделиться» - квадрат со стрелкой вверх.",
                "Выберите «На экран Домой» и нажмите «Добавить».",
              ]}
            />
          </div>
        ) : install.platform === "android" ? (
          <div className="space-y-2">
            <p className="text-sm font-medium">Android (Chrome)</p>
            <Steps items={["Откройте меню браузера ⋮.", "Выберите «Установить приложение» или «Добавить на главный экран»."]} />
          </div>
        ) : (
          <div className="space-y-2">
            <p className="text-sm font-medium">Компьютер (Chrome, Edge, Яндекс Браузер)</p>
            <Steps
              items={[
                "Нажмите значок установки справа в адресной строке или откройте меню браузера.",
                "Выберите «Установить YouTube Analytics».",
              ]}
            />
            <p className="text-xs text-slate-500">Firefox и Safari на компьютере не устанавливают такие приложения - пользуйтесь сайтом в браузере.</p>
          </div>
        )}
      </Card>
      <p className="text-xs text-slate-500">
        Приложение работает только при подключении к серверу: данные сборов и тексты комментариев на устройстве не сохраняются.
      </p>
      <Link to="/" className="inline-block text-sm text-sky-700 hover:underline dark:text-sky-400">
        Продолжить в браузере →
      </Link>
    </div>
  );
}
