import { useSyncExternalStore } from "react";

type InstallOutcome = { outcome: "accepted" | "dismissed" };
export type BeforeInstallPromptEvent = Event & {
  prompt: () => Promise<void>;
  userChoice: Promise<InstallOutcome>;
};

export type Platform = "ios" | "android" | "desktop";

type State = { deferred: BeforeInstallPromptEvent | null; installed: boolean };

const OFFERED_KEY = "yt-analytics-install-offered";
let state: State = { deferred: null, installed: false };
const listeners = new Set<() => void>();

function update(changes: Partial<State>) {
  state = { ...state, ...changes };
  for (const listener of listeners) listener();
}

export function captureInstallPrompt(target: Window = window) {
  target.addEventListener("beforeinstallprompt", (event) => {
    event.preventDefault();
    update({ deferred: event as BeforeInstallPromptEvent });
  });
  target.addEventListener("appinstalled", () => update({ deferred: null, installed: true }));
}

export function resetInstallState() {
  state = { deferred: null, installed: false };
}

export function isStandalone(target: Window = window): boolean {
  const navigatorStandalone = (target.navigator as Navigator & { standalone?: boolean }).standalone;
  return Boolean(target.matchMedia?.("(display-mode: standalone)").matches || navigatorStandalone);
}

export function detectPlatform(userAgent: string, touchPoints = 0): Platform {
  if (/iphone|ipad|ipod/i.test(userAgent) || (/macintosh/i.test(userAgent) && touchPoints > 1)) {
    return "ios";
  }
  if (/android/i.test(userAgent)) {
    return "android";
  }
  return "desktop";
}

export function shouldOfferInstall(): boolean {
  if (isStandalone()) return false;
  try {
    if (window.localStorage.getItem(OFFERED_KEY)) return false;
    window.localStorage.setItem(OFFERED_KEY, "1");
  } catch {
    return false;
  }
  return true;
}

const subscribe = (listener: () => void) => {
  listeners.add(listener);
  return () => listeners.delete(listener);
};

export function useInstall() {
  const current = useSyncExternalStore(subscribe, () => state);
  return {
    canPrompt: current.deferred !== null,
    installed: current.installed || isStandalone(),
    platform: detectPlatform(navigator.userAgent, navigator.maxTouchPoints),
    prompt: async () => {
      const deferred = current.deferred;
      if (!deferred) return "unavailable" as const;
      await deferred.prompt();
      const { outcome } = await deferred.userChoice;
      update({ deferred: null, installed: outcome === "accepted" || state.installed });
      return outcome;
    },
  };
}
