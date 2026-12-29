import { NavLink, Outlet } from "react-router";

import { useCurrentUser, useLogout } from "../auth";
import { isStandalone } from "../install";
import { useRefreshOnJobFinish } from "../queries";
import { JobCard } from "./JobCard";

const linkClass = ({ isActive }: { isActive: boolean }) =>
  `whitespace-nowrap rounded-lg px-2.5 py-1.5 text-sm font-medium sm:px-3 ${
    isActive ? "bg-slate-200 dark:bg-slate-800" : "hover:bg-slate-100 dark:hover:bg-slate-800"
  }`;

export function Layout() {
  const { data } = useCurrentUser();
  const logout = useLogout();
  const jobs = useRefreshOnJobFinish();
  const active = jobs.data?.find((job) => job.status === "running");
  return (
    <div className="min-h-dvh">
      <header className="sticky top-0 z-10 border-b border-slate-200 bg-white/90 backdrop-blur dark:border-slate-800 dark:bg-slate-900/90">
        <div className="mx-auto flex max-w-5xl items-center justify-between gap-2 px-4 py-2">
          <nav className="flex min-w-0 items-center gap-0.5 overflow-x-auto [scrollbar-width:none] sm:gap-1">
            <img src="/icon.svg" alt="YouTube Analytics" className="mr-1 h-7 w-7 shrink-0 rounded-lg sm:hidden" />
            <span className="mr-2 hidden font-semibold sm:inline">YouTube Analytics</span>
            <NavLink to="/" end className={linkClass}>
              Сборы
            </NavLink>
            <NavLink to="/new" className={linkClass}>
              <span className="sm:hidden">Новый</span>
              <span className="hidden sm:inline">Новый сбор</span>
            </NavLink>
            <NavLink to="/names" className={linkClass}>
              Имена
            </NavLink>
            {!isStandalone() && (
              <NavLink to="/install" className={linkClass}>
                Установить
              </NavLink>
            )}
          </nav>
          <div className="flex shrink-0 items-center gap-3 text-sm">
            <span className="hidden text-slate-500 sm:inline">{data?.username}</span>
            <button
              type="button"
              onClick={() => logout.mutate()}
              className="rounded-lg px-3 py-1.5 ring-1 ring-slate-300 hover:bg-slate-100 dark:ring-slate-700 dark:hover:bg-slate-800"
            >
              Выйти
            </button>
          </div>
        </div>
      </header>
      <main className="mx-auto max-w-5xl space-y-4 p-4">
        {active && <JobCard job={active} />}
        <Outlet />
      </main>
    </div>
  );
}
