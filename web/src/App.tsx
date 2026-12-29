import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { Suspense, lazy, useState } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router";

import { RequireAuth } from "./auth";
import { Layout } from "./components/Layout";
import { InstallPage } from "./pages/InstallPage";
import { NewRunPage } from "./pages/NewRunPage";
import { PublicNamesPage } from "./pages/PublicNamesPage";
import { RunPage } from "./pages/RunPage";
import { RunsPage } from "./pages/RunsPage";
import { LoginPage } from "./pages/LoginPage";

const SentimentPage = lazy(() =>
  import("./pages/SentimentPage").then((module) => ({ default: module.SentimentPage })),
);

export function createQueryClient() {
  return new QueryClient({
    defaultOptions: {
      queries: { refetchOnWindowFocus: true, retry: 1 },
    },
  });
}

export function AppRoutes() {
  return (
    <Routes>
      <Route path="/login" element={<LoginPage />} />
      <Route
        element={
          <RequireAuth>
            <Layout />
          </RequireAuth>
        }
      >
        <Route index element={<RunsPage />} />
        <Route path="new" element={<NewRunPage />} />
        <Route path="names" element={<PublicNamesPage />} />
        <Route path="install" element={<InstallPage />} />
        <Route path="runs/:runId" element={<RunPage />} />
        <Route
          path="runs/:runId/sentiment/:analysisId"
          element={
            <Suspense fallback={<p className="py-8 text-center text-slate-500">Загрузка…</p>}>
              <SentimentPage />
            </Suspense>
          }
        />
      </Route>
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  );
}

export function App({ client }: { client?: QueryClient }) {
  const [queryClient] = useState(() => client ?? createQueryClient());
  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <AppRoutes />
      </BrowserRouter>
    </QueryClientProvider>
  );
}
