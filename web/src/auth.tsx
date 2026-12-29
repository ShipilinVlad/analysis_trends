import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import type { ReactNode } from "react";
import { Navigate, useLocation } from "react-router";

import { ApiError, api, postJson } from "./api";

export type CurrentUser = { username: string };

const ME = ["auth", "me"] as const;

export function useCurrentUser() {
  return useQuery({
    queryKey: ME,
    queryFn: async () => {
      try {
        return await api<CurrentUser>("/auth/me");
      } catch (error) {
        if (error instanceof ApiError && error.status === 401) {
          return null;
        }
        throw error;
      }
    },
    staleTime: 60_000,
    retry: false,
  });
}

export function useLogin() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (credentials: { username: string; password: string }) =>
      postJson<CurrentUser>("/auth/login", credentials),
    onSuccess: (user) => {
      client.removeQueries({ predicate: (query) => query.queryKey[0] !== "auth" });
      client.setQueryData(ME, user);
    },
  });
}

export function useLogout() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: () => postJson<void>("/auth/logout", {}),
    onSettled: () => {
      client.removeQueries({ predicate: (query) => query.queryKey[0] !== "auth" });
      client.setQueryData(ME, null);
    },
  });
}

export function RequireAuth({ children }: { children: ReactNode }) {
  const { data, isPending, isError, error } = useCurrentUser();
  const location = useLocation();
  if (isPending) {
    return <p className="p-6 text-center text-slate-500">Загрузка…</p>;
  }
  if (isError) {
    return (
      <p className="p-6 text-center text-red-600" role="alert">
        {error.message}
      </p>
    );
  }
  if (data === null) {
    return <Navigate to="/login" replace state={{ from: location.pathname }} />;
  }
  return children;
}
