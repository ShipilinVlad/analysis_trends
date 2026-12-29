import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef } from "react";

import { api, postJson } from "./api";
import type {
  CollectRequest,
  LabeledComment,
  SentimentOverview,
  Comment,
  Job,
  Page,
  RunDetail,
  RunList,
  SettingsView,
} from "./types";

export const useRuns = () =>
  useQuery({ queryKey: ["runs"], queryFn: () => api<RunList>("/runs") });

export const useRun = (runId: string) =>
  useQuery({
    queryKey: ["runs", runId],
    queryFn: () => api<RunDetail>(`/runs/${encodeURIComponent(runId)}`),
  });

export type CommentFilter = {
  offset: number;
  limit: number;
  search: string;
  videoId: string;
  replies: "" | "true" | "false";
};

export const useComments = (runId: string, filter: CommentFilter) =>
  useQuery({
    queryKey: ["runs", runId, "comments", filter],
    queryFn: () => {
      const params = new URLSearchParams({
        offset: String(filter.offset),
        limit: String(filter.limit),
      });
      if (filter.search) params.set("search", filter.search);
      if (filter.videoId) params.set("video_id", filter.videoId);
      if (filter.replies) params.set("replies", filter.replies);
      return api<Page<Comment>>(`/runs/${encodeURIComponent(runId)}/comments?${params}`);
    },
    placeholderData: keepPreviousData,
  });

export const useSettings = () =>
  useQuery({ queryKey: ["settings"], queryFn: () => api<SettingsView>("/settings") });

export type PublicNamesUpdate = {
  names: string[];
  frequent_names_min_comments: number;
  frequent_names_min_videos: number;
};

export function useSavePublicNames() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (payload: PublicNamesUpdate) =>
      api<SettingsView>("/settings/public-names", {
        method: "PUT",
        body: JSON.stringify(payload),
      }),
    onSuccess: (view) => client.setQueryData(["settings"], view),
  });
}

export const useJobs = () =>
  useQuery({
    queryKey: ["jobs"],
    queryFn: () => api<Job[]>("/jobs"),
    refetchInterval: (query) =>
      query.state.data?.some((job) => job.status === "running") ? 1500 : 10_000,
  });

function useJobMutation<T>(path: string) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (payload: T) => postJson<Job>(path, payload),
    onSuccess: () => client.invalidateQueries({ queryKey: ["jobs"] }),
  });
}

export const useStartCollection = () => useJobMutation<CollectRequest>("/jobs/collect");
export const useStartPreprocess = () => useJobMutation<{ run_id: string }>("/jobs/preprocess");
export const useStartSentiment = () =>
  useJobMutation<{ run_id: string; processing_id?: string; model?: string }>(
    "/jobs/sentiment",
  );

export function useCancelJob() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (jobId: string) =>
      postJson<Job>(`/jobs/${encodeURIComponent(jobId)}/cancel`, {}),
    onSuccess: () => client.invalidateQueries({ queryKey: ["jobs"] }),
  });
}

export function useRefreshOnJobFinish() {
  const client = useQueryClient();
  const jobs = useJobs();
  const running = useRef<Set<string>>(new Set());
  useEffect(() => {
    if (!jobs.data) return;
    const now = new Set(jobs.data.filter((job) => job.status === "running").map((job) => job.job_id));
    const finished = [...running.current].some((id) => !now.has(id));
    running.current = now;
    if (finished) {
      void client.invalidateQueries({ queryKey: ["runs"] });
    }
  }, [jobs.data, client]);
  return jobs;
}

export const useSentiment = (runId: string, analysisId: string, period: SentimentOverview["period"]) =>
  useQuery({
    queryKey: ["runs", runId, "sentiment", analysisId, period],
    queryFn: () =>
      api<SentimentOverview>(
        `/runs/${encodeURIComponent(runId)}/sentiment/${encodeURIComponent(analysisId)}?period=${period}`,
      ),
    placeholderData: keepPreviousData,
  });

export type LabeledFilter = { offset: number; label: string; language: string; videoId: string };

export const useLabeledComments = (runId: string, analysisId: string, filter: LabeledFilter) =>
  useQuery({
    queryKey: ["runs", runId, "sentiment", analysisId, "comments", filter],
    queryFn: () => {
      const params = new URLSearchParams({ offset: String(filter.offset), limit: "20" });
      if (filter.label) params.set("label", filter.label);
      if (filter.language) params.set("language", filter.language);
      if (filter.videoId) params.set("video_id", filter.videoId);
      return api<Page<LabeledComment>>(
        `/runs/${encodeURIComponent(runId)}/sentiment/${encodeURIComponent(analysisId)}/comments?${params}`,
      );
    },
    placeholderData: keepPreviousData,
  });
