export type RunStatus = "running" | "completed" | "partial" | "failed" | "interrupted";
export type JobStatus = "running" | "completed" | "failed" | "cancelled";
export type SentimentLabel = "negative" | "neutral" | "positive";

export type SearchQuery = { query_id: string; language_hint: string; text: string };

export type RunSummary = {
  run_id: string;
  status: RunStatus;
  started_at: string;
  finished_at: string | null;
  queries: SearchQuery[];
  requested_videos: number;
  videos_processed: number;
  top_level_comments: number;
  replies: number;
  review_due_at: string;
  expired: boolean;
};

export type RunList = {
  runs: RunSummary[];
  issues: { run_id: string; message: string }[];
};

export type SentimentSummary = {
  analysis_id: string;
  current: boolean;
  model_id: string | null;
  status: RunStatus | null;
  started_at: string | null;
  analyzed_records: number | null;
  label_counts: Record<string, Partial<Record<SentimentLabel, number>>> | null;
};

export type PreprocessingSummary = {
  processing_id: string;
  current: boolean;
  status: RunStatus | null;
  started_at: string | null;
  output_records: number | null;
  sentiment_included: number | null;
  language_counts: Record<string, number> | null;
  analyses: SentimentSummary[];
};

export type Video = { video_id: string; title: string; published_at: string };

export type RunDetail = {
  summary: RunSummary;
  videos: Video[];
  preprocessing: PreprocessingSummary[];
};

export type Comment = {
  comment_id: string;
  video_id: string;
  parent_id: string | null;
  text: string;
  published_at: string;
};

export type Page<T> = { total: number; offset: number; limit: number; comments: T[] };

export type Job = {
  job_id: string;
  kind: "collect" | "preprocess" | "sentiment";
  description: string;
  requested_by: string;
  status: JobStatus;
  created_at: string;
  finished_at: string | null;
  cancel_requested: boolean;
  progress: Record<string, string | number>;
  result: Record<string, string | number>;
  error: string | null;
};

export type SettingsView = {
  settings: {
    public_names: string[];
    frequent_names_min_comments: number;
    frequent_names_min_videos: number;
  };
  api_key_configured: boolean;
  sentiment_models: string[];
  default_sentiment_model: string;
};

export type CollectRequest = {
  mode: "search" | "videos";
  ru?: string;
  en?: string;
  de?: string;
  videos?: string;
  preprocess: boolean;
  sentiment: boolean;
};

export type LabelCounts = {
  negative: number;
  neutral: number;
  positive: number;
  total: number;
  index: number | null;
};

export type SentimentOverview = {
  report: { analysis_id: string; model_id: string; status: RunStatus; started_at: string };
  overall: LabelCounts;
  by_language: Record<string, LabelCounts>;
  by_scope: Record<"video" | "reply" | "mention", LabelCounts>;
  by_video: { video_id: string; title: string | null; counts: LabelCounts }[];
  period: "day" | "week" | "month";
  timeline: { period_start: string; language: string; counts: LabelCounts }[];
};

export type LabeledComment = {
  comment_id: string;
  video_id: string;
  parent_id: string | null;
  published_at: string | null;
  language: string | null;
  scope: "video" | "reply" | "mention";
  label: SentimentLabel;
  confidence: number;
  text: string | null;
};
