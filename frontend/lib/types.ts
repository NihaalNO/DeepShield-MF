// What backend/app.py streams from POST /predict (deepshield/serving.py) and stores in public.analyses.
export interface Segment {
  start_s: number;
  end_s: number;
  face_rate: number;
  middle: boolean;
  score: number | null;
  window_probs: number[] | null;
  p_calibrated?: number | null;
}

export interface Verdict {
  stage: 'done';
  model_kind?: 'finetuned';
  rule?: 'middle' | 'mean' | 'max';
  middle?: number;
  face_rate?: number;
  mode: 'video' | 'image';
  label: 'fake' | 'real';
  score: number;
  threshold: number;
  p_calibrated: number | null;
  window_probs: number[];
  windows_fake: number;
  frames_analyzed: number;
  explain_id: string;
  thumbs?: string[];
  segments?: Segment[];
  decider?: number;
  segments_scored?: number;
  segment_seconds?: [number, number];
  video_seconds?: number;
}

export interface Heatmaps {
  verdict: 'fake' | 'real';
  segment_score: number;
  frames: { overlay: string; image: string; heat_mean: number; heat_max: number }[];
}

export interface AnalysisRow {
  id: number;
  file_name: string;
  media: 'video' | 'image';
  label: 'fake' | 'real';
  score: number;
  p_calibrated: number | null;
  threshold: number;
  segments_scored: number;
  segments_total: number;
  video_seconds: number | null;
  other_segment_flag: boolean;
  created_at: string;
}

export interface Health {
  model_loaded: boolean;
  model_error: string | null;
  serve_model: 'finetuned' | 'vit';
  device: string;
  threshold: number | null;
  require_auth?: boolean;
}

/** The ViT frame model's stream (SERVE_MODEL=vit): running counts, one event per sampled frame. */
export interface VitResult {
  model_kind: 'vit';
  mode: 'video' | 'image';
  total_frames: number;
  fake_count: number;
  real_count: number;
  fake_percentage: number;
  real_percentage: number;
  timeline: [number, number][];
}
