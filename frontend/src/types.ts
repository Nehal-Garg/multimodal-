export interface DecisionSummary {
  prob_fake: number;
  prob_real: number;
  confidence: number;
  uncertainty_entropy: number;
  mc_std: number;
  abstained: boolean;
  verdict: string;
  temperature: number;
  decision_threshold?: number;
  abstention_threshold: number;
}

export interface GradCamFrame {
  frame_index: number;
  fake_prob: number;
  attention_weight: number;
  cam_energy: number;
  overlay_b64: string;
  original_b64: string;
}

export interface AudioXai {
  audio_logit: number;
  audio_prob_fake: number;
  time_attention_weights: number[];
  time_occlusion_deltas: number[];
  freq_band_attribution: {
    band: string;
    delta_logit: number;
    abs_importance: number;
  }[];
  spectrogram_b64: string;
  mfcc_b64: string;
  attribution_plot_b64: string;
  explanation_note: string;
}

export interface VideoXai {
  video_logit: number;
  target_class_explained: string;
  frame_fake_probs: number[];
  frame_attention_weights: number[];
  gradcam_frames: GradCamFrame[];
  explanation_note: string;
}

export interface PredictionResponse {
  request_mode: string;
  runtime_used: string;
  trained_checkpoint_loaded: boolean;
  warning?: string | null;
  processing_time_ms: number;
  media_metadata: Record<string, unknown>;
  fused_prediction: DecisionSummary;
  audio_prediction?: DecisionSummary | null;
  video_prediction?: DecisionSummary | null;
  modality_contribution: {
    audio_weight: number;
    video_weight: number;
    audio_reliability?: number;
    video_reliability?: number;
    mode: string;
  };
  reliability_summary: {
    agreement_note: string;
    calibrated_temperature: number;
    epistemic_uncertainty_mc_std: number;
    predictive_entropy_bits: number;
    abstained: boolean;
  };
  audio_xai?: AudioXai | null;
  video_xai?: VideoXai | null;
  cross_attention_b64?: string | null;
}

export interface ModelInfoResponse {
  project_title: string;
  architecture: Record<string, string>;
  checkpoints: {
    files: string[];
    active_multimodal: Record<string, unknown>;
    onnx_runtime_loaded: boolean;
  };
  calibration_temperature: number;
  abstention_threshold: number;
  trained_checkpoint_loaded: boolean;
  warning?: string | null;
}

export interface HealthResponse {
  status: string;
  device: string;
  trained_checkpoint_loaded: boolean;
  onnx_runtime_available: boolean;
  available_checkpoints: string[];
}

export interface MetricBlock {
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  roc_auc: number | null;
  ece: number;
  brier_score?: number;
}

export interface RobustnessCondition {
  description: string;
  num_samples?: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  roc_auc: number | null;
  ece: number;
  brier_score?: number;
  auc_drop_vs_clean: number | null;
  selective_coverage: number;
  selective_accuracy: number | null;
  mean_audio_weight?: number | null;
  mean_video_weight?: number | null;
}

export interface LatencyStats {
  mean_ms: number;
  median_ms?: number;
  std_ms?: number;
  p50_ms: number;
  p95_ms: number;
  throughput_clips_per_sec: number;
  num_runs?: number;
}

export interface ExperimentArtifacts {
  ablation: {
    seed: number;
    dataset_splits: Record<string, unknown>;
    models: Record<
      string,
      {
        num_parameters: number;
        checkpoint_size_mb: number;
        training_time_sec: number;
        best_epoch?: number;
        temperature: number;
        val_metrics?: MetricBlock;
        test_metrics?: MetricBlock;
        calibration_test?: {
          test_ece_before: number;
          test_ece_after: number;
          test_brier_before: number;
          test_brier_after: number;
        };
        test_modality_weights?: {
          audio_mean: number;
          audio_std: number;
          video_mean: number;
          video_std: number;
        } | null;
        missing_modality_test_metrics?: {
          audio_only_missing_video: MetricBlock;
          video_only_missing_audio: MetricBlock;
        } | null;
      }
    >;
  } | null;
  robustness: {
    methodology?: string;
    primary_model?: string;
    conditions?: Record<string, RobustnessCondition>;
    comparison?: Record<string, Record<string, RobustnessCondition>>;
  } | Record<string, RobustnessCondition> | null;
  optimization: {
    device: string;
    batch_size?: number;
    warmup_runs?: number;
    timed_runs?: number;
    clip_duration_sec: number;
    video_frames_per_clip: number;
    benchmarked_model?: string;
    methodology_note?: string;
    preprocessing_latency?: {
      sample_file: string;
      audio_preprocess: LatencyStats;
      video_preprocess_yunet: LatencyStats;
      total_preprocess: LatencyStats;
    } | null;
    end_to_end_latency?: {
      pytorch_fp32_no_xai_ms: number;
      onnx_fp32_no_xai_ms: number;
      pytorch_fp32_full_xai_ms: number | null;
    } | null;
    pytorch_fp32: {
      model_size_mb: number | null;
      latency: LatencyStats;
      test_metrics?: MetricBlock | null;
    };
    onnx_fp32: {
      model_size_mb: number | null;
      latency: LatencyStats;
      consistency_vs_pytorch?: Record<string, number> | null;
      test_metrics?: MetricBlock | null;
    };
    onnx_int8: {
      supported: boolean;
      backend?: string | null;
      model_size_mb: number | null;
      latency?: LatencyStats | null;
      consistency_vs_pytorch?: Record<string, number> | null;
      test_metrics?: MetricBlock | null;
    };
  } | null;
  dataset_report: Record<string, unknown> | null;
}
