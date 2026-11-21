export interface DecisionSummary {
  prob_fake: number;
  prob_real: number;
  confidence: number;
  uncertainty_entropy: number;
  mc_std: number;
  abstained: boolean;
  verdict: string;
  temperature: number;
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
        epochs_completed: number;
        temperature: number;
        test_metrics?: {
          accuracy: number;
          precision: number;
          recall: number;
          f1: number;
          roc_auc: number | null;
          ece: number;
        };
      }
    >;
  } | null;
  robustness: Record<
    string,
    {
      description: string;
      accuracy: number;
      precision: number;
      recall: number;
      f1: number;
      roc_auc: number | null;
      ece: number;
      auc_drop_vs_clean: number | null;
      selective_coverage: number;
      selective_accuracy: number | null;
    }
  > | null;
  optimization: {
    device: string;
    clip_duration_sec: number;
    video_frames_per_clip: number;
    pytorch_fp32: {
      model_size_mb: number | null;
      latency: { mean_ms: number; p50_ms: number; p95_ms: number; throughput_clips_per_sec: number };
      test_metrics?: { accuracy: number; f1: number; roc_auc: number | null } | null;
    };
    onnx_fp32: {
      model_size_mb: number | null;
      latency: { mean_ms: number; p50_ms: number; p95_ms: number; throughput_clips_per_sec: number };
      consistency_vs_pytorch?: Record<string, number> | null;
      test_metrics?: { accuracy: number; f1: number; roc_auc: number | null } | null;
    };
    onnx_int8: {
      supported: boolean;
      model_size_mb: number | null;
      latency?: { mean_ms: number; p50_ms: number; p95_ms: number; throughput_clips_per_sec: number } | null;
      consistency_vs_pytorch?: Record<string, number> | null;
      test_metrics?: { accuracy: number; f1: number; roc_auc: number | null } | null;
    };
  } | null;
  dataset_report: Record<string, unknown> | null;
}
