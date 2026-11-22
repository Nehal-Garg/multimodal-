import React, { useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  AudioLines,
  BarChart3,
  Cpu,
  Download,
  Eye,
  Film,
  Layers,
  ShieldAlert,
  ShieldCheck,
  Upload,
} from "lucide-react";
import {
  ExperimentArtifacts,
  HealthResponse,
  ModelInfoResponse,
  PredictionResponse,
  RobustnessCondition,
} from "./types";

type TabId = "inference" | "ablation" | "robustness" | "architecture";
type UploadMode = "multimodal" | "audio" | "video";

function fmtPct(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "N/A";
  return `${(v * 100).toFixed(1)}%`;
}

function fmtNum(v: number | null | undefined, digits = 4): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "N/A";
  return v.toFixed(digits);
}

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>("inference");
  const [uploadMode, setUploadMode] = useState<UploadMode>("multimodal");
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [audioFile, setAudioFile] = useState<File | null>(null);
  const [includeXai, setIncludeXai] = useState<boolean>(true);
  const [runtime, setRuntime] = useState<"pytorch" | "onnx">("pytorch");

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null);
  const [experiments, setExperiments] = useState<ExperimentArtifacts | null>(null);

  const [loading, setLoading] = useState<boolean>(false);
  const [statusMsg, setStatusMsg] = useState<string>("");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResponse | null>(null);

  const videoPreviewUrl = useMemo(
    () => (videoFile ? URL.createObjectURL(videoFile) : null),
    [videoFile]
  );
  const audioPreviewUrl = useMemo(
    () => (audioFile ? URL.createObjectURL(audioFile) : null),
    [audioFile]
  );

  useEffect(() => {
    return () => {
      if (videoPreviewUrl) URL.revokeObjectURL(videoPreviewUrl);
      if (audioPreviewUrl) URL.revokeObjectURL(audioPreviewUrl);
    };
  }, [videoPreviewUrl, audioPreviewUrl]);

  useEffect(() => {
    const loadSystem = async () => {
      try {
        const [hRes, mRes, eRes] = await Promise.all([
          fetch("/api/health"),
          fetch("/api/model-info"),
          fetch("/api/experiments"),
        ]);
        if (hRes.ok) setHealth(await hRes.json());
        if (mRes.ok) setModelInfo(await mRes.json());
        if (eRes.ok) setExperiments(await eRes.json());
      } catch {
        setErrorMsg("Backend API unreachable at /api. Start FastAPI with python -m uvicorn backend.main:app --port 8000.");
      }
    };
    loadSystem();
  }, []);

  const handleAnalyze = async () => {
    setErrorMsg(null);
    setResult(null);

    if (uploadMode === "audio" && !audioFile) {
      setErrorMsg("Please select an audio file (.wav, .mp3, .flac, .m4a).");
      return;
    }
    if (uploadMode === "video" && !videoFile) {
      setErrorMsg("Please select a video file (.mp4, .avi, .mov, .mkv, .webm).");
      return;
    }
    if (uploadMode === "multimodal" && !videoFile && !audioFile) {
      setErrorMsg("Please select a combined audio-video file (.mp4) or paired video + audio files.");
      return;
    }

    setLoading(true);
    setStatusMsg("Uploading media and running preprocessing + neural inference + XAI...");
    try {
      const form = new FormData();
      let endpoint = "/api/predict/multimodal";

      if (uploadMode === "audio") {
        endpoint = "/api/predict/audio";
        form.append("file", audioFile!);
        form.append("include_xai", String(includeXai));
      } else if (uploadMode === "video") {
        endpoint = "/api/predict/video";
        form.append("file", videoFile!);
        form.append("include_xai", String(includeXai));
      } else {
        endpoint = "/api/predict/multimodal";
        if (videoFile) form.append("video_file", videoFile);
        if (audioFile) form.append("audio_file", audioFile);
        form.append("include_xai", String(includeXai));
        form.append("runtime", runtime);
      }

      const resp = await fetch(endpoint, { method: "POST", body: form });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.detail || `HTTP ${resp.status}`);
      }
      setResult(data as PredictionResponse);
      const prepMs = data.media_metadata?.preprocess_ms;
      const infMs = data.media_metadata?.model_and_xai_ms;
      setStatusMsg(
        prepMs !== undefined && infMs !== undefined
          ? `Completed in ${data.processing_time_ms} ms (Preprocess: ${prepMs} ms · Model+XAI: ${infMs} ms)`
          : `Completed in ${data.processing_time_ms} ms`
      );
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Inference request failed.");
      setStatusMsg("");
    } finally {
      setLoading(false);
    }
  };

  const downloadReport = (format: "json" | "md") => {
    if (!result) return;
    let content: string;
    let mime: string;
    let ext: string;

    if (format === "json") {
      content = JSON.stringify(result, null, 2);
      mime = "application/json";
      ext = "json";
    } else {
      const fp = result.fused_prediction;
      content = [
        "# Multi-Modal Deepfake Detection — Forensic Report",
        "",
        `- **Mode:** ${result.request_mode}`,
        `- **Runtime:** ${result.runtime_used}`,
        `- **Total Latency:** ${result.processing_time_ms} ms (Preprocess: ${result.media_metadata?.preprocess_ms ?? "N/A"} ms, Model+XAI: ${result.media_metadata?.model_and_xai_ms ?? "N/A"} ms)`,
        `- **Trained Checkpoint Loaded:** ${result.trained_checkpoint_loaded}`,
        "",
        "## Verdict (Validation-Calibrated Temperature Scaling)",
        `- **Final Verdict:** ${fp.verdict}`,
        `- **Calibrated P(Fake):** ${fmtPct(fp.prob_fake)} (T=${fp.temperature.toFixed(3)})`,
        `- **Confidence:** ${fmtPct(fp.confidence)}`,
        `- **Predictive Entropy:** ${fmtNum(fp.uncertainty_entropy)} bits`,
        `- **MC-Dropout Epistemic Std:** ${fmtNum(fp.mc_std)}`,
        "",
        "## Modality Breakdown",
        `- **Audio Branch:** ${result.audio_prediction ? `${result.audio_prediction.verdict} (P(fake)=${fmtPct(result.audio_prediction.prob_fake)}, T=${result.audio_prediction.temperature.toFixed(3)})` : "Unavailable / Not provided"}`,
        `- **Video Branch:** ${result.video_prediction ? `${result.video_prediction.verdict} (P(fake)=${fmtPct(result.video_prediction.prob_fake)}, T=${result.video_prediction.temperature.toFixed(3)})` : "Unavailable / Not provided"}`,
        `- **Fusion Weights:** Audio=${fmtPct(result.modality_contribution.audio_weight)}, Video=${fmtPct(result.modality_contribution.video_weight)}`,
        `- **Reliability Note:** ${result.reliability_summary.agreement_note}`,
        result.warning ? `\n> **Warning:** ${result.warning}` : "",
      ].join("\n");
      mime = "text/markdown";
      ext = "md";
    }

    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `deepfake_report_${Date.now()}.${ext}`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const verdictClass = result
    ? result.fused_prediction.abstained
      ? "UNCERTAIN"
      : result.fused_prediction.verdict === "FAKE"
      ? "FAKE"
      : "REAL"
    : "";

  // Support both v1 flat robustness JSON and v2 structured robustness JSON
  const robConditions: Record<string, RobustnessCondition> | null = useMemo(() => {
    if (!experiments?.robustness) return null;
    const r = experiments.robustness as Record<string, unknown>;
    if (r.conditions && typeof r.conditions === "object") {
      return r.conditions as Record<string, RobustnessCondition>;
    }
    return experiments.robustness as Record<string, RobustnessCondition>;
  }, [experiments]);

  const robMethodology: string | null = useMemo(() => {
    const r = experiments?.robustness as Record<string, unknown> | null;
    return r && typeof r.methodology === "string" ? r.methodology : null;
  }, [experiments]);

  const robComparison: Record<string, Record<string, RobustnessCondition>> | null = useMemo(() => {
    const r = experiments?.robustness as Record<string, unknown> | null;
    return r && r.comparison && typeof r.comparison === "object"
      ? (r.comparison as Record<string, Record<string, RobustnessCondition>>)
      : null;
  }, [experiments]);

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <h1>Multi-Modal Deepfake Detection</h1>
          <p>
            Audio (ResNet18) + Video (YuNet + MobileNetV3 + Bi-GRU) + Reliability-Aware Bidirectional Cross-Attention &amp; XAI
          </p>
        </div>
        <div className="status-pills">
          <span className={`pill ${health?.status === "ok" ? "ok" : "warn"}`}>
            <Activity size={14} />
            API: {health?.status === "ok" ? "Online" : "Offline"}
          </span>
          <span className={`pill ${health?.trained_checkpoint_loaded ? "ok" : "warn"}`}>
            <Cpu size={14} />
            Model: {health?.trained_checkpoint_loaded ? (modelInfo?.architecture?.active_model ?? "Trained") : "Untrained"}
          </span>
          <span className={`pill ${health?.onnx_runtime_available ? "ok" : ""}`}>
            ONNX Runtime: {health?.onnx_runtime_available ? "Ready" : "Not Exported"}
          </span>
        </div>
      </header>

      <nav className="nav-tabs">
        <button
          className={`tab-btn ${activeTab === "inference" ? "active" : ""}`}
          onClick={() => setActiveTab("inference")}
        >
          <Eye size={16} /> Inference &amp; Explainability
        </button>
        <button
          className={`tab-btn ${activeTab === "ablation" ? "active" : ""}`}
          onClick={() => setActiveTab("ablation")}
        >
          <BarChart3 size={16} /> Model Comparison &amp; Calibration
        </button>
        <button
          className={`tab-btn ${activeTab === "robustness" ? "active" : ""}`}
          onClick={() => setActiveTab("robustness")}
        >
          <ShieldAlert size={16} /> Robustness &amp; Benchmarks
        </button>
        <button
          className={`tab-btn ${activeTab === "architecture" ? "active" : ""}`}
          onClick={() => setActiveTab("architecture")}
        >
          <Layers size={16} /> Architecture &amp; Dataset Audit
        </button>
      </nav>

      {activeTab === "inference" && (
        <div style={{ display: "flex", flexDirection: "column", gap: "20px" }}>
          <div className="grid-2">
            <section className="card">
              <h2>
                <Upload size={18} /> Media Input &amp; Mode
              </h2>
              <div className="mode-selector">
                <button
                  className={`mode-btn ${uploadMode === "multimodal" ? "selected" : ""}`}
                  onClick={() => setUploadMode("multimodal")}
                >
                  Combined Audio-Video
                </button>
                <button
                  className={`mode-btn ${uploadMode === "audio" ? "selected" : ""}`}
                  onClick={() => setUploadMode("audio")}
                >
                  Audio Only
                </button>
                <button
                  className={`mode-btn ${uploadMode === "video" ? "selected" : ""}`}
                  onClick={() => setUploadMode("video")}
                >
                  Video Only
                </button>
              </div>

              {(uploadMode === "multimodal" || uploadMode === "video") && (
                <div className="upload-box">
                  <label>
                    <Film size={14} style={{ verticalAlign: "middle" }} />{" "}
                    {uploadMode === "multimodal"
                      ? "Video File (extracts paired audio + video automatically)"
                      : "Video File (.mp4, .avi, .mov, .mkv, .webm)"}
                  </label>
                  <input
                    type="file"
                    accept="video/*,.mp4,.avi,.mov,.mkv,.webm"
                    onChange={(e) => setVideoFile(e.target.files?.[0] || null)}
                  />
                  {videoPreviewUrl && <video className="preview-media" src={videoPreviewUrl} controls />}
                </div>
              )}

              {(uploadMode === "multimodal" || uploadMode === "audio") && (
                <div className="upload-box">
                  <label>
                    <AudioLines size={14} style={{ verticalAlign: "middle" }} />{" "}
                    {uploadMode === "multimodal"
                      ? "Optional External Paired Audio Track (.wav, .mp3, .flac)"
                      : "Audio File (.wav, .mp3, .flac, .m4a, .ogg)"}
                  </label>
                  <input
                    type="file"
                    accept="audio/*,.wav,.mp3,.flac,.ogg,.m4a"
                    onChange={(e) => setAudioFile(e.target.files?.[0] || null)}
                  />
                  {audioPreviewUrl && (
                    <audio style={{ width: "100%", marginTop: 10 }} src={audioPreviewUrl} controls />
                  )}
                </div>
              )}

              <div className="controls-row">
                <label style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                  <input
                    type="checkbox"
                    checked={includeXai}
                    onChange={(e) => setIncludeXai(e.target.checked)}
                  />
                  Generate Explainable AI (Grad-CAM, Spectrogram, Occlusion, Cross-Attention)
                </label>

                {uploadMode === "multimodal" && (
                  <label style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                    Runtime:
                    <select
                      value={runtime}
                      onChange={(e) => setRuntime(e.target.value as "pytorch" | "onnx")}
                      style={{
                        background: "#1e293b",
                        color: "#f1f5f9",
                        border: "1px solid #334155",
                        borderRadius: 6,
                        padding: "4px 8px",
                      }}
                    >
                      <option value="pytorch">PyTorch CPU (Full XAI)</option>
                      <option value="onnx" disabled={!health?.onnx_runtime_available || includeXai}>
                        ONNX Runtime CPU (Fast, disable XAI)
                      </option>
                    </select>
                  </label>
                )}
              </div>

              <button className="primary-btn" onClick={handleAnalyze} disabled={loading}>
                {loading ? "Processing Media..." : "Run Deepfake Detection"}
              </button>

              {statusMsg && <p className="muted" style={{ marginTop: 10 }}>{statusMsg}</p>}
              {errorMsg && <div className="error-box">{errorMsg}</div>}
            </section>

            <section className="card">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 12 }}>
                <h2 style={{ margin: 0 }}>
                  <ShieldCheck size={18} /> Prediction &amp; Calibration
                </h2>
                {result && (
                  <div style={{ display: "flex", gap: 8 }}>
                    <button className="secondary-btn" onClick={() => downloadReport("md")}>
                      <Download size={14} /> Report (.md)
                    </button>
                    <button className="secondary-btn" onClick={() => downloadReport("json")}>
                      <Download size={14} /> JSON
                    </button>
                  </div>
                )}
              </div>

              {!result ? (
                <p className="muted">
                  Upload an audio, video, or combined audio-video file to inspect live trained predictions,
                  per-branch validation-calibrated probabilities, reliability weights, and explainable visualizations.
                </p>
              ) : (
                <>
                  {result.warning && (
                    <div className="alert-box">
                      <AlertTriangle size={14} style={{ verticalAlign: "middle", marginRight: 6 }} />
                      {result.warning}
                    </div>
                  )}

                  <div className={`verdict-banner ${verdictClass}`}>
                    <div>
                      <div className="metric-title">Final Multimodal Verdict</div>
                      <div className="verdict-label">{result.fused_prediction.verdict}</div>
                    </div>
                    <div style={{ textAlign: "right" }}>
                      <div className="metric-title">Temp-Scaled P(Fake)</div>
                      <div className="verdict-label">{fmtPct(result.fused_prediction.prob_fake)}</div>
                    </div>
                  </div>

                  <div className="grid-3">
                    <div className="metric-box">
                      <div className="metric-title">Fused Confidence</div>
                      <div className="metric-value">{fmtPct(result.fused_prediction.confidence)}</div>
                      <div className="bar-track">
                        <div
                          className="bar-fill"
                          style={{
                            width: `${result.fused_prediction.confidence * 100}%`,
                            background: verdictClass === "FAKE" ? "#ef4444" : verdictClass === "REAL" ? "#10b981" : "#f59e0b",
                          }}
                        />
                      </div>
                    </div>

                    <div className="metric-box">
                      <div className="metric-title">Audio Branch</div>
                      <div className="metric-value">
                        {result.audio_prediction
                          ? `${result.audio_prediction.verdict} (${fmtPct(result.audio_prediction.prob_fake)})`
                          : "Missing / N/A"}
                      </div>
                      <div className="muted">
                        Gate weight: {fmtPct(result.modality_contribution.audio_weight)}
                        {result.modality_contribution.audio_reliability !== undefined
                          ? ` · Rel: ${fmtPct(result.modality_contribution.audio_reliability)}`
                          : ""}
                      </div>
                    </div>

                    <div className="metric-box">
                      <div className="metric-title">Video Branch</div>
                      <div className="metric-value">
                        {result.video_prediction
                          ? `${result.video_prediction.verdict} (${fmtPct(result.video_prediction.prob_fake)})`
                          : "Missing / N/A"}
                      </div>
                      <div className="muted">
                        Gate weight: {fmtPct(result.modality_contribution.video_weight)}
                        {result.modality_contribution.video_reliability !== undefined
                          ? ` · Rel: ${fmtPct(result.modality_contribution.video_reliability)}`
                          : ""}
                      </div>
                    </div>
                  </div>

                  <div className="metric-box" style={{ marginTop: 14 }}>
                    <div className="metric-title">Calibration, Uncertainty &amp; Separated Timing</div>
                    <p className="muted" style={{ margin: "6px 0 4px" }}>
                      {result.reliability_summary.agreement_note}
                    </p>
                    <p className="muted" style={{ margin: 0 }}>
                      Entropy: <strong>{fmtNum(result.reliability_summary.predictive_entropy_bits, 3)} bits</strong> ·
                      MC-Std: <strong>{fmtNum(result.reliability_summary.epistemic_uncertainty_mc_std, 4)}</strong> ·
                      Val-Fitted T: <strong>{result.fused_prediction.temperature.toFixed(3)}</strong> ·
                      Preprocess: <strong>{String(result.media_metadata?.preprocess_ms ?? "N/A")} ms</strong> ·
                      Model+XAI: <strong>{String(result.media_metadata?.model_and_xai_ms ?? "N/A")} ms</strong> ({result.runtime_used})
                    </p>
                  </div>
                </>
              )}
            </section>
          </div>

          {result && (result.audio_xai || result.video_xai || result.cross_attention_b64) && (
            <>
              {result.cross_attention_b64 && (
                <section className="card">
                  <h2>Bidirectional Audio-Video Cross-Attention Alignment</h2>
                  <p className="muted">
                    Attention weights computed directly from the active trained model between temporal audio tokens and Bi-GRU video frame tokens.
                  </p>
                  <img className="xai-img" src={result.cross_attention_b64} alt="Cross-attention alignment heatmap" />
                </section>
              )}

              {result.video_xai && (
                <section className="card">
                  <h2>Video Explainability — Spatial Grad-CAM &amp; Temporal Evidence</h2>
                  <p className="muted">{result.video_xai.explanation_note}</p>

                  <h3 style={{ marginTop: 14 }}>Frame-Wise Manipulation Probability (Bi-GRU Temporal Evidence)</h3>
                  <div className="temporal-bars">
                    {result.video_xai.frame_fake_probs.map((p, idx) => (
                      <div className="t-bar-col" key={idx} title={`Frame ${idx}: P(fake)=${(p * 100).toFixed(1)}%`}>
                        <div
                          className="t-bar"
                          style={{
                            height: `${Math.max(5, p * 100)}%`,
                            background: p >= 0.5 ? "#ef4444" : "#38bdf8",
                          }}
                        />
                        <span className="t-bar-label">F{idx}</span>
                      </div>
                    ))}
                  </div>

                  <h3 style={{ marginTop: 18 }}>Grad-CAM Facial Attention Overlays</h3>
                  <div className="gradcam-grid">
                    {result.video_xai.gradcam_frames.map((fr) => (
                      <div className="gradcam-card" key={fr.frame_index}>
                        <img src={fr.overlay_b64} alt={`Grad-CAM frame ${fr.frame_index}`} />
                        <div style={{ marginTop: 6, fontWeight: 600 }}>Frame #{fr.frame_index}</div>
                        <div className="muted">
                          P(fake): {fmtPct(fr.fake_prob)} · Attn: {fmtPct(fr.attention_weight)}
                        </div>
                      </div>
                    ))}
                  </div>
                </section>
              )}

              {result.audio_xai && (
                <section className="card">
                  <h2>Audio Explainability — Log Mel-Spectrogram, MFCC &amp; Occlusion Attribution</h2>
                  <p className="muted">{result.audio_xai.explanation_note}</p>
                  <div className="grid-2" style={{ marginTop: 12 }}>
                    <div>
                      <h3>Log Mel-Spectrogram</h3>
                      <img className="xai-img" src={result.audio_xai.spectrogram_b64} alt="Log Mel-Spectrogram" />
                    </div>
                    <div>
                      <h3>MFCC Features</h3>
                      <img className="xai-img" src={result.audio_xai.mfcc_b64} alt="MFCC Visualization" />
                    </div>
                  </div>
                  <div className="grid-2" style={{ marginTop: 16 }}>
                    <div>
                      <h3>Temporal Occlusion Attribution</h3>
                      <img className="xai-img" src={result.audio_xai.attribution_plot_b64} alt="Audio occlusion attribution" />
                    </div>
                    <div>
                      <h3>Frequency Band Sensitivity</h3>
                      <table className="data-table">
                        <thead>
                          <tr>
                            <th>Frequency Band</th>
                            <th>Δ Logit</th>
                            <th>Impact</th>
                          </tr>
                        </thead>
                        <tbody>
                          {result.audio_xai.freq_band_attribution.map((fb) => (
                            <tr key={fb.band}>
                              <td>{fb.band}</td>
                              <td style={{ color: fb.delta_logit >= 0 ? "#fca5a5" : "#93c5fd" }}>
                                {fb.delta_logit >= 0 ? "+" : ""}
                                {fb.delta_logit.toFixed(4)}
                              </td>
                              <td>{fb.abs_importance.toFixed(4)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </section>
              )}
            </>
          )}
        </div>
      )}

      {activeTab === "ablation" && (
        <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
          <section className="card">
            <h2>Ablation Study — Validation vs. Held-Out Test Performance</h2>
            {!experiments?.ablation ? (
              <p className="muted">
                No experimental ablation results found yet. Run <code>python scripts/run_v2_research_suite.py</code>.
              </p>
            ) : (
              <>
                <p className="muted">
                  Seed: <strong>{experiments.ablation.seed}</strong> ·{" "}
                  {String(experiments.ablation.dataset_splits?.dataset ?? "AVLips v1.0 (600-clip subset)")} · Split:{" "}
                  <strong>{String(experiments.ablation.dataset_splits?.split_type ?? "clip-disjoint (420 / 90 / 90)")}</strong>
                </p>
                <div style={{ overflowX: "auto" }}>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Model</th>
                        <th>Params</th>
                        <th>Val AUC</th>
                        <th>Test Acc</th>
                        <th>Test Prec</th>
                        <th>Test Rec</th>
                        <th>Test F1</th>
                        <th>Test ROC-AUC</th>
                        <th>Test ECE</th>
                        <th>Test Brier</th>
                        <th>Audio / Video Gate</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(experiments.ablation.models).map(([name, m]) => (
                        <tr key={name}>
                          <td><strong>{name}</strong></td>
                          <td>{m.num_parameters.toLocaleString()}</td>
                          <td>{fmtNum(m.val_metrics?.roc_auc, 4)}</td>
                          <td>{fmtPct(m.test_metrics?.accuracy)}</td>
                          <td>{fmtPct(m.test_metrics?.precision)}</td>
                          <td>{fmtPct(m.test_metrics?.recall)}</td>
                          <td>{fmtPct(m.test_metrics?.f1)}</td>
                          <td><strong>{fmtNum(m.test_metrics?.roc_auc, 4)}</strong></td>
                          <td>{fmtNum(m.test_metrics?.ece, 4)}</td>
                          <td>{fmtNum(m.test_metrics?.brier_score, 4)}</td>
                          <td>
                            {m.test_modality_weights
                              ? `${fmtPct(m.test_modality_weights.audio_mean)} / ${fmtPct(m.test_modality_weights.video_mean)}`
                              : "N/A"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                {/* Calibration Before vs After Table */}
                <h3 style={{ marginTop: 22 }}>Temperature Scaling Calibration Audit (Fitted on Validation, Evaluated on Test)</h3>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th>Val-Fitted Temp (T)</th>
                      <th>Test ECE (Raw)</th>
                      <th>Test ECE (Calibrated)</th>
                      <th>Test Brier (Raw)</th>
                      <th>Test Brier (Calibrated)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(experiments.ablation.models)
                      .filter(([, m]) => m.calibration_test)
                      .map(([name, m]) => (
                        <tr key={name}>
                          <td><strong>{name}</strong></td>
                          <td>{fmtNum(m.temperature, 4)}</td>
                          <td>{fmtNum(m.calibration_test?.test_ece_before, 4)}</td>
                          <td><strong>{fmtNum(m.calibration_test?.test_ece_after, 4)}</strong></td>
                          <td>{fmtNum(m.calibration_test?.test_brier_before, 4)}</td>
                          <td><strong>{fmtNum(m.calibration_test?.test_brier_after, 4)}</strong></td>
                        </tr>
                      ))}
                  </tbody>
                </table>

                {/* Missing Modality Evaluation */}
                <h3 style={{ marginTop: 22 }}>Missing-Modality Held-Out Test Evaluation (Zero Fabricated Predictions)</h3>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Multimodal Model</th>
                      <th>Audio-Only Fallback (Missing Video) Acc / AUC</th>
                      <th>Video-Only Fallback (Missing Audio) Acc / AUC</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(experiments.ablation.models)
                      .filter(([, m]) => m.missing_modality_test_metrics)
                      .map(([name, m]) => {
                        const mm = m.missing_modality_test_metrics!;
                        return (
                          <tr key={name}>
                            <td><strong>{name}</strong></td>
                            <td>
                              {fmtPct(mm.audio_only_missing_video.accuracy)} /{" "}
                              <strong>{fmtNum(mm.audio_only_missing_video.roc_auc, 4)}</strong>
                            </td>
                            <td>
                              {fmtPct(mm.video_only_missing_audio.accuracy)} /{" "}
                              <strong>{fmtNum(mm.video_only_missing_audio.roc_auc, 4)}</strong>
                            </td>
                          </tr>
                        );
                      })}
                  </tbody>
                </table>

                <div className="grid-2" style={{ marginTop: 18 }}>
                  <div>
                    <h3>ROC Curve Comparison (Held-Out Test Set)</h3>
                    <img className="xai-img" src="/api/static/experiments/roc_comparison.png" alt="ROC Curve Comparison" />
                  </div>
                  <div>
                    <h3>Calibration Reliability Diagram (Before vs. After)</h3>
                    <img
                      className="xai-img"
                      src="/api/static/experiments/cross_attention_v2_reliability_diagram.png"
                      alt="Calibration Reliability Diagram"
                    />
                  </div>
                </div>

                <div className="grid-2" style={{ marginTop: 18 }}>
                  <div>
                    <h3>Cross-Attention v2 Training Curves</h3>
                    <img
                      className="xai-img"
                      src="/api/static/experiments/cross_attention_v2_training_curves.png"
                      alt="Cross-Attention v2 Training Curves"
                    />
                  </div>
                  <div>
                    <h3>Dataset Sample Visualizations (YuNet Crop + Mel + MFCC)</h3>
                    <img
                      className="xai-img"
                      src="/api/static/manifests/sample_visualizations.png"
                      alt="Dataset Sample Visualizations"
                    />
                  </div>
                </div>
              </>
            )}
          </section>
        </div>
      )}

      {activeTab === "robustness" && (
        <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
          <section className="card">
            <h2>True Signal &amp; Codec Robustness Evaluation (90 Raw Test Clips)</h2>
            {!robConditions ? (
              <p className="muted">
                No robustness evaluation results found yet. Run <code>python scripts/run_v2_research_suite.py</code>.
              </p>
            ) : (
              <>
                {robMethodology && <p className="muted">{robMethodology}</p>}
                <div style={{ overflowX: "auto" }}>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Condition</th>
                        <th>Perturbation Specification</th>
                        <th>Acc</th>
                        <th>F1</th>
                        <th>ROC-AUC</th>
                        <th>Δ AUC</th>
                        <th>Brier</th>
                        <th>Coverage (≥0.65)</th>
                        <th>Selective Acc</th>
                        <th>Audio / Video Gate</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(robConditions).map(([k, r]) => (
                        <tr key={k}>
                          <td><strong>{k}</strong></td>
                          <td>{r.description}</td>
                          <td>{fmtPct(r.accuracy)}</td>
                          <td>{fmtPct(r.f1)}</td>
                          <td><strong>{fmtNum(r.roc_auc, 4)}</strong></td>
                          <td>{r.auc_drop_vs_clean !== null ? r.auc_drop_vs_clean.toFixed(4) : "N/A"}</td>
                          <td>{fmtNum(r.brier_score, 4)}</td>
                          <td>{fmtPct(r.selective_coverage)}</td>
                          <td>{fmtPct(r.selective_accuracy)}</td>
                          <td>
                            {r.mean_audio_weight !== null && r.mean_audio_weight !== undefined
                              ? `${fmtPct(r.mean_audio_weight)} / ${fmtPct(r.mean_video_weight)}`
                              : "N/A"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                {robComparison && (
                  <>
                    <h3 style={{ marginTop: 20 }}>Cross-Model Robustness ROC-AUC Comparison</h3>
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Condition</th>
                          <th>Concat Fusion AUC</th>
                          <th>Cross-Attention v2 AUC</th>
                          <th>Reliability-Aware Fusion AUC</th>
                        </tr>
                      </thead>
                      <tbody>
                        {Object.keys(robConditions).map((cond) => (
                          <tr key={cond}>
                            <td><strong>{cond}</strong></td>
                            <td>{fmtNum(robComparison.concat_fusion?.[cond]?.roc_auc, 4)}</td>
                            <td>{fmtNum(robComparison.cross_attention_v2?.[cond]?.roc_auc, 4)}</td>
                            <td><strong>{fmtNum(robComparison.reliability_aware?.[cond]?.roc_auc, 4)}</strong></td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </>
                )}

                <div style={{ marginTop: 16 }}>
                  <img className="xai-img" src="/api/static/experiments/robustness_chart.png" alt="Robustness Chart" />
                </div>
              </>
            )}
          </section>

          <section className="card">
            <h2>CPU Inference Optimization &amp; Separated Latency Breakdown</h2>
            {!experiments?.optimization ? (
              <p className="muted">
                No optimization benchmarks found yet. Run <code>python scripts/run_v2_research_suite.py</code>.
              </p>
            ) : (
              <>
                {experiments.optimization.methodology_note && (
                  <div className="alert-box" style={{ borderColor: "rgba(56,189,248,0.45)", background: "rgba(56,189,248,0.10)", color: "#bae6fd" }}>
                    <strong>Benchmark Methodology:</strong> {experiments.optimization.methodology_note}
                  </div>
                )}

                <h3>1. Model-Only Forward Pass (Batch=1, {experiments.optimization.timed_runs ?? 12} runs after {experiments.optimization.warmup_runs ?? 3} warmups)</h3>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Runtime ({experiments.optimization.benchmarked_model ?? "multimodal"})</th>
                      <th>Model Size (MB)</th>
                      <th>Mean ± Std (ms)</th>
                      <th>Median (ms)</th>
                      <th>P95 (ms)</th>
                      <th>Throughput (clips/s)</th>
                      <th>Agreement vs PT</th>
                      <th>Test ROC-AUC</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td><strong>PyTorch FP32 (CPU)</strong></td>
                      <td>{experiments.optimization.pytorch_fp32.model_size_mb ?? "N/A"}</td>
                      <td>
                        {experiments.optimization.pytorch_fp32.latency.mean_ms} ±{" "}
                        {experiments.optimization.pytorch_fp32.latency.std_ms ?? 0}
                      </td>
                      <td>{experiments.optimization.pytorch_fp32.latency.median_ms ?? experiments.optimization.pytorch_fp32.latency.p50_ms}</td>
                      <td>{experiments.optimization.pytorch_fp32.latency.p95_ms}</td>
                      <td>{experiments.optimization.pytorch_fp32.latency.throughput_clips_per_sec}</td>
                      <td>Reference</td>
                      <td>{fmtNum(experiments.optimization.pytorch_fp32.test_metrics?.roc_auc, 4)}</td>
                    </tr>
                    <tr>
                      <td><strong>ONNX Runtime FP32 (CPU)</strong></td>
                      <td>{experiments.optimization.onnx_fp32.model_size_mb ?? "N/A"}</td>
                      <td>
                        <strong>{experiments.optimization.onnx_fp32.latency.mean_ms}</strong> ±{" "}
                        {experiments.optimization.onnx_fp32.latency.std_ms ?? 0}
                      </td>
                      <td>{experiments.optimization.onnx_fp32.latency.median_ms ?? experiments.optimization.onnx_fp32.latency.p50_ms}</td>
                      <td>{experiments.optimization.onnx_fp32.latency.p95_ms}</td>
                      <td><strong>{experiments.optimization.onnx_fp32.latency.throughput_clips_per_sec}</strong></td>
                      <td>{fmtPct(experiments.optimization.onnx_fp32.consistency_vs_pytorch?.prediction_agreement)}</td>
                      <td>{fmtNum(experiments.optimization.onnx_fp32.test_metrics?.roc_auc, 4)}</td>
                    </tr>
                    <tr>
                      <td><strong>INT8 ({experiments.optimization.onnx_int8.backend ?? "ONNX INT8"})</strong></td>
                      <td>{experiments.optimization.onnx_int8.model_size_mb ?? "N/A"}</td>
                      <td>
                        {experiments.optimization.onnx_int8.latency
                          ? `${experiments.optimization.onnx_int8.latency.mean_ms} ± ${experiments.optimization.onnx_int8.latency.std_ms ?? 0}`
                          : "Unsupported"}
                      </td>
                      <td>{experiments.optimization.onnx_int8.latency?.median_ms ?? experiments.optimization.onnx_int8.latency?.p50_ms ?? "N/A"}</td>
                      <td>{experiments.optimization.onnx_int8.latency?.p95_ms ?? "N/A"}</td>
                      <td>{experiments.optimization.onnx_int8.latency?.throughput_clips_per_sec ?? "N/A"}</td>
                      <td>{fmtPct(experiments.optimization.onnx_int8.consistency_vs_pytorch?.prediction_agreement)}</td>
                      <td>{fmtNum(experiments.optimization.onnx_int8.test_metrics?.roc_auc, 4)}</td>
                    </tr>
                  </tbody>
                </table>

                {experiments.optimization.preprocessing_latency && experiments.optimization.end_to_end_latency && (
                  <>
                    <h3 style={{ marginTop: 20 }}>
                      2. End-to-End Pipeline Breakdown (Real Test Clip: {experiments.optimization.preprocessing_latency.sample_file})
                    </h3>
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Pipeline Stage</th>
                          <th>Mean Latency (ms)</th>
                          <th>Notes</th>
                        </tr>
                      </thead>
                      <tbody>
                        <tr>
                          <td>Audio Preprocessing (FFmpeg + Mel/MFCC)</td>
                          <td>{experiments.optimization.preprocessing_latency.audio_preprocess.mean_ms} ms</td>
                          <td>16 kHz mono extraction + 64-bin Mel + 40 MFCC/Delta</td>
                        </tr>
                        <tr>
                          <td>Video Preprocessing (OpenCV + YuNet Face Crop)</td>
                          <td>{experiments.optimization.preprocessing_latency.video_preprocess_yunet.mean_ms} ms</td>
                          <td>16 uniformly sampled frames + CNN face detection</td>
                        </tr>
                        <tr>
                          <td><strong>End-to-End Inference (Preprocess + ONNX FP32, no XAI)</strong></td>
                          <td><strong>{experiments.optimization.end_to_end_latency.onnx_fp32_no_xai_ms} ms</strong></td>
                          <td>Fastest production verification mode</td>
                        </tr>
                        <tr>
                          <td>End-to-End Inference (Preprocess + PyTorch FP32, no XAI)</td>
                          <td>{experiments.optimization.end_to_end_latency.pytorch_fp32_no_xai_ms} ms</td>
                          <td>Standard PyTorch CPU forward pass</td>
                        </tr>
                        <tr>
                          <td>Complete Interactive XAI Pipeline (Preprocess + Grad-CAM + 5× MC + 12× Occlusion + PNGs)</td>
                          <td>{experiments.optimization.end_to_end_latency.pytorch_fp32_full_xai_ms ?? "N/A"} ms</td>
                          <td>Full forensic auditing mode used when XAI checkbox is enabled</td>
                        </tr>
                      </tbody>
                    </table>
                  </>
                )}
              </>
            )}
          </section>
        </div>
      )}

      {activeTab === "architecture" && (
        <section className="card">
          <h2>System Architecture, Checkpoints &amp; Audited Dataset Provenance</h2>
          {!modelInfo ? (
            <p className="muted">Loading model metadata from /api/model-info...</p>
          ) : (
            <div className="grid-2">
              <div>
                <h3>Pipeline Specification</h3>
                <table className="data-table">
                  <tbody>
                    {Object.entries(modelInfo.architecture).map(([k, v]) => (
                      <tr key={k}>
                        <td style={{ textTransform: "capitalize" }}>
                          <strong>{k.replace(/_/g, " ")}</strong>
                        </td>
                        <td>{v}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div>
                <h3>Active Artifacts &amp; Dataset Split Disclosure</h3>
                <div className="alert-box">
                  <strong>Dataset Split Audit Note:</strong> Evaluated on a <strong>600-clip balanced subset</strong> (420 train / 90 val / 90 test) drawn from the <strong>7,602 paired clips</strong> of official <strong>AVLips v1.0</strong> (Liu et al., NeurIPS 2024). Splits are strictly <strong>clip-disjoint</strong> (0 video hash overlaps, 0 test audio overlaps); speaker IDs are not published in AVLips metadata so speaker-level disjointness is unverified.
                </div>
                <p className="muted">
                  Checkpoints detected: <code>{modelInfo.checkpoints.files.join(", ") || "None yet"}</code>
                </p>
                {experiments?.dataset_report && (
                  <pre
                    style={{
                      background: "#020617",
                      padding: 12,
                      borderRadius: 8,
                      overflow: "auto",
                      maxHeight: 260,
                      fontSize: "0.78rem",
                      border: "1px solid #334155",
                    }}
                  >
                    {JSON.stringify(experiments.dataset_report, null, 2)}
                  </pre>
                )}
              </div>
            </div>
          )}
        </section>
      )}
    </div>
  );
}
