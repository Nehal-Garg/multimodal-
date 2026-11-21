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
        setErrorMsg("Backend API unreachable at /api. Start FastAPI with uvicorn backend.main:app --port 8000.");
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
      setStatusMsg(`Completed in ${data.processing_time_ms} ms`);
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
        `- **Processing Time:** ${result.processing_time_ms} ms`,
        `- **Trained Checkpoint Loaded:** ${result.trained_checkpoint_loaded}`,
        "",
        "## Verdict",
        `- **Final Verdict:** ${fp.verdict}`,
        `- **Calibrated P(Fake):** ${fmtPct(fp.prob_fake)}`,
        `- **Confidence:** ${fmtPct(fp.confidence)}`,
        `- **Predictive Entropy:** ${fmtNum(fp.uncertainty_entropy)} bits`,
        `- **MC-Dropout Epistemic Std:** ${fmtNum(fp.mc_std)}`,
        "",
        "## Modality Breakdown",
        `- **Audio Prediction:** ${result.audio_prediction ? `${result.audio_prediction.verdict} (P(fake)=${fmtPct(result.audio_prediction.prob_fake)})` : "Unavailable / Not provided"}`,
        `- **Video Prediction:** ${result.video_prediction ? `${result.video_prediction.verdict} (P(fake)=${fmtPct(result.video_prediction.prob_fake)})` : "Unavailable / Not provided"}`,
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

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <h1>Multi-Modal Deepfake Detection</h1>
          <p>
            Audio (ResNet18) + Video (Spatial CNN + Bi-GRU) + Bidirectional Cross-Attention &amp; XAI Research Dashboard
          </p>
        </div>
        <div className="status-pills">
          <span className={`pill ${health?.status === "ok" ? "ok" : "warn"}`}>
            <Activity size={14} />
            API: {health?.status === "ok" ? "Online" : "Offline"}
          </span>
          <span className={`pill ${health?.trained_checkpoint_loaded ? "ok" : "warn"}`}>
            <Cpu size={14} />
            Checkpoint: {health?.trained_checkpoint_loaded ? "Trained" : "Untrained"}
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
          <BarChart3 size={16} /> Model Comparison &amp; Ablation
        </button>
        <button
          className={`tab-btn ${activeTab === "robustness" ? "active" : ""}`}
          onClick={() => setActiveTab("robustness")}
        >
          <ShieldAlert size={16} /> Robustness &amp; Optimization
        </button>
        <button
          className={`tab-btn ${activeTab === "architecture" ? "active" : ""}`}
          onClick={() => setActiveTab("architecture")}
        >
          <Layers size={16} /> Architecture &amp; System Info
        </button>
      </nav>

      {activeTab === "inference" && (
        <div style={{ display: "flex", flexDirection: "column", gap: "20px" }}>
          <div className="grid-2">
            {/* Upload Panel */}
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
                  {videoPreviewUrl && (
                    <video className="preview-media" src={videoPreviewUrl} controls />
                  )}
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

            {/* Prediction Summary Panel */}
            <section className="card">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 12 }}>
                <h2 style={{ margin: 0 }}>
                  <ShieldCheck size={18} /> Prediction &amp; Reliability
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
                  Upload an audio, video, or combined audio-video file to inspect live backend predictions,
                  modality-wise confidences, uncertainty calibration, and explainable visualizations.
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
                      <div className="metric-title">Calibrated P(Fake)</div>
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
                      <div className="muted">Fusion weight: {fmtPct(result.modality_contribution.audio_weight)}</div>
                    </div>

                    <div className="metric-box">
                      <div className="metric-title">Video Branch</div>
                      <div className="metric-value">
                        {result.video_prediction
                          ? `${result.video_prediction.verdict} (${fmtPct(result.video_prediction.prob_fake)})`
                          : "Missing / N/A"}
                      </div>
                      <div className="muted">Fusion weight: {fmtPct(result.modality_contribution.video_weight)}</div>
                    </div>
                  </div>

                  <div className="metric-box" style={{ marginTop: 14 }}>
                    <div className="metric-title">Calibration &amp; Uncertainty Diagnostics</div>
                    <p className="muted" style={{ margin: "6px 0 4px" }}>
                      {result.reliability_summary.agreement_note}
                    </p>
                    <p className="muted" style={{ margin: 0 }}>
                      Entropy: <strong>{fmtNum(result.reliability_summary.predictive_entropy_bits, 3)} bits</strong> ·
                      MC-Dropout Std: <strong>{fmtNum(result.reliability_summary.epistemic_uncertainty_mc_std, 4)}</strong> ·
                      Temp T: <strong>{result.reliability_summary.calibrated_temperature}</strong> ·
                      Latency: <strong>{result.processing_time_ms} ms</strong> ({result.runtime_used})
                    </p>
                  </div>
                </>
              )}
            </section>
          </div>

          {/* Explainable AI Visualizations */}
          {result && (result.audio_xai || result.video_xai || result.cross_attention_b64) && (
            <>
              {result.cross_attention_b64 && (
                <section className="card">
                  <h2>Bidirectional Audio-Video Cross-Attention Alignment</h2>
                  <p className="muted">
                    Attention weights learned between temporal audio spectrogram tokens and Bi-GRU video frame tokens.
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
            <h2>Ablation Study — Held-Out Test Performance</h2>
            {!experiments?.ablation ? (
              <p className="muted">
                No experimental ablation results found yet. Run <code>python scripts/train_experiments.py</code> after dataset preprocessing completes.
              </p>
            ) : (
              <>
                <p className="muted">
                  Seed: {experiments.ablation.seed} · Splits:{" "}
                  {JSON.stringify(experiments.ablation.dataset_splits)}
                </p>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th>Params</th>
                      <th>Size (MB)</th>
                      <th>Train Time (s)</th>
                      <th>Accuracy</th>
                      <th>Precision</th>
                      <th>Recall</th>
                      <th>F1-Score</th>
                      <th>ROC-AUC</th>
                      <th>ECE</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(experiments.ablation.models).map(([name, m]) => (
                      <tr key={name}>
                        <td><strong>{name}</strong></td>
                        <td>{m.num_parameters.toLocaleString()}</td>
                        <td>{m.checkpoint_size_mb}</td>
                        <td>{m.training_time_sec}</td>
                        <td>{fmtPct(m.test_metrics?.accuracy)}</td>
                        <td>{fmtPct(m.test_metrics?.precision)}</td>
                        <td>{fmtPct(m.test_metrics?.recall)}</td>
                        <td>{fmtPct(m.test_metrics?.f1)}</td>
                        <td>{fmtNum(m.test_metrics?.roc_auc, 4)}</td>
                        <td>{fmtNum(m.test_metrics?.ece, 4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>

                <div className="grid-2" style={{ marginTop: 18 }}>
                  <div>
                    <h3>ROC Curve Comparison</h3>
                    <img className="xai-img" src="/api/static/experiments/roc_comparison.png" alt="ROC Curve Comparison" />
                  </div>
                  <div>
                    <h3>Cross-Attention Confusion Matrix</h3>
                    <img
                      className="xai-img"
                      src="/api/static/experiments/cross_attention_confusion_matrix.png"
                      alt="Cross-Attention Confusion Matrix"
                    />
                  </div>
                </div>

                <div className="grid-2" style={{ marginTop: 18 }}>
                  <div>
                    <h3>Cross-Attention Training Curves</h3>
                    <img
                      className="xai-img"
                      src="/api/static/experiments/cross_attention_training_curves.png"
                      alt="Cross-Attention Training Curves"
                    />
                  </div>
                  <div>
                    <h3>Dataset Sample Visualizations (Face Crop + Mel + MFCC)</h3>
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
            <h2>Robustness &amp; Selective Abstention Evaluation</h2>
            {!experiments?.robustness ? (
              <p className="muted">
                No robustness evaluation results found yet. Run <code>python scripts/evaluate_robustness.py</code> after model training completes.
              </p>
            ) : (
              <>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Condition</th>
                      <th>Description</th>
                      <th>Accuracy</th>
                      <th>F1-Score</th>
                      <th>ROC-AUC</th>
                      <th>Δ AUC</th>
                      <th>ECE</th>
                      <th>Coverage (≥0.65)</th>
                      <th>Selective Acc</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(experiments.robustness).map(([k, r]) => (
                      <tr key={k}>
                        <td><strong>{k}</strong></td>
                        <td>{r.description}</td>
                        <td>{fmtPct(r.accuracy)}</td>
                        <td>{fmtPct(r.f1)}</td>
                        <td>{fmtNum(r.roc_auc, 4)}</td>
                        <td>{r.auc_drop_vs_clean !== null ? r.auc_drop_vs_clean.toFixed(4) : "N/A"}</td>
                        <td>{fmtNum(r.ece, 4)}</td>
                        <td>{fmtPct(r.selective_coverage)}</td>
                        <td>{fmtPct(r.selective_accuracy)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <div style={{ marginTop: 16 }}>
                  <img className="xai-img" src="/api/static/experiments/robustness_chart.png" alt="Robustness Chart" />
                </div>
              </>
            )}
          </section>

          <section className="card">
            <h2>CPU Optimization Benchmark (PyTorch FP32 vs ONNX FP32 vs INT8)</h2>
            {!experiments?.optimization ? (
              <p className="muted">
                No optimization benchmarks found yet. Run <code>python scripts/optimize_onnx.py</code> after training completes.
              </p>
            ) : (
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Runtime</th>
                    <th>Model Size (MB)</th>
                    <th>Mean Latency (ms)</th>
                    <th>P95 Latency (ms)</th>
                    <th>Throughput (clips/s)</th>
                    <th>Test Accuracy</th>
                    <th>Test ROC-AUC</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td><strong>PyTorch FP32 (CPU)</strong></td>
                    <td>{experiments.optimization.pytorch_fp32.model_size_mb ?? "N/A"}</td>
                    <td>{experiments.optimization.pytorch_fp32.latency.mean_ms}</td>
                    <td>{experiments.optimization.pytorch_fp32.latency.p95_ms}</td>
                    <td>{experiments.optimization.pytorch_fp32.latency.throughput_clips_per_sec}</td>
                    <td>{fmtPct(experiments.optimization.pytorch_fp32.test_metrics?.accuracy)}</td>
                    <td>{fmtNum(experiments.optimization.pytorch_fp32.test_metrics?.roc_auc, 4)}</td>
                  </tr>
                  <tr>
                    <td><strong>ONNX Runtime FP32 (CPU)</strong></td>
                    <td>{experiments.optimization.onnx_fp32.model_size_mb ?? "N/A"}</td>
                    <td>{experiments.optimization.onnx_fp32.latency.mean_ms}</td>
                    <td>{experiments.optimization.onnx_fp32.latency.p95_ms}</td>
                    <td>{experiments.optimization.onnx_fp32.latency.throughput_clips_per_sec}</td>
                    <td>{fmtPct(experiments.optimization.onnx_fp32.test_metrics?.accuracy)}</td>
                    <td>{fmtNum(experiments.optimization.onnx_fp32.test_metrics?.roc_auc, 4)}</td>
                  </tr>
                  <tr>
                    <td><strong>ONNX Runtime INT8 (CPU)</strong></td>
                    <td>{experiments.optimization.onnx_int8.model_size_mb ?? "N/A"}</td>
                    <td>{experiments.optimization.onnx_int8.latency?.mean_ms ?? "Unsupported"}</td>
                    <td>{experiments.optimization.onnx_int8.latency?.p95_ms ?? "N/A"}</td>
                    <td>{experiments.optimization.onnx_int8.latency?.throughput_clips_per_sec ?? "N/A"}</td>
                    <td>{fmtPct(experiments.optimization.onnx_int8.test_metrics?.accuracy)}</td>
                    <td>{fmtNum(experiments.optimization.onnx_int8.test_metrics?.roc_auc, 4)}</td>
                  </tr>
                </tbody>
              </table>
            )}
          </section>
        </div>
      )}

      {activeTab === "architecture" && (
        <section className="card">
          <h2>System Architecture &amp; Loaded Checkpoints</h2>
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
                <h3>Active Artifacts &amp; Dataset Manifest</h3>
                <p className="muted">
                  Checkpoints detected: <code>{modelInfo.checkpoints.files.join(", ") || "None yet"}</code>
                </p>
                <p className="muted">
                  Calibration Temperature: <strong>{modelInfo.calibration_temperature}</strong> · Abstention Threshold:{" "}
                  <strong>{modelInfo.abstention_threshold}</strong>
                </p>
                {experiments?.dataset_report && (
                  <pre
                    style={{
                      background: "#020617",
                      padding: 12,
                      borderRadius: 8,
                      overflow: "auto",
                      maxHeight: 280,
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
