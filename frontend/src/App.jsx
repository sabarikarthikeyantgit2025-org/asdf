import { useEffect, useMemo, useState } from "react";
import axios from "axios";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Brain,
  CheckCircle2,
  Database,
  Gauge,
  Shield,
  ShieldAlert,
  Upload,
  XCircle,
  Zap,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import "./App.css";

const API = "http://127.0.0.1:8000";

function StatCard({ icon: Icon, title, value, detail, className = "" }) {
  return (
    <div className={`stat-card ${className}`}>
      <div className="stat-icon">
        <Icon size={22} />
      </div>
      <div>
        <p>{title}</p>
        <h2>{value}</h2>
        <span>{detail}</span>
      </div>
    </div>
  );
}

function App() {
  const [page, setPage] = useState("dashboard");
  const [backend, setBackend] = useState(false);
  const [model, setModel] = useState(null);
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(true);

  const [selectedFile, setSelectedFile] = useState(null);
  const [batchLoading, setBatchLoading] = useState(false);
  const [batchResult, setBatchResult] = useState(null);
  const [batchError, setBatchError] = useState("");

  useEffect(() => {
    async function loadDashboard() {
      try {
        const [modelResponse, historyResponse] = await Promise.all([
          axios.get(`${API}/model/status`),
          axios.get(`${API}/history`),
        ]);

        setModel(modelResponse.data);
        setHistory(historyResponse.data?.records || []);
        setBackend(true);
      } catch (error) {
        console.warn("Backend unavailable:", error.message);
        setBackend(false);
      } finally {
        setLoading(false);
      }
    }

    loadDashboard();
  }, []);

  const latest = history[0];

  const attackData = Object.entries(
    history.reduce((counts, record) => {
      const name = record.predicted_class || "UNKNOWN";
      counts[name] = (counts[name] || 0) + 1;
      return counts;
    }, {})
  ).map(([name, value]) => ({ name, value }));

  const batchStats = useMemo(() => {
    if (!batchResult?.predictions?.length) {
      return {
        malicious: 0,
        benign: 0,
        highRisk: 0,
        mediumRisk: 0,
        lowRisk: 0,
      };
    }

    return batchResult.predictions.reduce(
      (stats, item) => {
        if (item.classification_malicious) {
          stats.malicious += 1;
        } else {
          stats.benign += 1;
        }

        if (item.risk_level === "high" || item.risk_level === "critical") {
          stats.highRisk += 1;
        } else if (item.risk_level === "medium") {
          stats.mediumRisk += 1;
        } else {
          stats.lowRisk += 1;
        }

        return stats;
      },
      {
        malicious: 0,
        benign: 0,
        highRisk: 0,
        mediumRisk: 0,
        lowRisk: 0,
      }
    );
  }, [batchResult]);

  async function handleBatchPrediction() {
    if (!selectedFile) {
      setBatchError("Please select a CSV file first.");
      return;
    }

    if (!selectedFile.name.toLowerCase().endsWith(".csv")) {
      setBatchError("Only CSV files are supported.");
      return;
    }

    setBatchLoading(true);
    setBatchError("");
    setBatchResult(null);

    try {
      const formData = new FormData();
      formData.append("file", selectedFile);

      const response = await axios.post(
        `${API}/predict/batch`,
        formData,
        {
          headers: {
            "Content-Type": "multipart/form-data",
          },
        }
      );

      setBatchResult(response.data);
    } catch (error) {
      const detail = error.response?.data?.detail;

      if (typeof detail === "string") {
        setBatchError(detail);
      } else if (detail?.message) {
        const missing = detail.missing_features?.length
          ? ` Missing: ${detail.missing_features.join(", ")}`
          : "";
        const extra = detail.extra_columns?.length
          ? ` Extra: ${detail.extra_columns.join(", ")}`
          : "";

        setBatchError(`${detail.message}${missing}${extra}`);
      } else {
        setBatchError(
          error.message || "Batch prediction failed."
        );
      }
    } finally {
      setBatchLoading(false);
    }
  }

  function handleFileChange(event) {
    const file = event.target.files?.[0] || null;
    setSelectedFile(file);
    setBatchResult(null);
    setBatchError("");
  }

  function renderDashboard() {
    return (
      <>
        <header className="topbar">
          <div>
            <p className="eyebrow">SECURITY OPERATIONS CENTER</p>
            <h1>NeuroShield Dashboard</h1>
            <p className="subtitle">
              Adaptive deep-learning framework for zero-day network intrusion detection
            </p>
          </div>

          <div className="header-status">
            <span className="live-dot" />
            System Monitoring
          </div>
        </header>

        <section className="hero-card">
          <div>
            <span className="badge">AI THREAT DETECTION</span>
            <h2>Network security intelligence at a glance</h2>
            <p>
              Classification, anomaly detection, risk scoring and prediction history
              from the NeuroShield API.
            </p>
          </div>
          <div className="hero-icon">
            <Brain size={54} />
          </div>
        </section>

        <section className="stats-grid">
          <StatCard
            icon={Shield}
            title="Detection Status"
            value={backend ? "ACTIVE" : "OFFLINE"}
            detail={backend ? "API responding" : "Start FastAPI backend"}
          />
          <StatCard
            icon={Brain}
            title="Model"
            value={model?.dataset || "CICIDS2017"}
            detail={model?.architecture || "CNN + Autoencoder"}
          />
          <StatCard
            icon={Zap}
            title="Latest Confidence"
            value={latest ? `${(latest.confidence * 100).toFixed(1)}%` : "—"}
            detail={latest?.predicted_class || "Awaiting prediction"}
          />
          <StatCard
            icon={AlertTriangle}
            title="Latest Risk"
            value={latest?.risk_level?.toUpperCase() || "—"}
            detail={
              latest
                ? `Anomaly ${Number(latest.anomaly_score).toFixed(4)}`
                : "No recent event"
            }
          />
        </section>

        <section className="content-grid">
          <div className="panel chart-panel">
            <div className="panel-header">
              <div>
                <h3>Threat Distribution</h3>
                <p>Predictions recorded by the NeuroShield history API</p>
              </div>
              <BarChart3 size={20} />
            </div>

            <div className="chart">
              {attackData.length === 0 ? (
                <div className="empty">No prediction data available.</div>
              ) : (
                <ResponsiveContainer width="100%" height={290}>
                  <BarChart data={attackData}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis dataKey="name" />
                    <YAxis allowDecimals={false} />
                    <Tooltip />
                    <Bar dataKey="value" fill="#22C55E" radius={[5, 5, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              )}
            </div>
          </div>

          <div className="panel model-panel">
            <div className="panel-header">
              <div>
                <h3>Active Model</h3>
                <p>Frozen inference configuration</p>
              </div>
              <Brain size={20} />
            </div>

            <div className="model-row">
              <span>Dataset</span>
              <strong>{model?.dataset || "CICIDS2017"}</strong>
            </div>
            <div className="model-row">
              <span>Architecture</span>
              <strong>{model?.architecture || "CNN + Autoencoder"}</strong>
            </div>
            <div className="model-row">
              <span>Features</span>
              <strong>{model?.feature_count || 78}</strong>
            </div>
            <div className="model-row">
              <span>Device</span>
              <strong>{model?.device || "CPU"}</strong>
            </div>
            <div className="model-row">
              <span>LSTM</span>
              <strong>{model?.lstm ? "Enabled" : "Disabled"}</strong>
            </div>

            <div className="model-ready">
              <CheckCircle2 size={18} />
              Frozen model ready for inference
            </div>
          </div>
        </section>

        <section className="panel">
          <div className="panel-header">
            <div>
              <h3>Recent Predictions</h3>
              <p>Persistent records from the NeuroShield history API</p>
            </div>
            <Database size={20} />
          </div>

          {loading ? (
            <div className="empty">Loading prediction history...</div>
          ) : history.length === 0 ? (
            <div className="empty">No prediction records available.</div>
          ) : (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>ID</th>
                    <th>Threat</th>
                    <th>Confidence</th>
                    <th>Anomaly</th>
                    <th>Risk</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {history.slice(0, 8).map((record) => (
                    <tr key={record.id}>
                      <td>#{record.id}</td>
                      <td>
                        <strong>{record.predicted_class}</strong>
                      </td>
                      <td>{(record.confidence * 100).toFixed(2)}%</td>
                      <td>{Number(record.anomaly_score).toFixed(4)}</td>
                      <td>
                        <span className={`risk ${record.risk_level}`}>
                          {record.risk_level}
                        </span>
                      </td>
                      <td>
                        {record.classification_malicious ? (
                          <span className="malicious">Malicious</span>
                        ) : (
                          <span className="benign">Normal</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </>
    );
  }

  function renderPredictionPage() {
    return (
      <>
        <header className="topbar">
          <div>
            <p className="eyebrow">PREDICTION CENTER</p>
            <h1>Live Monitoring</h1>
            <p className="subtitle">
              Upload CICIDS2017-compatible network traffic for frozen-model inference.
            </p>
          </div>

          <div className="header-status">
            <span className={`live-dot ${backend ? "" : "offline"}`} />
            {backend ? "API Ready" : "API Offline"}
          </div>
        </header>

        <section className="hero-card">
          <div>
            <span className="badge">BATCH INFERENCE</span>
            <h2>Analyze network traffic</h2>
            <p>
              The frozen CICIDS2017 CNN + Autoencoder model will classify each CSV
              row and calculate anomaly and risk levels.
            </p>
          </div>
          <div className="hero-icon">
            <Activity size={54} />
          </div>
        </section>

        <section className="panel upload-panel">
          <div className="panel-header">
            <div>
              <h3>CSV Prediction</h3>
              <p>
                The CSV must contain exactly the 78 frozen CICIDS2017 model features.
              </p>
            </div>
            <Upload size={20} />
          </div>

          <div className="upload-area">
            <input
              id="csv-upload"
              type="file"
              accept=".csv,text/csv"
              onChange={handleFileChange}
            />

            <label htmlFor="csv-upload" className="upload-box">
              <Upload size={32} />
              <strong>
                {selectedFile
                  ? selectedFile.name
                  : "Choose a CICIDS2017 CSV file"}
              </strong>
              <span>
                {selectedFile
                  ? `${(selectedFile.size / 1024 / 1024).toFixed(2)} MB`
                  : "CSV format only"}
              </span>
            </label>

            <button
              className="primary-button"
              onClick={handleBatchPrediction}
              disabled={!selectedFile || batchLoading || !backend}
            >
              {batchLoading ? (
                <>
                  <Activity size={18} />
                  Running Prediction...
                </>
              ) : (
                <>
                  <Zap size={18} />
                  Run Batch Prediction
                </>
              )}
            </button>
          </div>

          {batchError && (
            <div className="error-box">
              <XCircle size={20} />
              <div>
                <strong>Prediction failed</strong>
                <p>{batchError}</p>
              </div>
            </div>
          )}
        </section>

        {batchResult && (
          <>
            <section className="stats-grid">
              <StatCard
                icon={Database}
                title="Total Rows"
                value={batchResult.total_rows}
                detail={`${batchResult.successful_rows} successful`}
              />
              <StatCard
                icon={ShieldAlert}
                title="Malicious"
                value={batchStats.malicious}
                detail={`${batchStats.benign} normal`}
              />
              <StatCard
                icon={AlertTriangle}
                title="High Risk"
                value={batchStats.highRisk}
                detail={`${batchStats.mediumRisk} medium risk`}
              />
              <StatCard
                icon={CheckCircle2}
                title="Failed Rows"
                value={batchResult.failed_rows}
                detail={batchResult.failed_rows === 0 ? "All rows processed" : "Review input data"}
              />
            </section>

            <section className="panel">
              <div className="panel-header">
                <div>
                  <h3>Batch Prediction Results</h3>
                  <p>
                    {batchResult.successful_rows} successful predictions from{" "}
                    {batchResult.total_rows} rows
                  </p>
                </div>
                <Shield size={20} />
              </div>

              {batchResult.predictions.length === 0 ? (
                <div className="empty">
                  No successful predictions were returned.
                </div>
              ) : (
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Row</th>
                        <th>Prediction</th>
                        <th>Confidence</th>
                        <th>Anomaly</th>
                        <th>Risk</th>
                        <th>Status</th>
                        <th>Reason</th>
                      </tr>
                    </thead>
                    <tbody>
                      {batchResult.predictions.map((item) => (
                        <tr key={item.row_index}>
                          <td>#{item.row_index}</td>
                          <td>
                            <strong>{item.predicted_class}</strong>
                          </td>
                          <td>{(item.confidence * 100).toFixed(2)}%</td>
                          <td>{Number(item.anomaly_score).toFixed(4)}</td>
                          <td>
                            <span className={`risk ${item.risk_level}`}>
                              {item.risk_level}
                            </span>
                          </td>
                          <td>
                            {item.classification_malicious ? (
                              <span className="malicious">Malicious</span>
                            ) : (
                              <span className="benign">Normal</span>
                            )}
                          </td>
                          <td>{item.risk_reason}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>
          </>
        )}

        <section className="panel model-panel">
          <div className="panel-header">
            <div>
              <h3>Inference Configuration</h3>
              <p>No training is performed by this page.</p>
            </div>
            <Brain size={20} />
          </div>

          <div className="model-row">
            <span>Dataset</span>
            <strong>{model?.dataset || "CICIDS2017"}</strong>
          </div>
          <div className="model-row">
            <span>Architecture</span>
            <strong>{model?.architecture || "CNN + Autoencoder"}</strong>
          </div>
          <div className="model-row">
            <span>Features</span>
            <strong>{model?.feature_count || 78}</strong>
          </div>
          <div className="model-row">
            <span>Device</span>
            <strong>{model?.device || "CPU"}</strong>
          </div>

          <div className="model-ready">
            <CheckCircle2 size={18} />
            Frozen model used for inference only
          </div>
        </section>
      </>
    );
  }

  function renderHistoryPage() {
    const maliciousCount = history.filter(
      (item) => item.classification_malicious
    ).length;

    const highRiskCount = history.filter(
      (item) => item.risk_level === "high" || item.risk_level === "critical"
    ).length;

    return (
      <>
        <header className="topbar">
          <div>
            <p className="eyebrow">SECURITY OPERATIONS CENTER</p>
            <h1>Prediction History</h1>
            <p className="subtitle">
              Persistent prediction records from the NeuroShield API.
            </p>
          </div>

          <div className="header-status">
            <span className={`status-pill ${backend ? "online" : "offline"}`}>
              <span className="status-dot" />
              {backend ? "API Ready" : "Backend Offline"}
            </span>
          </div>
        </header>

        <section className="hero-card">
          <div>
            <span className="badge">PREDICTION HISTORY</span>
            <h2>Review previous security predictions</h2>
            <p>
              Historical inference results stored by the NeuroShield backend.
            </p>
          </div>
          <div className="hero-icon">
            <Database size={54} />
          </div>
        </section>

        <section className="stats-grid">
          <StatCard
            icon={Database}
            title="Total Records"
            value={history.length}
            detail="Stored predictions"
          />
          <StatCard
            icon={ShieldAlert}
            title="Malicious"
            value={maliciousCount}
            detail="Classified as malicious"
          />
          <StatCard
            icon={AlertTriangle}
            title="High Risk"
            value={highRiskCount}
            detail="High or critical risk"
          />
          <StatCard
            icon={Activity}
            title="Latest"
            value={history.length ? history[0].predicted_class : "—"}
            detail={history.length ? "Most recent prediction" : "No records"}
          />
        </section>

        <section className="panel">
          <div className="panel-header">
            <div>
              <h3>Prediction Records</h3>
              <p>Data returned by GET /history</p>
            </div>
            <Database size={20} />
          </div>

          {history.length === 0 ? (
            <div className="empty">
              No prediction records available.
            </div>
          ) : (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>ID</th>
                    <th>Time</th>
                    <th>Prediction</th>
                    <th>Confidence</th>
                    <th>Anomaly</th>
                    <th>Risk</th>
                    <th>Status</th>
                    <th>Reason</th>
                  </tr>
                </thead>
                <tbody>
                  {history.map((item) => (
                    <tr key={item.id}>
                      <td>#{item.id}</td>
                      <td>
                        {item.created_at
                          ? new Date(item.created_at).toLocaleString()
                          : "—"}
                      </td>
                      <td>
                        <strong>{item.predicted_class || "—"}</strong>
                      </td>
                      <td>
                        {typeof item.confidence === "number"
                          ? `${(item.confidence * 100).toFixed(1)}%`
                          : "—"}
                      </td>
                      <td>
                        {typeof item.anomaly_score === "number"
                          ? item.anomaly_score.toFixed(4)
                          : "—"}
                      </td>
                      <td>
                        <span className={`risk-badge ${item.risk_level || "low"}`}>
                          {item.risk_level || "unknown"}
                        </span>
                      </td>
                      <td>
                        {item.classification_malicious ? "Malicious" : "Normal"}
                      </td>
                      <td>{item.risk_reason || "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </>
    );
  }

  function renderAnalyticsPage() {
    const total = history.length;
    const malicious = history.filter(item => item.classification_malicious).length;
    const benign = total - malicious;

    const riskData = ["low", "medium", "high", "critical"].map(level => ({
      name: level.toUpperCase(),
      count: history.filter(item => (item.risk_level || "").toLowerCase() === level).length,
    }));

    const classCounts = {};
    history.forEach(item => {
      const name = item.predicted_class || "Unknown";
      classCounts[name] = (classCounts[name] || 0) + 1;
    });

    const classData = Object.entries(classCounts)
      .map(([name, count]) => ({ name, count }))
      .sort((a, b) => b.count - a.count);

    const confidenceValues = history
      .filter(item => Number.isFinite(Number(item.confidence)))
      .map(item => Number(item.confidence));

    const anomalyValues = history
      .filter(item => Number.isFinite(Number(item.anomaly_score)))
      .map(item => Number(item.anomaly_score));

    const average = values => values.length
      ? values.reduce((sum, value) => sum + value, 0) / values.length
      : null;

    const avgConfidence = average(confidenceValues);
    const avgAnomaly = average(anomalyValues);

    const predictionData = [
      { name: "BENIGN", count: benign },
      { name: "MALICIOUS", count: malicious },
    ];

    return (
      <>
        <header className="topbar">
          <div>
            <p className="eyebrow">SECURITY OPERATIONS CENTER</p>
            <h1>Security Analytics</h1>
            <p className="subtitle">Analytics calculated from stored prediction history.</p>
          </div>
          <div className="header-status">
            <span className={`status-pill ${backend ? "online" : "offline"}`}>
              <span className="status-dot" />
              {backend ? "API Ready" : "Backend Offline"}
            </span>
          </div>
        </header>

        <section className="hero-card">
          <div>
            <span className="badge">SECURITY ANALYTICS</span>
            <h2>Prediction intelligence overview</h2>
            <p>Live calculations from actual NeuroShield prediction records. No estimated or fabricated metrics.</p>
          </div>
          <div className="hero-icon"><BarChart3 size={54} /></div>
        </section>

        <section className="stats-grid">
          <StatCard icon={Database} title="Total Predictions" value={total} detail="Stored records" />
          <StatCard icon={ShieldAlert} title="Malicious" value={malicious} detail="Malicious classifications" />
          <StatCard icon={Gauge} title="Average Confidence" value={avgConfidence === null ? "—" : `${(avgConfidence * 100).toFixed(2)}%`} detail="Across available records" />
          <StatCard icon={Activity} title="Average Anomaly" value={avgAnomaly === null ? "—" : avgAnomaly.toFixed(4)} detail="Reconstruction anomaly score" />
        </section>


        <section className="panel">
          <div className="panel-header">
            <div>
              <h3>Current Model ? CICIDS2017 Test Performance</h3>
              <p>Verified read-only evaluation of the frozen API checkpoint on 423,351 real test rows.</p>
            </div>
            <Brain size={20} />
          </div>

          <div className="stats-grid">
            <StatCard
              icon={Gauge}
              title="Accuracy"
              value="61.45%"
              detail="Current CICIDS2017 test set"
            />
            <StatCard
              icon={Gauge}
              title="Precision"
              value="31.85%"
              detail="Attack classification precision"
            />
            <StatCard
              icon={ShieldAlert}
              title="Recall"
              value="83.97%"
              detail="Attack detection recall"
            />
            <StatCard
              icon={Activity}
              title="F1 Score"
              value="46.18%"
              detail="Binary BENIGN vs ATTACK"
            />
            <StatCard
              icon={ShieldAlert}
              title="False Positive Rate"
              value="44.07%"
              detail="BENIGN classified as attack"
            />
            <StatCard
              icon={Gauge}
              title="Balanced Accuracy"
              value="69.95%"
              detail="Mean class recall"
            />
            <StatCard
              icon={Database}
              title="Test Samples"
              value="423,351"
              detail="Real CICIDS2017 test rows"
            />
          </div>

          <div className="panel-header" style={{ marginTop: "24px" }}>
            <div>
              <h3>Confusion Matrix</h3>
              <p>Current CICIDS2017 test evaluation</p>
            </div>
          </div>

          <div className="stats-grid">
            <StatCard
              icon={ShieldAlert}
              title="True Negatives"
              value="190,145"
              detail="Correct BENIGN predictions"
            />
            <StatCard
              icon={ShieldAlert}
              title="False Positives"
              value="149,820"
              detail="BENIGN predicted as attack"
            />
            <StatCard
              icon={Activity}
              title="False Negatives"
              value="13,368"
              detail="Attacks predicted as BENIGN"
            />
            <StatCard
              icon={ShieldAlert}
              title="True Positives"
              value="70,018"
              detail="Correct attack predictions"
            />
          </div>
        </section>

        <section className="panel">
          <div className="panel-header">
            <div>
              <h3>Zero-Day Evaluation ? DoS Hulk</h3>
              <p>Separate held-out true zero-day experiment. Not the current API checkpoint.</p>
            </div>
            <ShieldAlert size={20} />
          </div>

          <div className="stats-grid">
            <StatCard
              icon={Gauge}
              title="Accuracy"
              value="89.90%"
              detail="Zero-day experiment"
            />
            <StatCard
              icon={Gauge}
              title="Precision"
              value="6.60%"
              detail="Zero-day experiment"
            />
            <StatCard
              icon={ShieldAlert}
              title="Recall"
              value="0.71%"
              detail="DoS Hulk detection"
            />
            <StatCard
              icon={Activity}
              title="F1 Score"
              value="1.28%"
              detail="Zero-day experiment"
            />
            <StatCard
              icon={ShieldAlert}
              title="False Positive Rate"
              value="1.02%"
              detail="BENIGN false alarms"
            />
            <StatCard
              icon={Gauge}
              title="Balanced Accuracy"
              value="49.84%"
              detail="Zero-day experiment"
            />
          </div>
        </section>

        {total === 0 ? (
          <section className="panel">
            <div className="empty">No prediction history is available yet. Run a prediction to populate analytics.</div>
          </section>
        ) : (
          <>
            <section className="content-grid">
              <div className="panel">
                <div className="panel-header">
                  <div><h3>Prediction Distribution</h3><p>Benign versus malicious records</p></div>
                  <Activity size={20} />
                </div>
                <div className="chart">
                  <ResponsiveContainer width="100%" height={280}>
                    <BarChart data={predictionData}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="name" />
                      <YAxis allowDecimals={false} />
                      <Tooltip />
                      <Bar dataKey="count" name="Predictions" fill="#38bdf8" radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="panel">
                <div className="panel-header">
                  <div><h3>Risk Distribution</h3><p>Records grouped by risk level</p></div>
                  <ShieldAlert size={20} />
                </div>
                <div className="chart">
                  <ResponsiveContainer width="100%" height={280}>
                    <BarChart data={riskData}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="name" />
                      <YAxis allowDecimals={false} />
                      <Tooltip />
                      <Bar dataKey="count" name="Records" fill="#a78bfa" radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </section>

            <section className="panel">
              <div className="panel-header">
                <div><h3>Attack Class Distribution</h3><p>Actual predicted class counts</p></div>
                <Shield size={20} />
              </div>
              <div className="chart">
                <ResponsiveContainer width="100%" height={300}>
                  <BarChart data={classData}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis dataKey="name" interval={0} angle={-15} textAnchor="end" height={65} />
                    <YAxis allowDecimals={false} />
                    <Tooltip />
                    <Bar dataKey="count" name="Predictions" fill="#34d399" radius={[6, 6, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </section>
          </>
        )}
      </>
    );
  }
  function renderModelsPage() {
    return (
      <>
        <header className="topbar">
          <div>
            <p className="eyebrow">MODEL OPERATIONS</p>
            <h1>Model Information</h1>
            <p className="subtitle">
              Read-only information about the currently loaded NeuroShield inference model.
            </p>
          </div>

          <div className="header-status">
            <span className={`status-pill ${backend ? "online" : "offline"}`}>
              <span className="status-dot" />
              {backend ? "API Ready" : "Backend Offline"}
            </span>
          </div>
        </header>

        <section className="hero-card">
          <div>
            <span className="badge">FROZEN MODEL</span>
            <h2>NeuroShield inference model</h2>
            <p>
              This page displays model status only. No training, checkpoint replacement,
              or model modification is performed from the dashboard.
            </p>
          </div>

          <div className="hero-icon">
            <Brain size={54} />
          </div>
        </section>

        <section className="stats-grid">
          <StatCard
            icon={CheckCircle2}
            title="Model Status"
            value={model?.loaded ? "LOADED" : "NOT LOADED"}
            detail="Current API model state"
          />

          <StatCard
            icon={Database}
            title="Dataset"
            value={model?.dataset || "CICIDS2017"}
            detail="Loaded inference dataset"
          />

          <StatCard
            icon={Brain}
            title="Architecture"
            value={model?.architecture || "CNN + Autoencoder"}
            detail="Active model architecture"
          />

          <StatCard
            icon={Activity}
            title="Features"
            value={model?.feature_count || 78}
            detail="Expected input features"
          />
        </section>

        <section className="content-grid">
          <section className="panel">
            <div className="panel-header">
              <div>
                <h3>Model Configuration</h3>
                <p>Current configuration reported by the FastAPI model status endpoint.</p>
              </div>
              <Brain size={20} />
            </div>

            <div className="model-info">
              <div className="model-row">
                <span>Dataset</span>
                <strong>{model?.dataset || "CICIDS2017"}</strong>
              </div>

              <div className="model-row">
                <span>Architecture</span>
                <strong>{model?.architecture || "CNN + Autoencoder"}</strong>
              </div>

              <div className="model-row">
                <span>Feature Count</span>
                <strong>{model?.feature_count || 78}</strong>
              </div>

              <div className="model-row">
                <span>Device</span>
                <strong>{model?.device || "CPU"}</strong>
              </div>

              <div className="model-row">
                <span>LSTM</span>
                <strong>{model?.lstm ? "Enabled" : "Disabled"}</strong>
              </div>

              <div className="model-row">
                <span>Feature Order</span>
                <strong>{model?.feature_order_verified ? "Verified" : "Not reported"}</strong>
              </div>

              <div className="model-row">
                <span>Preprocessing</span>
                <strong>{model?.preprocessing || "Checkpoint statistics"}</strong>
              </div>
            </div>
          </section>

          <section className="panel">
            <div className="panel-header">
              <div>
                <h3>Inference Safety</h3>
                <p>Protection of the frozen AI/research core.</p>
              </div>
              <Shield size={20} />
            </div>

            <div className="model-ready">
              <CheckCircle2 size={18} />
              Frozen model used for inference only
            </div>

            <div className="model-info">
              <div className="model-row">
                <span>Training</span>
                <strong>Disabled</strong>
              </div>

              <div className="model-row">
                <span>Checkpoint Modification</span>
                <strong>Disabled</strong>
              </div>

              <div className="model-row">
                <span>Dataset Modification</span>
                <strong>Disabled</strong>
              </div>

              <div className="model-row">
                <span>Dashboard Mode</span>
                <strong>Read-only</strong>
              </div>
            </div>
          </section>
        </section>

        <section className="panel">
          <div className="panel-header">
            <div>
              <h3>Checkpoint</h3>
              <p>Path reported by the loaded model status, when available.</p>
            </div>
            <Database size={20} />
          </div>

          <div className="model-path">
            {model?.checkpoint || model?.checkpoint_path || "Checkpoint path not reported by API"}
          </div>
        </section>
      </>
    );
  }
  function renderThreatsPage() {
    const threats = history.filter(
      (item) =>
        item.classification_malicious === true ||
        item.risk_level === "high" ||
        item.risk_level === "critical"
    );

    const criticalCount = threats.filter(
      (item) => item.risk_level === "critical"
    ).length;

    const highCount = threats.filter(
      (item) => item.risk_level === "high"
    ).length;

    return (
      <>
        <header className="topbar">
          <div>
            <p className="eyebrow">SECURITY OPERATIONS CENTER</p>
            <h1>Threat Monitoring</h1>
            <p className="subtitle">
              Detected malicious and high-risk prediction events.
            </p>
          </div>
          <div className="header-status">
            <span className={`status-pill ${backend ? "online" : "offline"}`}>
              <span className="status-dot" />
              {backend ? "API Ready" : "Backend Offline"}
            </span>
          </div>
        </header>

        <section className="hero-card">
          <div>
            <span className="badge">THREAT INTELLIGENCE</span>
            <h2>Network threat overview</h2>
            <p>
              Threat records are derived from actual stored NeuroShield predictions.
            </p>
          </div>
          <div className="hero-icon">
            <ShieldAlert size={54} />
          </div>
        </section>

        <section className="stats-grid">
          <StatCard
            icon={ShieldAlert}
            title="Total Threats"
            value={threats.length}
            detail="Malicious or high-risk records"
          />
          <StatCard
            icon={AlertTriangle}
            title="Critical"
            value={criticalCount}
            detail="Critical-risk records"
          />
          <StatCard
            icon={Shield}
            title="High Risk"
            value={highCount}
            detail="High-risk records"
          />
          <StatCard
            icon={Database}
            title="All Predictions"
            value={history.length}
            detail="Records examined"
          />
        </section>

        <section className="panel">
          <div className="panel-header">
            <div>
              <h3>Detected Threat Records</h3>
              <p>Source: existing GET /history records</p>
            </div>
            <ShieldAlert size={20} />
          </div>

          {threats.length === 0 ? (
            <div className="empty">
              No malicious or high-risk records found in the available prediction history.
            </div>
          ) : (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>ID</th>
                    <th>Time</th>
                    <th>Predicted Attack</th>
                    <th>Confidence</th>
                    <th>Anomaly Score</th>
                    <th>Risk</th>
                    <th>Reason</th>
                  </tr>
                </thead>
                <tbody>
                  {threats.map((item) => (
                    <tr key={item.id}>
                      <td>#{item.id}</td>
                      <td>
                        {item.created_at
                          ? new Date(item.created_at).toLocaleString()
                          : "—"}
                      </td>
                      <td>
                        <strong>{item.predicted_class || "Unknown"}</strong>
                      </td>
                      <td>
                        {typeof item.confidence === "number"
                          ? `${(item.confidence * 100).toFixed(1)}%`
                          : "—"}
                      </td>
                      <td>
                        {typeof item.anomaly_score === "number"
                          ? item.anomaly_score.toFixed(4)
                          : "—"}
                      </td>
                      <td>
                        <span className={`risk-badge ${item.risk_level || "unknown"}`}>
                          {item.risk_level || "unknown"}
                        </span>
                      </td>
                      <td>{item.risk_reason || "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </>
    );
  }

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-logo">
            <Shield size={25} />
          </div>
          <div>
            <strong>NeuroShield</strong>
            <small>AI Security Platform</small>
          </div>
        </div>

        <nav>
          <button
            className={`nav-item ${page === "dashboard" ? "active" : ""}`}
            onClick={() => setPage("dashboard")}
          >
            <Gauge size={19} />
            Dashboard
          </button>

          <button
            className={`nav-item ${page === "prediction" ? "active" : ""}`}
            onClick={() => setPage("prediction")}
          >
            <Activity size={19} />
            Live Monitoring
          </button>

          <button
            className={`nav-item ${page === "threats" ? "active" : ""}`}
            onClick={() => setPage("threats")}
          >
            <ShieldAlert size={19} />
            Threats
          </button>

          <button
            className={`nav-item ${page === "analytics" ? "active" : ""}`}
            onClick={() => setPage("analytics")}
          >
            <BarChart3 size={19} />
            Analytics
          </button>

          <button
            className={`nav-item ${page === "history" ? "active" : ""}`}
            onClick={() => setPage("history")}
          >
            <Database size={19} />
            Prediction History
          </button>

          <button
            className={`nav-item ${page === "models" ? "active" : ""}`}
            onClick={() => setPage("models")}
          >
            <Brain size={19} />
            Models
          </button>
        </nav>

        <div className="sidebar-status">
          <div className={`status-dot ${backend ? "online" : "offline"}`} />
          <div>
            <strong>{backend ? "Backend Online" : "Backend Offline"}</strong>
            <small>FastAPI service</small>
          </div>
        </div>
      </aside>

      <main className="main">
        {page === "models"
          ? renderModelsPage()
          : page === "analytics"
            ? renderAnalyticsPage()
            : page === "dashboard"
          ? renderDashboard()
          : page === "prediction"
            ? renderPredictionPage()
            : page === "history"
              ? renderHistoryPage()
              : renderThreatsPage()}

        <footer>
          NeuroShield • CNN + Autoencoder • CICIDS2017 • Offline/API inference
        </footer>
      </main>
    </div>
  );
}

export default App;











