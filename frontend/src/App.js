import React, { useState } from "react";
import axios from "axios";
import "./App.css";

function App() {
  const [formData, setFormData] = useState({
    pressure: "",
    temperature: "",
    maintenance_delay_days: "",
    previous_failures: "",
  });

  const [riskResult, setRiskResult] = useState(null);
  const [anomalyResult, setAnomalyResult] = useState(null);
  const [alerts, setAlerts] = useState([]);
  const [showAlerts, setShowAlerts] = useState(false);


  const backendURL = "http://127.0.0.1:8000";

  const handleChange = (e) => {
    setFormData({ ...formData, [e.target.name]: e.target.value });
  };

  const predictRisk = async () => {
    const response = await axios.post(`${backendURL}/predict-risk`, {
      pressure: Number(formData.pressure),
      temperature: Number(formData.temperature),
      maintenance_delay_days: Number(formData.maintenance_delay_days),
      previous_failures: Number(formData.previous_failures),
    });
    setRiskResult(response.data);
  };

  const detectAnomaly = async () => {
    const response = await axios.post(`${backendURL}/detect-anomaly`, {
      pressure: Number(formData.pressure),
      temperature: Number(formData.temperature),
    });
    setAnomalyResult(response.data);
  };

  const fetchAlerts = async () => {
    try {
      const response = await axios.get(`${backendURL}/alerts`);
      setAlerts(response.data);
      setShowAlerts(true);
    } catch (error) {
      console.error("Error fetching alerts", error);
    }
  };


  return (
    <div className="container">
      <h1>🏭 AI-Driven Industrial Safety Dashboard</h1>

      <div className="card">
        <h3>Industrial Parameters</h3>
        <input name="pressure" placeholder="Pressure" onChange={handleChange} />
        <input name="temperature" placeholder="Temperature" onChange={handleChange} />
        <input
          name="maintenance_delay_days"
          placeholder="Maintenance Delay (days)"
          onChange={handleChange}
        />
        <input
          name="previous_failures"
          placeholder="Previous Failures"
          onChange={handleChange}
        />

        <button onClick={predictRisk}>Predict Risk</button>
        <button onClick={detectAnomaly}>Detect Anomaly</button>
        <button onClick={fetchAlerts}>View Alerts</button>
      </div>

      {riskResult && (
        <div className="card">
          <h3>Risk Prediction</h3>
          <p>
            <b>Risk Level:</b>{" "}
            <span
              className={
                riskResult.risk_level === "HIGH"
                  ? "badge-high"
                  : riskResult.risk_level === "MEDIUM"
                    ? "badge-medium"
                    : "badge-low"
              }
            >
              {riskResult.risk_level}
            </span>
          </p>
          <p><b>Risk Probability:</b> {riskResult.risk_probability}</p>

          <h4>Explanation</h4>
          <ul>
            {Object.entries(riskResult.explanation || {}).map(([key, value]) => (
              <li key={key}>
                <b>{key}</b>: {value.difference_percent} deviation from baseline
              </li>
            ))}
          </ul>
        </div>
      )}

      {anomalyResult && (
        <div className="card">
          <h3>Anomaly Detection</h3>
          <p><b>Status:</b> {anomalyResult.anomaly_status}</p>
          <p><b>Score:</b> {anomalyResult.anomaly_score}</p>
        </div>
      )}

      {showAlerts && (
        <div className="card">
          <h3>Active Alerts</h3>

          {alerts.length === 0 ? (
            <p>No active alerts</p>
          ) : (
            alerts.map((alert) => (
              <div
                key={alert.id}
                className={`alert ${alert.severity === "HIGH" ? "alert-high" : "alert-medium"
                  }`}
                style={{ marginBottom: "10px" }}
              >
                <p><b>Type:</b> {alert.alert_type}</p>
                <p><b>Severity:</b> {alert.severity}</p>
                <p><b>Message:</b> {alert.message}</p>
                <p><b>Recommended Action:</b> {alert.recommended_action}</p>
                <p style={{ fontSize: "12px", color: "gray" }}>
                  {new Date(alert.timestamp).toLocaleString()}
                </p>
              </div>
            ))
          )}
        </div>
      )}

    </div>
  );

}

export default App;
