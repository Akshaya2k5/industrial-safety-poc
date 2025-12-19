import React, { useState } from "react";
import axios from "axios";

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
    const response = await axios.get(`${backendURL}/alerts`);
    setAlerts(response.data);
  };

  return (
    <div style={{ padding: "30px", fontFamily: "Arial" }}>
      <h1>🏭 AI-Driven Industrial Safety Dashboard</h1>

      <h3>Input Industrial Parameters</h3>
      <input name="pressure" placeholder="Pressure" onChange={handleChange} />
      <br /><br />
      <input name="temperature" placeholder="Temperature" onChange={handleChange} />
      <br /><br />
      <input
        name="maintenance_delay_days"
        placeholder="Maintenance Delay (days)"
        onChange={handleChange}
      />
      <br /><br />
      <input
        name="previous_failures"
        placeholder="Previous Failures"
        onChange={handleChange}
      />
      <br /><br />

      <button onClick={predictRisk}>Predict Risk</button>
      <button onClick={detectAnomaly} style={{ marginLeft: "10px" }}>
        Detect Anomaly
      </button>
      <button onClick={fetchAlerts} style={{ marginLeft: "10px" }}>
        View Alerts
      </button>

      <hr />

      {riskResult && (
        <>
          <h3>Risk Prediction</h3>
          <p>
            <b>Risk Level:</b>{" "}
            <span style={{
              color:
                riskResult.risk_level === "HIGH"
                  ? "red"
                  : riskResult.risk_level === "MEDIUM"
                    ? "orange"
                    : "green",
              fontWeight: "bold"
            }}>
              {riskResult.risk_level}
            </span>
          </p>
          <p><b>Risk Probability:</b> {riskResult.risk_probability}</p>

          <h4>Explanation</h4>
          <ul>
            {riskResult.explanation &&
              Object.entries(riskResult.explanation).map(([key, value]) => (
                <li key={key}>
                  <b>{key}</b> → Current: {value.value},
                  Baseline: {value.baseline},
                  Difference: {value.difference} ({value.difference_percent})
                </li>
              ))}
          </ul>
        </>
      )}

      {anomalyResult && (
        <>
          <h3>Anomaly Detection</h3>
          <p><b>Status:</b> {anomalyResult.anomaly_status}</p>
          <p><b>Score:</b> {anomalyResult.anomaly_score}</p>
        </>
      )}

      {alerts.length > 0 && (
        <>
          <h3>Active Alerts</h3>
          <ul>
            {alerts.map((alert) => (
              <li key={alert.id}>
                <b>{alert.severity}</b> — {alert.message}
              </li>
            ))}
          </ul>
        </>
      )}
    </div>
  );
}

export default App;
