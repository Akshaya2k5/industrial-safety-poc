from fastapi.middleware.cors import CORSMiddleware

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Dict, Any, List
from contextlib import asynccontextmanager
from datetime import datetime
import uuid

try:
    from risk_model import initialize_model, get_risk_predictor
    from anomaly import initialize_detector, get_anomaly_detector
except ImportError:
    # Fallback for when running from project root
    from backend.risk_model import initialize_model, get_risk_predictor
    from backend.anomaly import initialize_detector, get_anomaly_detector

# Global predictor and detector instances
predictor = None
detector = None

# Alert storage (in-memory for PoC)
alerts: List[Dict[str, Any]] = []


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and cleanup resources on app startup/shutdown"""
    global predictor, detector
    # Initialize the risk prediction model on startup
    try:
        predictor = initialize_model(train_if_needed=True)
        print("Risk prediction model initialized successfully")
    except Exception as e:
        print(f"Warning: Failed to initialize risk prediction model: {e}")
        predictor = None
    
    # Initialize the anomaly detection model on startup
    try:
        detector = initialize_detector(train_if_needed=True)
        print("Anomaly detection model initialized successfully")
    except Exception as e:
        print(f"Warning: Failed to initialize anomaly detection model: {e}")
        detector = None
    
    yield
    # Cleanup (if needed) on shutdown
    predictor = None
    detector = None


app = FastAPI(
    title="AI-Driven Industrial Safety PoC",
    description="API for predicting industrial accident risk and detecting anomalies using machine learning",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request model
class RiskPredictionRequest(BaseModel):
    """Request model for risk prediction"""
    pressure: float = Field(..., description="Pressure reading", ge=0)
    temperature: float = Field(..., description="Temperature reading", ge=0)
    maintenance_delay_days: float = Field(..., description="Days since last maintenance", ge=0)
    previous_failures: int = Field(..., description="Number of previous failures", ge=0)
    
    class Config:
        json_schema_extra = {
            "example": {
                "pressure": 85,
                "temperature": 450,
                "maintenance_delay_days": 10,
                "previous_failures": 1
            }
        }


# Response models
class FeatureContribution(BaseModel):
    """Feature contribution details"""
    value: float
    baseline: float
    difference: float
    difference_percent: float


class RiskPredictionResponse(BaseModel):
    """Response model for risk prediction"""
    risk_probability: float = Field(..., description="Risk probability (0 to 1)", ge=0, le=1)
    risk_level: str = Field(..., description="Risk level: Low, Medium, or High")
    explanation: Dict[str, FeatureContribution] = Field(..., description="Feature contributions for explainability")
    
    class Config:
        json_schema_extra = {
            "example": {
                "risk_probability": 0.42,
                "risk_level": "Medium",
                "explanation": {
                    "pressure": {
                        "value": 85.0,
                        "baseline": 80.0,
                        "difference": 5.0,
                        "difference_percent": 6.25
                    },
                    "temperature": {
                        "value": 450.0,
                        "baseline": 435.0,
                        "difference": 15.0,
                        "difference_percent": 3.45
                    },
                    "maintenance_delay_days": {
                        "value": 10.0,
                        "baseline": 11.3,
                        "difference": -1.3,
                        "difference_percent": -11.5
                    },
                    "previous_failures": {
                        "value": 1.0,
                        "baseline": 1.0,
                        "difference": 0.0,
                        "difference_percent": 0.0
                    }
                }
            }
        }


# Anomaly detection request model
class AnomalyDetectionRequest(BaseModel):
    """Request model for anomaly detection"""
    pressure: float = Field(..., description="Pressure reading", ge=0)
    temperature: float = Field(..., description="Temperature reading", ge=0)
    
    class Config:
        json_schema_extra = {
            "example": {
                "pressure": 85,
                "temperature": 450
            }
        }


# Anomaly detection response model
class AnomalyDetectionResponse(BaseModel):
    """Response model for anomaly detection"""
    anomaly_score: float = Field(..., description="Anomaly score (negative values indicate anomalies)")
    anomaly_status: str = Field(..., description="Anomaly status: NORMAL or ANOMALY")
    
    class Config:
        json_schema_extra = {
            "example": {
                "anomaly_score": -0.4584,
                "anomaly_status": "NORMAL"
            }
        }


# Alert models
class Alert(BaseModel):
    """Alert model for inspectors and regulators"""
    id: str = Field(..., description="Unique alert identifier")
    timestamp: str = Field(..., description="Alert creation timestamp")
    message: str = Field(..., description="Alert message")
    severity: str = Field(..., description="Alert severity: HIGH or MEDIUM")
    recommended_action: str = Field(..., description="Recommended action to address the alert")
    alert_type: str = Field(..., description="Type of alert: RISK or ANOMALY")
    details: Dict[str, Any] = Field(default_factory=dict, description="Additional alert details")
    
    class Config:
        json_schema_extra = {
            "example": {
                "id": "alert-123",
                "timestamp": "2024-01-15T10:30:00",
                "message": "High accident risk detected: Risk probability is 93%",
                "severity": "HIGH",
                "recommended_action": "Immediately shut down equipment and conduct safety inspection. Review maintenance schedule and previous failure history.",
                "alert_type": "RISK",
                "details": {
                    "risk_probability": 0.93,
                    "risk_level": "High"
                }
            }
        }


def generate_alert(
    alert_type: str,
    message: str,
    severity: str,
    recommended_action: str,
    details: Dict[str, Any] = None
) -> Dict[str, Any]:
    """
    Generate and store an alert
    
    Args:
        alert_type: Type of alert (RISK or ANOMALY)
        message: Alert message
        severity: Alert severity (HIGH or MEDIUM)
        recommended_action: Recommended action
        details: Additional alert details
    
    Returns:
        Generated alert dictionary
    """
    alert = {
        "id": f"alert-{uuid.uuid4().hex[:8]}",
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "message": message,
        "severity": severity,
        "recommended_action": recommended_action,
        "alert_type": alert_type,
        "details": details or {}
    }
    alerts.append(alert)
    return alert


def generate_risk_alert(risk_level: str, risk_probability: float, input_data: Dict[str, Any]) -> Dict[str, Any]:
    """Generate alert for high risk prediction"""
    if risk_level == "HIGH":
        message = f"High accident risk detected: Risk probability is {risk_probability:.1%}"
        severity = "HIGH"
        
        # Generate recommended actions based on input data
        actions = []
        if input_data.get("maintenance_delay_days", 0) > 15:
            actions.append("Schedule immediate maintenance - maintenance delay is high")
        if input_data.get("previous_failures", 0) > 1:
            actions.append("Review previous failure history and root causes")
        if input_data.get("pressure", 0) > 90:
            actions.append("Monitor pressure levels closely - current reading is elevated")
        if input_data.get("temperature", 0) > 480:
            actions.append("Monitor temperature levels closely - current reading is elevated")
        
        if not actions:
            actions.append("Conduct comprehensive safety inspection")
        
        recommended_action = "Immediately shut down equipment and conduct safety inspection. " + " ".join(actions)
        
        return generate_alert(
            alert_type="RISK",
            message=message,
            severity=severity,
            recommended_action=recommended_action,
            details={
                "risk_probability": risk_probability,
                "risk_level": risk_level,
                "input_data": input_data
            }
        )
    return None


def generate_anomaly_alert(anomaly_status: str, anomaly_score: float, input_data: Dict[str, Any]) -> Dict[str, Any]:
    """Generate alert for anomaly detection"""
    if anomaly_status == "ANOMALY":
        message = f"Anomaly detected in equipment readings: Pressure={input_data.get('pressure')}, Temperature={input_data.get('temperature')}"
        severity = "HIGH" if abs(anomaly_score) > 0.5 else "MEDIUM"
        
        # Generate recommended actions based on readings
        actions = []
        if input_data.get("pressure", 0) > 95:
            actions.append("Pressure is critically high - reduce pressure immediately")
        elif input_data.get("pressure", 0) < 60:
            actions.append("Pressure is unusually low - check for leaks or system issues")
        
        if input_data.get("temperature", 0) > 500:
            actions.append("Temperature is critically high - initiate cooling procedures")
        elif input_data.get("temperature", 0) < 350:
            actions.append("Temperature is unusually low - check heating systems")
        
        if not actions:
            actions.append("Investigate anomalous readings - equipment behavior is outside normal parameters")
        
        recommended_action = "Immediately investigate and address the anomaly. " + " ".join(actions) + " Notify safety inspector."
        
        return generate_alert(
            alert_type="ANOMALY",
            message=message,
            severity=severity,
            recommended_action=recommended_action,
            details={
                "anomaly_score": anomaly_score,
                "anomaly_status": anomaly_status,
                "input_data": input_data
            }
        )
    return None


@app.get("/health")
def health_check():
    """Health check endpoint"""
    return {
        "status": "Backend is running",
        "risk_model_loaded": predictor is not None and predictor.is_trained,
        "anomaly_model_loaded": detector is not None and detector.is_trained,
        "active_alerts": len(alerts)
    }


@app.post("/predict-risk", response_model=RiskPredictionResponse)
def predict_risk(request: RiskPredictionRequest):
    """
    Predict industrial accident risk based on equipment parameters.
    
    - **pressure**: Current pressure reading
    - **temperature**: Current temperature reading
    - **maintenance_delay_days**: Days since last maintenance
    - **previous_failures**: Number of previous failures
    
    Returns risk probability (0-1), risk level, and feature contributions for explainability.
    """
    if predictor is None or not predictor.is_trained:
        raise HTTPException(
            status_code=503,
            detail="Risk prediction model is not available. Please ensure the model is trained."
        )
    
    try:
        # Convert request to dictionary
        input_data = {
            "pressure": request.pressure,
            "temperature": request.temperature,
            "maintenance_delay_days": request.maintenance_delay_days,
            "previous_failures": request.previous_failures
        }
        
        # Get prediction
        result = predictor.predict_risk(input_data)
        
        # Generate alert if risk level is HIGH
        if result["risk_level"] == "HIGH":
            generate_risk_alert(
                risk_level=result["risk_level"],
                risk_probability=result["risk_probability"],
                input_data=input_data
            )
        
        # Format feature contributions for response
        explanation = {}
        for feature, contrib in result["feature_contributions"].items():
            explanation[feature] = FeatureContribution(**contrib)
        
        # Return response
        return RiskPredictionResponse(
            risk_probability=result["risk_probability"],
            risk_level=result["risk_level"],
            explanation=explanation
        )
    
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.post("/detect-anomaly", response_model=AnomalyDetectionResponse)
def detect_anomaly(request: AnomalyDetectionRequest):
    """
    Detect anomalies in pressure and temperature readings.
    
    - **pressure**: Current pressure reading
    - **temperature**: Current temperature reading
    
    Returns anomaly score and status (NORMAL or ANOMALY).
    Negative anomaly scores indicate anomalies, with more negative values indicating higher anomaly severity.
    """
    if detector is None or not detector.is_trained:
        raise HTTPException(
            status_code=503,
            detail="Anomaly detection model is not available. Please ensure the model is trained."
        )
    
    try:
        # Convert request to dictionary
        input_data = {
            "pressure": request.pressure,
            "temperature": request.temperature
        }
        
        # Get anomaly detection result
        result = detector.detect_anomaly(input_data)
        
        # Generate alert if anomaly is detected
        if result["anomaly_status"] == "ANOMALY":
            generate_anomaly_alert(
                anomaly_status=result["anomaly_status"],
                anomaly_score=result["anomaly_score"],
                input_data=input_data
            )
        
        # Return response
        return AnomalyDetectionResponse(
            anomaly_score=result["anomaly_score"],
            anomaly_status=result["anomaly_status"]
        )
    
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Anomaly detection error: {str(e)}")


@app.get("/alerts", response_model=List[Alert])
def get_alerts(severity: str = None, alert_type: str = None):
    """
    Get active alerts for inspectors and regulators.
    
    - **severity**: Filter by severity (HIGH or MEDIUM). If not provided, returns all alerts.
    - **alert_type**: Filter by alert type (RISK or ANOMALY). If not provided, returns all alerts.
    
    Returns list of active alerts sorted by timestamp (most recent first).
    """
    filtered_alerts = alerts.copy()
    
    # Filter by severity if provided
    if severity:
        filtered_alerts = [a for a in filtered_alerts if a.get("severity") == severity.upper()]
    
    # Filter by alert_type if provided
    if alert_type:
        filtered_alerts = [a for a in filtered_alerts if a.get("alert_type") == alert_type.upper()]
    
    # Sort by timestamp (most recent first)
    filtered_alerts.sort(key=lambda x: x.get("timestamp", ""), reverse=True)
    
    return [Alert(**alert) for alert in filtered_alerts]
