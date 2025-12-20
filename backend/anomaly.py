"""
Simple Anomaly Detection Module for Industrial Safety PoC
Uses Isolation Forest for detecting anomalies in pressure and temperature readings
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
import joblib
import os
from pathlib import Path


class AnomalyDetector:
    """Simple anomaly detection for industrial safety using Isolation Forest"""
    
    def __init__(self, model_path: str = None):
        self.model = None
        # Get project root (parent of backend directory)
        project_root = Path(__file__).parent.parent
        if model_path is None:
            model_path = project_root / "backend" / "models" / "anomaly_model.pkl"
        else:
            model_path = Path(model_path)
        self.model_path = str(model_path)
        self.project_root = project_root
        self.feature_names = ['pressure', 'temperature']
        self.is_trained = False
        
    def load_data(self, csv_path: str = None) -> pd.DataFrame:
        """Load historical industrial safety data"""
        if csv_path is None:
            csv_path = self.project_root / "data" / "sample_industrial_data.csv"
        else:
            csv_path = Path(csv_path)
            if not csv_path.is_absolute():
                csv_path = self.project_root / csv_path
        
        if not csv_path.exists():
            raise FileNotFoundError(f"Data file not found: {csv_path}")
        
        df = pd.read_csv(csv_path)
        print(f"Loaded {len(df)} records from {csv_path}")
        return df
    
    def train(self, csv_path: str = None, contamination: float = 0.1, random_state: int = 42):
        """
        Train the anomaly detection model
        
        Args:
            csv_path: Path to training data CSV
            contamination: Expected proportion of anomalies (0.0 to 0.5)
            random_state: Random seed for reproducibility
        """
        # Load data
        df = self.load_data(csv_path)
        
        # Prepare features (pressure and temperature only)
        X = df[self.feature_names]
        
        # Train Isolation Forest model
        self.model = IsolationForest(
            contamination=contamination,
            random_state=random_state,
            n_estimators=100
        )
        
        print("Training anomaly detection model...")
        self.model.fit(X)
        
        # Evaluate on training data
        predictions = self.model.predict(X)
        anomaly_count = (predictions == -1).sum()
        normal_count = (predictions == 1).sum()
        
        print(f"\nModel Training Complete!")
        print(f"Training Data Analysis:")
        print(f"  Normal samples: {normal_count}")
        print(f"  Anomaly samples: {anomaly_count}")
        print(f"  Anomaly rate: {anomaly_count / len(X):.2%}")
        
        self.is_trained = True
        
        # Save model
        self.save_model()
        
        return self
    
    def save_model(self):
        """Save trained model to disk"""
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        joblib.dump(self.model, self.model_path)
        print(f"\nModel saved to {self.model_path}")
    
    def load_model(self):
        """Load trained model from disk"""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found: {self.model_path}. Please train the model first.")
        
        self.model = joblib.load(self.model_path)
        self.is_trained = True
        print(f"Model loaded from {self.model_path}")
        return self
    
    def detect_anomaly(self, input_data: dict) -> dict:
        """
        Detect anomaly in pressure and temperature readings
        
        Args:
            input_data: Dictionary with keys: pressure, temperature
        
        Returns:
            Dictionary with anomaly_score and anomaly_status
        """
        if not self.is_trained or self.model is None:
            raise ValueError("Model not trained. Call train() or load_model() first.")
        
        # Validate input
        missing_features = [f for f in self.feature_names if f not in input_data]
        if missing_features:
            raise ValueError(f"Missing required features: {missing_features}")
        
        # Prepare input as DataFrame with proper column order
        input_df = pd.DataFrame([input_data])[self.feature_names]
        
        # Predict anomaly (returns -1 for anomaly, 1 for normal)
        prediction = self.model.predict(input_df)[0]
        
        # Get anomaly score (negative scores indicate anomalies, more negative = more anomalous)
        anomaly_score = self.model.score_samples(input_df)[0]
        
        # Determine status
        anomaly_status = "ANOMALY" if prediction == -1 else "NORMAL"
        
        return {
            "anomaly_score": float(anomaly_score),
            "anomaly_status": anomaly_status
        }


# Global detector instance for easy access
_anomaly_detector = None


def get_anomaly_detector() -> AnomalyDetector:
    """Get or create global anomaly detector instance"""
    global _anomaly_detector
    if _anomaly_detector is None:
        _anomaly_detector = AnomalyDetector()
    return _anomaly_detector


def initialize_detector(train_if_needed: bool = True):
    """Initialize the anomaly detection model"""
    detector = get_anomaly_detector()
    
    # Try to load existing model, otherwise train
    try:
        detector.load_model()
        print("Using existing trained model")
    except FileNotFoundError:
        if train_if_needed:
            print("No existing model found. Training new model...")
            detector.train()
        else:
            raise
    return detector


if __name__ == "__main__":
    # Example usage
    print("=" * 60)
    print("Industrial Safety Anomaly Detection Module")
    print("=" * 60)
    
    # Initialize and train model
    detector = initialize_detector()
    
    # Example detections
    print("\n" + "=" * 60)
    print("Example Anomaly Detections:")
    print("=" * 60)
    
    test_cases = [
        {
            "pressure": 85,
            "temperature": 450
        },
        {
            "pressure": 70,
            "temperature": 400
        },
        {
            "pressure": 120,  # High pressure - likely anomaly
            "temperature": 600  # High temperature - likely anomaly
        },
        {
            "pressure": 50,  # Low pressure - likely anomaly
            "temperature": 300  # Low temperature - likely anomaly
        }
    ]
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\nTest Case {i}:")
        print(f"  Input: {test_case}")
        result = detector.detect_anomaly(test_case)
        print(f"  Anomaly Score: {result['anomaly_score']:.4f}")
        print(f"  Status: {result['anomaly_status']}")


