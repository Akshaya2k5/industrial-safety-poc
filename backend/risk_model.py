"""
Simple AI Risk Prediction Module for Industrial Safety PoC
Uses RandomForest for explainability and demo purposes
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os
from pathlib import Path


class RiskPredictor:
    """Simple and explainable risk prediction model for industrial safety"""
    
    def __init__(self, model_path: str = None):
        self.model = None
        # Get project root (parent of backend directory)
        project_root = Path(__file__).parent.parent
        if model_path is None:
            model_path = project_root / "backend" / "models" / "risk_model.pkl"
        else:
            model_path = Path(model_path)
        self.model_path = str(model_path)
        self.project_root = project_root
        self.feature_names = ['pressure', 'temperature', 'maintenance_delay_days', 'previous_failures']
        self.is_trained = False
        
    def load_data(self, csv_path: str = None) -> pd.DataFrame:
        """Load historical industrial safety data"""
        if csv_path is None:
            csv_path = self.project_root / "data" / "large_industrial_data.csv"
        else:
            csv_path = Path(csv_path)
            if not csv_path.is_absolute():
                csv_path = self.project_root / csv_path
        
        if not csv_path.exists():
            raise FileNotFoundError(f"Data file not found: {csv_path}")
        
        df = pd.read_csv(csv_path)
        print(f"Loaded {len(df)} records from {csv_path}")
        return df
    
    def train(self, csv_path: str = None, 
              test_size: float = 0.2, random_state: int = 42):
        """
        Train the risk prediction model
        
        Args:
            csv_path: Path to training data CSV
            test_size: Proportion of data for testing
            random_state: Random seed for reproducibility
        """
        # Load data
        df = self.load_data(csv_path)
        
        # Prepare features and target
        X = df[self.feature_names]
        y = df['accident_occurred']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Train RandomForest model (more explainable than XGBoost for demo)
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            random_state=random_state,
            class_weight='balanced'  # Handle imbalanced data
        )
        
        print("Training risk prediction model...")
        self.model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\nModel Training Complete!")
        print(f"Test Accuracy: {accuracy:.2%}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['No Accident', 'Accident'], 
                                   zero_division=0))
        
        # Feature importance for explainability
        print("\nFeature Importance (for explainability):")
        feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        print(feature_importance.to_string(index=False))
        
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
    
    def predict_risk(self, input_data: dict) -> dict:
        """
        Predict accident risk probability (0 to 1)
        
        Args:
            input_data: Dictionary with keys: pressure, temperature, 
                       maintenance_delay_days, previous_failures
        
        Returns:
            Dictionary with risk_probability and risk_level
        """
        if not self.is_trained or self.model is None:
            raise ValueError("Model not trained. Call train() or load_model() first.")
        
        # Validate input
        missing_features = [f for f in self.feature_names if f not in input_data]
        if missing_features:
            raise ValueError(f"Missing required features: {missing_features}")
        
        # Prepare input as DataFrame with proper column order
        input_df = pd.DataFrame([input_data])[self.feature_names]
        
        # Predict probability
        risk_probability = self.model.predict_proba(input_df)[0][1]  # Probability of accident (class 1)
        
        # Determine risk level
        if risk_probability < 0.3:
            risk_level = "Low"
        elif risk_probability < 0.7:
            risk_level = "Medium"
        else:
            risk_level = "High"
        
        # Get feature contributions for explainability
        feature_contributions = self._get_feature_contributions(input_data)
        
        return {
            "risk_probability": float(risk_probability),
            "risk_level": risk_level,
            "prediction": int(self.model.predict(input_df)[0]),
            "feature_contributions": feature_contributions
        }
    
    def _get_feature_contributions(self, input_data: dict) -> dict:
        """
        Get feature contributions for explainability
        Simple approach: show how each feature compares to training data mean
        """
        if not self.is_trained:
            return {}
        
        # Load training data to get baseline
        df = self.load_data()
        baseline = df[self.feature_names].mean()
        
        contributions = {}
        for feature in self.feature_names:
            value = input_data[feature]
            baseline_value = baseline[feature]
            diff = value - baseline_value
            diff_pct = (diff / baseline_value * 100) if baseline_value > 0 else 0
            
            contributions[feature] = {
                "value": float(value),
                "baseline": float(baseline_value),
                "difference": float(diff),
                "difference_percent": float(diff_pct)
            }
        
        return contributions


# Global model instance for easy access
_risk_predictor = None


def get_risk_predictor() -> RiskPredictor:
    """Get or create global risk predictor instance"""
    global _risk_predictor
    if _risk_predictor is None:
        _risk_predictor = RiskPredictor()
    return _risk_predictor


def initialize_model(train_if_needed: bool = True):
    """Initialize the risk prediction model"""
    predictor = get_risk_predictor()
    
    # Try to load existing model, otherwise train
    try:
        predictor.load_model()
        print("Using existing trained model")
    except FileNotFoundError:
        if train_if_needed:
            print("No existing model found. Training new model...")
            predictor.train()
        else:
            raise
    return predictor


if __name__ == "__main__":
    # Example usage
    print("=" * 60)
    print("Industrial Safety Risk Prediction Module")
    print("=" * 60)
    
    # Initialize and train model
    predictor = initialize_model()
    
    # Example predictions
    print("\n" + "=" * 60)
    print("Example Risk Predictions:")
    print("=" * 60)
    
    test_cases = [
        {
            "pressure": 85,
            "temperature": 450,
            "maintenance_delay_days": 10,
            "previous_failures": 1
        },
        {
            "pressure": 70,
            "temperature": 400,
            "maintenance_delay_days": 2,
            "previous_failures": 0
        },
        {
            "pressure": 95,
            "temperature": 500,
            "maintenance_delay_days": 30,
            "previous_failures": 3
        }
    ]
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\nTest Case {i}:")
        print(f"  Input: {test_case}")
        result = predictor.predict_risk(test_case)
        print(f"  Risk Probability: {result['risk_probability']:.2%}")
        print(f"  Risk Level: {result['risk_level']}")
        print(f"  Prediction: {'Accident Likely' if result['prediction'] == 1 else 'No Accident'}")
        print(f"  Feature Contributions:")
        for feature, contrib in result['feature_contributions'].items():
            print(f"    {feature}: {contrib['value']:.1f} (baseline: {contrib['baseline']:.1f}, "
                  f"diff: {contrib['difference']:+.1f} ({contrib['difference_percent']:+.1f}%))")

