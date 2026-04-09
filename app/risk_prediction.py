from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import pandas as pd
import os
import pickle

# Features for Risk Prediction
RISK_PREDICTION_FEATURES = [
    "lesson_completed_ratio",
    "total_time_spent",
    "quiz_avg",
    "quiz_attempts",
    "code_pass_avg",
    "code_attempts",
    "days_since_last_access"
]

class RiskPredictor:
    def __init__(self, model_path="models/risk_model.pkl"):
        self.model_path = model_path
        self.model = None
        self.scaler = StandardScaler()
        self.load_model()

    def load_model(self):
        if os.path.exists(self.model_path):
            with open(self.model_path, 'rb') as f:
                self.model = pickle.load(f)
        else:
            # Fallback for demonstration: Initialized but not trained
            self.model = RandomForestClassifier(n_estimators=100, random_state=42)
            print(f"Warning: Model not found at {self.model_path}. Created a new instance.")

    def predict(self, df: pd.DataFrame):
        X = df[RISK_PREDICTION_FEATURES].fillna(0)
        
        # In a real scenario, we'd use a saved scaler
        # For now, we fit on the fly (not ideal for production but okay for prototype)
        X_scaled = self.scaler.fit_transform(X)
        
        # If model is not trained, returns dummy predictions or probability based on simple logic
        try:
            probs = self.model.predict_proba(X_scaled)[:, 1]
        except Exception:
            # Simple heuristic if model isn't trained
            # ratio is 0.0-1.0, gap is 0-30
            probs = (1.0 - df["lesson_completed_ratio"]) * 0.7 + \
                    (df["days_since_last_access"] / 30.0) * 0.3
            probs = probs.clip(0, 1)

        return probs

risk_predictor = RiskPredictor()
