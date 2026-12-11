import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.data_ingestion import build_training_dataset, fetch_7day_live_forecast

FEATURE_COLUMNS = [
    "rain_1d",
    "rain_3d_sum",
    "rain_7d_sum",
    "max_daily_rain_7d",
    "water_balance_7d",
    "soil_moisture_7d_mean",
    "soil_moisture_latest",
    "temp_max_7d_mean",
    "basin_risk_tier",
    "month_sin",
    "month_cos",
]


def classify_severity(prob: float) -> str:
    if prob >= 0.75:
        return "Critical"
    if prob >= 0.50:
        return "High"
    if prob >= 0.25:
        return "Moderate"
    return "Low"


def _resolve_existing_path(primary: str, fallback: str) -> Path:
    p1 = Path(primary)
    if p1.exists():
        return p1
    p2 = Path(fallback)
    if p2.exists():
        return p2
    return p1


class FloodPredictionEngine:
    def __init__(
        self,
        model_path: str = "models/flood_ensemble.joblib",
        metrics_path: str = "models/metrics.json",
    ):
        self.model_path = _resolve_existing_path(model_path, "flood_ensemble.joblib")
        self.metrics_path = _resolve_existing_path(metrics_path, "metrics.json")
        self.model = None
        self.metrics = {}

        if self.metrics_path.exists():
            try:
                self.metrics = json.loads(self.metrics_path.read_text())
            except Exception:
                self.metrics = {}

        if self.model_path.exists():
            try:
                loaded = joblib.load(self.model_path)
                # Smoke-test predict_proba to catch scikit-learn cross-version pickle errors early
                probe = pd.DataFrame([{col: 0.0 for col in FEATURE_COLUMNS}])
                loaded.predict_proba(probe)
                self.model = loaded
            except Exception:
                # Incompatible pickle version -> re-fit cleanly from training_features.csv (~0.5s)
                self.model = None

        if self.model is None:
            self.train(force_rebuild=False)

    def train(
        self,
        events_csv: str | None = None,
        features_csv: str = "data/training_features.csv",
        force_rebuild: bool = False,
    ) -> dict:
        """Train ensemble model, run 5-fold CV, and persist model + validation metrics."""
        resolved_features = _resolve_existing_path(features_csv, "training_features.csv")
        if resolved_features.exists() and not force_rebuild:
            df = pd.read_csv(resolved_features)
        else:
            df = build_training_dataset(events_csv=events_csv, output_csv=str(resolved_features))

        X = df[FEATURE_COLUMNS].fillna(0.0)
        y = df["flood_occurred"].astype(int)

        rf = RandomForestClassifier(
            n_estimators=200, max_depth=6, min_samples_leaf=2, random_state=42
        )
        gb = GradientBoostingClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.05, random_state=42
        )
        ensemble = VotingClassifier(
            estimators=[("random_forest", rf), ("gradient_boosting", gb)],
            voting="soft",
        )

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_results = cross_validate(
            ensemble, X, y, cv=cv, scoring=["roc_auc", "precision", "recall", "f1"]
        )

        ensemble.fit(X, y)

        try:
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(ensemble, self.model_path)
        except Exception:
            pass
        self.model = ensemble

        self.metrics = {
            "samples_total": int(len(df)),
            "flood_events": int(y.sum()),
            "control_events": int((1 - y).sum()),
            "roc_auc": round(float(cv_results["test_roc_auc"].mean()), 4),
            "precision": round(float(cv_results["test_precision"].mean()), 4),
            "recall": round(float(cv_results["test_recall"].mean()), 4),
            "f1_score": round(float(cv_results["test_f1"].mean()), 4),
        }
        try:
            self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
            self.metrics_path.write_text(json.dumps(self.metrics, indent=2))
        except Exception:
            pass
        return self.metrics

    def predict_7day_lga_risk(self, state: str, lga: str) -> pd.DataFrame:
        """Generate 7-day daily flood probabilities & risk levels for a Nigerian LGA."""
        if self.model is None:
            self.train(force_rebuild=False)

        forecast_df = fetch_7day_live_forecast(state, lga)
        X_live = forecast_df[FEATURE_COLUMNS].fillna(0.0)
        probs = self.model.predict_proba(X_live)[:, 1]

        forecast_df["flood_probability"] = (probs * 100).round(1)
        forecast_df["risk_level"] = [classify_severity(p) for p in probs]
        return forecast_df[
            [
                "date",
                "rain_1d",
                "rain_7d_sum",
                "soil_moisture_latest",
                "flood_probability",
                "risk_level",
            ]
        ]


if __name__ == "__main__":
    engine = FloodPredictionEngine()
    print("Validation Metrics:", engine.metrics)
    print("\n7-Day Forecast for Lokoja, Kogi:")
    print(engine.predict_7day_lga_risk("Kogi", "Lokoja"))
