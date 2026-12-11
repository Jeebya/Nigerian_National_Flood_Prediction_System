class FloodPredictionEngine:
    def __init__(
        self,
        model_path: str = "models/flood_ensemble.joblib",
        metrics_path: str = "models/metrics.json",
    ):
        self.model_path = Path(model_path) if Path(model_path).exists() else Path("flood_ensemble.joblib")
        self.metrics_path = Path(metrics_path) if Path(metrics_path).exists() else Path("metrics.json")
        self.model = None
        self.metrics = {}

        if self.model_path.exists():
            self.model = joblib.load(self.model_path)
        if self.metrics_path.exists():
            self.metrics = json.loads(self.metrics_path.read_text())

    def train(
        self,
        events_csv: str | None = None,
        features_csv: str = "data/training_features.csv",
        force_rebuild: bool = False,
    ) -> dict:
        """Train ensemble model, run 5-fold CV, and persist model + validation metrics."""
        resolved_features = (
            features_csv
            if Path(features_csv).exists()
            else ("training_features.csv" if Path("training_features.csv").exists() else features_csv)
        )
        if Path(resolved_features).exists() and not force_rebuild:
            df = pd.read_csv(resolved_features)
        else:
            df = build_training_dataset(events_csv=events_csv, output_csv=features_csv)
