from pathlib import Path
import json
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "feature_store"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)
TARGET = "electricity_kwh"
META = ["record_id", "condition", TARGET]
FEATURES = [
    "occupancy", "lab_hours", "equipment_hours", "temperature_c",
    "planned_ac_hours", "total_activity_hours",
    "occupancy_per_lab_hour", "cooling_load_index"
]

def metrics(y_true, y_pred):
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred))
    }

def train_one(version, filename, n_estimators, max_depth):
    df = pd.read_csv(STORE / filename)
    X, y = df[FEATURES], df[TARGET]

    # Validation data is drawn only from training data, never from common holdout.
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    model = RandomForestRegressor(
        n_estimators=n_estimators, max_depth=max_depth,
        min_samples_leaf=2, random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)
    val_metrics = metrics(y_val, model.predict(X_val))

    # Refit selected configuration on all permitted training rows.
    model.fit(X, y)
    mlflow.set_experiment("Campus_Electricity_Prediction")
    with mlflow.start_run(run_name=version) as run:
        mlflow.log_param("dataset_version", version)
        mlflow.log_param("algorithm", "RandomForestRegressor")
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_metrics({f"validation_{k}": v for k, v in val_metrics.items()})
        signature = infer_signature(X, model.predict(X))
        mlflow.sklearn.log_model(
            model, artifact_path="model", signature=signature,
            input_example=X.head(3)
        )
        model_uri = f"runs:/{run.info.run_id}/model"
        registered = mlflow.register_model(
            model_uri, "CampusElectricityModel"
        )
        return model, {
            "version": version,
            "run_id": run.info.run_id,
            "registered_model_version": registered.version,
            "validation": val_metrics
        }

def main():
    # Local MLflow tracking + registry database.
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    # Baseline trained only on V1 regular data.
    _, v1_info = train_one("V1_baseline", "v1_train_features.csv",
                           n_estimators=100, max_depth=8)
    # V2 uses more seasonal data and a slightly larger forest.
    _, v2_info = train_one("V2_summer_aware", "v2_train_features.csv",
                           n_estimators=200, max_depth=None)

    # Same 60 held-out rows for both models. No tuning on these records.
    holdout = pd.read_csv(STORE / "holdout_features.csv")
    X_test, y_test = holdout[FEATURES], holdout[TARGET]
    results = []
    for info in [v1_info, v2_info]:
        model_uri = f"models:/CampusElectricityModel/{info['registered_model_version']}"
        model = mlflow.sklearn.load_model(model_uri)
        pred = model.predict(X_test)
        overall = metrics(y_test, pred)
        by_condition = {}
        for condition in ["regular", "summer"]:
            mask = holdout["condition"] == condition
            by_condition[condition] = metrics(y_test[mask], pred[mask])
        results.append({
            **info,
            "heldout_overall": overall,
            "heldout_by_condition": by_condition
        })

    # Select production model using validation MAE, not held-out MAE.
    selected = min(results, key=lambda r: r["validation"]["MAE"])
    output = {"models": results, "production_model_version":
              selected["registered_model_version"],
              "selection_rule": "Lowest validation MAE"}
    (REPORTS / "model_comparison.json").write_text(json.dumps(output, indent=2))
    (ROOT / "production_model_version.txt").write_text(
        str(selected["registered_model_version"])
    )
    print(json.dumps(output, indent=2))

if __name__ == "__main__":
    main()
