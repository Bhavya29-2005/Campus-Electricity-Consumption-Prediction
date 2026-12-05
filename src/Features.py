
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FEATURES = ROOT / "features"

def create_features(df):
    df = df.copy()

    df["total_activity_hours"] = (
        df["lab_hours"] + df["equipment_hours"]
    )

    df["occupancy_per_lab_hour"] = (
        df["occupancy"] / (df["lab_hours"] + 1)
    )

    df["cooling_load_index"] = (
        df["temperature_c"] * df["ac_hours"]
    )

    return df

def main():
    FEATURES.mkdir(exist_ok=True)

    for filename in [
        "electricity_v1.csv",
        "electricity_v2.csv",
        "common_holdout.csv"
    ]:
        df = pd.read_csv(DATA / filename)
        result = create_features(df)
        result.to_csv(FEATURES / filename, index=False)

    print("Feature store created successfully.")

if __name__ == "__main__":
    main()