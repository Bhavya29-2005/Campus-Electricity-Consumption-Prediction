from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

def make_records(n, condition, seed, start_id):
    rng = np.random.default_rng(seed)
    occupancy = rng.integers(20, 301, n)
    lab_hours = rng.uniform(0, 10, n).round(1)
    equipment_hours = rng.uniform(1, 12, n).round(1)
    temperature = (rng.uniform(22, 34, n) if condition == "regular"
                   else rng.uniform(32, 44, n)).round(1)
    ac_hours = (np.clip((temperature - 24) * 0.45 + rng.normal(1.5, 0.8, n), 0, 8)
                if condition == "regular"
                else np.clip((temperature - 24) * 0.65 + rng.normal(2.5, 0.8, n), 2, 12))
    ac_hours = ac_hours.round(1)

    # Meaningful relationship + small random variation (noise)
    noise = rng.normal(0, 12, n)
    kwh = (75 + occupancy * 0.42 + lab_hours * 8
           + equipment_hours * 5 + ac_hours * 13
           + np.maximum(temperature - 25, 0) * 2.2 + noise)
    kwh = np.maximum(kwh, 20).round(2)

    return pd.DataFrame({
        "record_id": [f"{condition}_{start_id+i:04d}" for i in range(n)],
        "condition": condition,
        "occupancy": occupancy,
        "lab_hours": lab_hours,
        "equipment_hours": equipment_hours,
        "temperature_c": temperature,
        "planned_ac_hours": ac_hours,
        "electricity_kwh": kwh
    })

def main():
    # V1 has 300 regular records. V2 adds 120 summer records.
    regular = make_records(300, "regular", seed=10, start_id=0)
    summer = make_records(120, "summer", seed=20, start_id=0)
    v2 = pd.concat([regular, summer], ignore_index=True)

    regular.to_csv(DATA / "electricity_v1.csv", index=False)
    v2.to_csv(DATA / "electricity_v2.csv", index=False)

    # Common held-out records are selected before training.
    # 30 regular + 30 summer records; neither model may train on them.
    regular_test = regular.sample(n=30, random_state=101)
    summer_test = summer.sample(n=30, random_state=202)
    holdout = pd.concat([regular_test, summer_test], ignore_index=True)
    holdout.to_csv(DATA / "common_holdout.csv", index=False)

    manifest = {
        "V1": "300 regular academic/weather records",
        "V2": "V1 plus 120 summer records (420 total)",
        "holdout": "30 regular + 30 summer records, excluded from fitting",
        "target": "electricity_kwh"
    }
    (DATA / "version_notes.json").write_text(json.dumps(manifest, indent=2))
    print("Created V1 (300 rows), V2 (420 rows), common holdout (60 rows).")

if __name__ == "__main__":
    main()
