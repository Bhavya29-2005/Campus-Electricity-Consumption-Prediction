# Campus Electricity Consumption Prediction

## Aim
Predict next-day campus building electricity consumption in kWh and demonstrate an MLOps lifecycle.

## Data versions
- V1: 300 regular academic/weather records.
- V2: V1 plus 120 summer records (420 total).
- Common holdout: 30 regular + 30 summer rows. These rows are excluded from training.

## Features
Inputs: occupancy, lab_hours, equipment_hours, temperature_c, planned_ac_hours.
Engineered features: total_activity_hours, occupancy_per_lab_hour, cooling_load_index.
Target: electricity_kwh.

## Execution (use the existing lab environment)
Run commands from the project root:
```bash
python src/generate_data.py
python src/features.py
python src/train.py
```
Or run the Prefect flow:
```bash
python src/flow.py
```

## MLflow UI
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Open the local URL printed in the terminal.

## API
After training:
```bash
uvicorn src.api:app --host 127.0.0.1 --port 8000
```
Health:
```bash
curl http://127.0.0.1:8000/health
```
Regular prediction:
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"occupancy\":120,\"lab_hours\":3,\"equipment_hours\":5,\"temperature_c\":28,\"planned_ac_hours\":3}"
```
Summer prediction:
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"occupancy\":180,\"lab_hours\":6,\"equipment_hours\":9,\"temperature_c\":40,\"planned_ac_hours\":10}"
```

## Tests
```bash
pytest -q
```

## Important
The API and feature pipeline use the same feature definitions. Inputs represent plans/forecasts known before the next day. Do not use actual next-day occupancy or actual next-day electricity usage as prediction inputs.
