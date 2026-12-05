from fastapi.testclient import TestClient
from src import api

client = TestClient(api.app)

class DummyModel:
    def predict(self, frame):
        return [456.78]

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_valid_prediction_returns_kwh(monkeypatch):
    monkeypatch.setattr(api, "MODEL", DummyModel())
    response = client.post("/predict", json={
        "occupancy": 120, "lab_hours": 3, "equipment_hours": 5,
        "temperature_c": 28, "planned_ac_hours": 3
    })
    assert response.status_code == 200
    assert response.json()["unit"] == "kWh"
    assert response.json()["estimated_electricity_consumption_kwh"] == 456.78

def test_negative_occupancy_rejected():
    response = client.post("/predict", json={
        "occupancy": -5, "lab_hours": 3, "equipment_hours": 5,
        "temperature_c": 30, "planned_ac_hours": 4
    })
    assert response.status_code == 422

def test_negative_equipment_duration_rejected():
    response = client.post("/predict", json={
        "occupancy": 100, "lab_hours": 3, "equipment_hours": -2,
        "temperature_c": 30, "planned_ac_hours": 4
    })
    assert response.status_code == 422
