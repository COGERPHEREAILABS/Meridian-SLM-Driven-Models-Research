"""Deployment API tests (no GPU model required for health)."""

import scripts.deployment.app as api_module


def test_health_endpoint():
    client = api_module.app.test_client()
    response = client.get("/health")
    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "healthy"
    assert "model_loaded" in data


def test_proofread_missing_text():
    client = api_module.app.test_client()
    response = client.post("/proofread", json={})
    assert response.status_code == 400
