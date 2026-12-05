"""Automated test suite for SymptomMatch ML Flask application."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import app, predictor
from symptom_categories import CATEGORIES, SYMPTOM_CATEGORY_MAP


@pytest.fixture()
def client():
    app.config["TESTING"] = True
    app.config["RATE_LIMIT_ENABLED"] = False
    with app.test_client() as test_client:
        yield test_client


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data == {
        "status": "ok",
        "model_loaded": True,
        "n_features": 132,
        "n_classes": 41,
    }


def test_symptoms_endpoint_covers_all_132_in_exactly_one_category(client):
    resp = client.get("/api/symptoms")
    assert resp.status_code == 200
    items = resp.get_json()
    assert isinstance(items, list)
    assert len(items) == 132

    valid_cat_ids = {c["id"] for c in CATEGORIES}
    names = [item["name"] for item in items]
    assert len(set(names)) == 132
    assert set(names) == set(predictor.metadata["feature_names"])
    assert set(SYMPTOM_CATEGORY_MAP.keys()) == set(predictor.metadata["feature_names"])

    for item in items:
        assert item["category"] in valid_cat_ids
        assert item["label"]

    labels_by_name = {item["name"]: item["label"] for item in items}
    assert labels_by_name["cold_hands_and_feets"] == "Cold hands and feet"
    assert labels_by_name["swollen_extremeties"] == "Swollen extremities"


def test_predict_example_symptoms_returns_five_and_no_warnings(client):
    example_symptoms = predictor.metadata["example_symptoms"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        resp = client.post("/api/predict", json={"symptoms": example_symptoms, "top_k": 5})

    assert resp.status_code == 200
    assert len(caught) == 0, f"Unexpected warnings during predict: {[str(w.message) for w in caught]}"

    data = resp.get_json()
    results = data["results"]
    assert len(results) == 5
    total_score = sum(r["score"] for r in results)
    assert total_score <= 1.0 + 1e-6

    known_classes = set(predictor.metadata["class_labels"])
    for item in results:
        assert item["disease"] in known_classes
        assert item["info_label"] == "General information, not medical advice"

    assert results[0]["disease"] == "Fungal Infection"
    assert data["inconclusive"] is False
    assert data["red_flag"] is False
    assert data["few_symptoms_hint"] is False
    assert data["disclaimer"] == predictor.metadata["disclaimer"]


def test_predict_unknown_symptom_returns_400_with_suggestion(client):
    resp = client.post("/api/predict", json={"symptoms": ["skin_rsh"]})
    assert resp.status_code == 400
    data = resp.get_json()
    assert "Unknown symptom" in data["error"]
    assert "skin_rash" in data["error"]


def test_predict_empty_and_invalid_inputs_return_400(client):
    for bad_payload in [
        {},
        {"symptoms": []},
        {"symptoms": "itching"},
        {"symptoms": ["itching"], "top_k": 0},
        {"symptoms": ["itching"], "top_k": 999},
        {"symptoms": predictor.feature_names + ["extra"]},
    ]:
        resp = client.post("/api/predict", json=bad_payload)
        assert resp.status_code == 400


def test_red_flag_rules_trigger(client):
    resp = client.post("/api/predict", json={"symptoms": ["chest_pain", "sweating"]})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["red_flag"] is True
    assert "urgent" in data["red_flag_message"].lower()
    assert len(data["red_flag_reasons"]) >= 1

    # Combo red flag: high_fever + stiff_neck
    combo_resp = client.post("/api/predict", json={"symptoms": ["high_fever", "stiff_neck", "headache"]})
    assert combo_resp.status_code == 200
    assert combo_resp.get_json()["red_flag"] is True


def test_inconclusive_state_on_single_ambiguous_symptom(client):
    resp = client.post("/api/predict", json={"symptoms": ["headache"]})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["inconclusive"] is True
    assert data["few_symptoms_hint"] is True


def test_explanation_indexes_match_model_classes(client):
    symptoms = ["chest_pain", "breathlessness", "sweating", "vomiting"]
    resp = client.post("/api/predict", json={"symptoms": symptoms})
    assert resp.status_code == 200
    data = resp.get_json()

    top_disease = data["results"][0]["disease"]
    assert data["explanation"]["target_disease"] == top_disease

    # Cross-check directly against model.classes_ and estimator.coef_
    classes_list = [str(c) for c in predictor.model.classes_]
    class_idx = classes_list.index(top_disease)
    coef_row = predictor.estimator.coef_[class_idx]

    contribs = {c["name"]: c["contribution"] for c in data["explanation"]["contributions"]}
    for sym in symptoms:
        feat_idx = predictor.feature_names.index(sym)
        expected = round(float(coef_row[feat_idx]), 4)
        assert np.isclose(contribs[sym], expected, atol=1e-4)


def test_suggestions_exclude_selected_and_unused_features(client):
    selected = ["itching", "skin_rash"]
    resp = client.post("/api/predict", json={"symptoms": selected})
    assert resp.status_code == 200
    suggestions = resp.get_json()["suggested_next_symptoms"]
    assert 1 <= len(suggestions) <= 5
    suggested_names = {s["name"] for s in suggestions}
    assert suggested_names.isdisjoint(set(selected))
    assert "fluid_overload" not in suggested_names


def test_all_routes_and_security_headers(client):
    for path in ["/", "/model-info", "/about", "/api/model-info"]:
        resp = client.get(path)
        assert resp.status_code == 200
        assert "Content-Security-Policy" in resp.headers
        assert resp.headers.get("X-Content-Type-Options") == "nosniff"
        assert resp.headers.get("X-Frame-Options") == "DENY"

    not_found = client.get("/nonexistent-route-xyz")
    assert not_found.status_code == 404

    api_not_found = client.get("/api/nonexistent")
    assert api_not_found.status_code == 404
    assert "error" in api_not_found.get_json()


def test_model_info_hides_filesystem_paths(client):
    resp = client.get("/api/model-info")
    assert resp.status_code == 200
    body = resp.get_data(as_text=True)
    assert "symptom_model.joblib" not in body
    assert "C:\\" not in body


def test_rate_limiting_returns_429(client):
    app.config["RATE_LIMIT_ENABLED"] = True
    app.config["RATE_LIMIT_MAX_REQUESTS"] = 2
    app.config["RATE_LIMIT_WINDOW_SECONDS"] = 60
    try:
        assert client.post("/api/predict", json={"symptoms": ["itching"]}).status_code == 200
        assert client.post("/api/predict", json={"symptoms": ["itching"]}).status_code == 200
        limited = client.post("/api/predict", json={"symptoms": ["itching"]})
        assert limited.status_code == 429
    finally:
        app.config["RATE_LIMIT_ENABLED"] = False
        app.config["RATE_LIMIT_MAX_REQUESTS"] = 120


def test_request_body_limit_returns_413(client):
    huge_payload = '{"symptoms": ["' + ("a" * 40000) + '"]}'
    resp = client.post("/api/predict", data=huge_payload, content_type="application/json")
    assert resp.status_code == 413

