"""Flask application for SymptomMatch ML (educational symptom-to-disease demo)."""

from __future__ import annotations

import os
import threading
import time
from collections import defaultdict, deque
from typing import Any

from flask import Flask, jsonify, render_template, request

from disease_model import DEMO_PROFILES, DiseasePredictor, MAX_SYMPTOMS_INPUT
from symptom_categories import CATEGORIES

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024  # 32 KB JSON body limit
app.config["RATE_LIMIT_ENABLED"] = True
app.config["RATE_LIMIT_MAX_REQUESTS"] = 120
app.config["RATE_LIMIT_WINDOW_SECONDS"] = 60

# Load model and metadata ONCE at startup.
predictor = DiseasePredictor()

_rate_lock = threading.Lock()
_rate_buckets: dict[str, deque[float]] = defaultdict(deque)


def _client_ip() -> str:
    forwarded = request.headers.get("X-Forwarded-For", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.remote_addr or "unknown"


def _is_rate_limited() -> bool:
    if not app.config.get("RATE_LIMIT_ENABLED", True):
        return False
    limit = int(app.config.get("RATE_LIMIT_MAX_REQUESTS", 120))
    window = int(app.config.get("RATE_LIMIT_WINDOW_SECONDS", 60))
    now = time.monotonic()
    ip = _client_ip()

    with _rate_lock:
        bucket = _rate_buckets[ip]
        cutoff = now - window
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= limit:
            return True
        bucket.append(now)
        return False


@app.after_request
def add_security_headers(response):
    """Attach strict CSP and defensive security headers to every response."""
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; "
        "script-src 'self'; "
        "style-src 'self'; "
        "img-src 'self' data:; "
        "font-src 'self'; "
        "connect-src 'self'; "
        "object-src 'none'; "
        "base-uri 'self'; "
        "frame-ancestors 'none'"
    )
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
    return response


@app.route("/")
def index():
    return render_template(
        "index.html",
        active_page="index",
        categories=CATEGORIES,
        symptoms=predictor.symptom_catalog,
        demo_profiles=DEMO_PROFILES,
        disclaimer=predictor.metadata["disclaimer"],
    )


@app.route("/model-info")
def model_info():
    return render_template(
        "model_info.html",
        active_page="model_info",
        info=predictor.get_public_model_info(),
        cv_results=predictor.cv_results,
        disclaimer=predictor.metadata["disclaimer"],
    )


@app.route("/about")
def about():
    return render_template(
        "about.html",
        active_page="about",
        disclaimer=predictor.metadata["disclaimer"],
    )


@app.route("/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "ok",
            "model_loaded": predictor.model is not None,
            "n_features": len(predictor.feature_names),
            "n_classes": len(predictor.classes),
        }
    )


@app.route("/api/symptoms", methods=["GET"])
def api_symptoms():
    return jsonify(predictor.symptom_catalog)


@app.route("/api/model-info", methods=["GET"])
def api_model_info():
    return jsonify(predictor.get_public_model_info())


@app.route("/api/predict", methods=["POST"])
def api_predict():
    if _is_rate_limited():
        return (
            jsonify(
                {
                    "error": "Too many prediction requests. Please wait a moment and try again."
                }
            ),
            429,
        )

    payload: Any = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return (
            jsonify({"error": "Invalid JSON body. Expected {'symptoms': [...]}."}),
            400,
        )

    symptoms = payload.get("symptoms")
    if not isinstance(symptoms, list) or len(symptoms) == 0:
        return (
            jsonify({"error": "Please select at least one symptom in 'symptoms'."}),
            400,
        )
    if len(symptoms) > MAX_SYMPTOMS_INPUT:
        return (
            jsonify(
                {
                    "error": f"Too many symptoms supplied (max {MAX_SYMPTOMS_INPUT})."
                }
            ),
            400,
        )

    top_k = payload.get("top_k", 5)
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1 or top_k > len(predictor.classes):
        return (
            jsonify(
                {
                    "error": f"'top_k' must be an integer between 1 and {len(predictor.classes)}."
                }
            ),
            400,
        )

    try:
        result = predictor.predict(symptoms, top_k=top_k)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify(result)


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify({"error": "Request payload exceeds the 32 KB limit."}), 413


@app.errorhandler(404)
def not_found(_error):
    if request.path.startswith("/api/"):
        return jsonify({"error": "API endpoint not found."}), 404
    return (
        render_template(
            "404.html",
            active_page="",
            disclaimer=predictor.metadata["disclaimer"],
        ),
        404,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
