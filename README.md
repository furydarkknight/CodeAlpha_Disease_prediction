# SymptomMatch ML — Educational Symptom-to-Disease Explorer

[![Python 3.12](https://img.shields.io/badge/Python-3.12.7-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Flask 3.1](https://img.shields.io/badge/Flask-3.1.3-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![scikit-learn 1.6.1](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-0F766E.svg)](LICENSE)
[![Educational Demo Only](https://img.shields.io/badge/Status-Educational%20ML%20Demo%20Only-amber)](model/model_metadata.json)

> **Educational machine-learning project. NOT a medical tool. Outputs are not diagnoses, medical advice or validated probabilities and must not be used for health decisions.**

## Overview

**SymptomMatch ML** is a full-stack Flask web application built for **CodeAlpha Machine Learning Internship — Task 4 ("Disease Prediction from Medical Data")**. It wraps a pre-trained scikit-learn Logistic Regression pipeline that maps **132 binary symptoms** to **41 disease labels**, pairing interactive symptom exploration, coefficient-based explainability, discriminative follow-up suggestions, and deterministic red-flag safety checks with radical transparency about the dataset's limitations.

---

## Screenshots

| Desktop Predictor (Light Mode) | Red-Flag Alert & Dark Mode |
| --- | --- |
| ![Desktop Predictor](docs/screenshots/desktop_predictor.png) | ![Dark Mode Red-Flag](docs/screenshots/desktop_dark_redflag.png) |

| Model Info & Limitations | Mobile View (360px) |
| --- | --- |
| ![Model Info](docs/screenshots/desktop_model_info.png) | ![Mobile Predictor](docs/screenshots/mobile_predictor.png) |

---

## Key Features

- **132-Symptom Search & Body-Area Browser**: Typo-tolerant fuzzy search (Levenshtein + substring matching) plus 9 anatomical/clinical category tabs covering every symptom 1-to-1 with human-friendly labels.
- **Top-5 Model Match Scores**: Animated horizontal bars clearly labelled as *model match scores* (not calibrated probabilities or diagnoses), paired with brief generic descriptions tagged *"General information, not medical advice"*.
- **Inconclusive State & Few-Symptom Hint**: Automatically prompts for 3+ symptoms when fewer than 3 are chosen, and displays an **"Inconclusive — the model is unsure"** banner whenever scores are weak or closely tied (see thresholds below).
- **"Why This Result?" Explainability**: Uses `model.coef_` aligned with `model.classes_` to compute each selected symptom's exact linear contribution (`coefficient × 1`) toward the top-ranked label.
- **"Narrow It Down" Smart Suggestions**: Recommends up to 4 unselected symptoms with the largest coefficient separation across the top 2–3 candidate diseases; one tap adds the symptom and re-runs inference.
- **Rule-Based Red-Flag Safety Banner**: Deterministic emergency-symptom checks (never delegated to the ML model) display a prominent urgent-care banner.
- **5 Quick-Start Demo Cases**: One-tap realistic profiles (including the built-in metadata example, an urgent red-flag case, and a 1-symptom inconclusive case).
- **Privacy-First Browser History & Comparison**: Saves the last 10 runs solely in `localStorage` with side-by-side **Compare** and one-click **Clear history** — zero database, zero analytics, zero server-side health storage.
- **Export & Accessibility**: Copy plain-text summary, print-optimized PDF export (`@media print`), dark/light mode toggle, optional EN/HI UI-label toggle, strict CSP headers, and mobile sticky action bar.

---

## Tech Stack

- **Backend**: Python 3.12.7, Flask 3.1.3, Gunicorn 23.0.0
- **ML & Data**: scikit-learn 1.6.1, pandas 2.2.3, numpy 2.4.6, joblib 1.6.0
- **Frontend**: Jinja2 templates, vanilla JavaScript (CSP-compliant, zero inline scripts), custom responsive CSS
- **Testing**: `pytest` (unit + integration) and Playwright + Chromium (desktop/tablet/mobile E2E & visual checks)

---

## How It Works

```text
Selected symptoms (1..132)
   │
   ▼  Server validation + fuzzy error hints (clean_name + feature_names order)
132-column binary DataFrame (0/1)
   │
   ├──► Deterministic Red-Flag Rules ──► Urgent safety banner (if triggered)
   │
   └──► LogisticRegression Pipeline (.predict_proba)
           │
           ├──► Top 5 Model Match Scores + Inconclusive check
           ├──► Coefficient Explainability (coef_[top_class] × input)
           └──► Discriminative Follow-up Suggestions (coef_ spread across top 3)
```

### Inconclusive & Clarity Thresholds

To avoid presenting weak or ambiguous scores as confident matches, the backend sets `inconclusive = True` whenever **either** condition holds:

1. **Low top score**: `top_1_score < 0.35` (below 35%)
2. **Narrow margin**: `(top_1_score - top_2_score) < 0.12` (top two candidates separated by less than 12 percentage points)

Additionally, if fewer than `3` symptoms are selected, the UI displays a gentle hint encouraging more symptoms.

---

## Red-Flag Safety Rules (Rule-Based, Not Model-Based)

If any of the following real dataset features or combinations are selected, the app triggers:
> *"Some selected symptoms can be urgent. Please contact a doctor or local emergency services."*

- **Single-symptom triggers**: `chest_pain`, `breathlessness`, `slurred_speech`, `weakness_of_one_body_side`, `altered_sensorium`, `coma`, `acute_liver_failure`, `stomach_bleeding`, `blood_in_sputum`, `bloody_stool`, `weakness_in_limbs`, `loss_of_balance`.
- **Combination triggers**:
  - `high_fever` + (`stiff_neck` or `toxic_look_(typhos)`)
  - `fast_heart_rate` + (`dizziness` or `sweating` or `palpitations`)
  - `vomiting` + `dehydration` + `sunken_eyes`
  - `yellowish_skin` + `yellowing_of_eyes` + `distention_of_abdomen`

---

## Model & Dataset Summary (With Honest Limitations)

> Note: While the CodeAlpha Task 4 brief lists Heart Disease, Diabetes, and Breast Cancer (UCI ML Repository) as example datasets, this project uses the Kaggle/Symbipredict-style symptom dataset (`symbipredict_2022.csv`) and applies the same multi-class classification approach (Logistic Regression, RBF SVM, and Random Forest were compared; Logistic Regression was selected).

- **Original file**: 4,961 rows (exactly 121 rows per class across 41 diseases), 132 binary symptom features.
- **After deduplication**: **4,657 exact duplicate rows (93.9%) were removed**, leaving **304 unique symptom patterns** (5–10 per class, median 7).
- **5-fold stratified CV on 304 unique rows**: Logistic Regression, RBF SVM, and Random Forest each scored **1.000 ± 0.000** (Dummy baseline: 0.033 accuracy / 0.002 macro F1).

### Critical Limitations
- **Optimistic CV score**: 92.1% of held-out examples had a training example differing by at most 1 symptom, and a trivial **nearest-neighbor copy rule also scored 100%**.
- **Likely synthetic/template data**: Every class had exactly 121 rows before deduplication; provenance and clinical review are unknown.
- **No external validation**: Never tested on independent clinical datasets, hospitals, or patient cohorts.
- **Unobserved feature**: `fluid_overload` was always `0` in training (the source CSV repeated that header, creating `fluid_overload.1`).
- **Unvalidated scores**: Output scores are uncalibrated softmax/OVR model scores, not medical probabilities, and the closed 41-label list cannot answer *"none of these"*.

Full details and charts are available in [`notebooks_or_reports/report.md`](notebooks_or_reports/report.md) and on the `/model-info` page.

---

## API Reference

### `GET /health`
```bash
curl http://127.0.0.1:5000/health
```
```json
{"model_loaded": true, "n_classes": 41, "n_features": 132, "status": "ok"}
```

### `GET /api/symptoms`
Returns all 132 symptoms as `[{name, label, category, category_name, category_short}, ...]`.
```bash
curl http://127.0.0.1:5000/api/symptoms
```

### `POST /api/predict`
```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"symptoms": ["itching", "skin_rash", "nodal_skin_eruptions", "dischromic_patches"], "top_k": 5}'
```
Returns `results` (top-k scores + descriptions), `explanation`, `suggested_next_symptoms`, `red_flag`, `inconclusive`, `few_symptoms_hint`, and `disclaimer`. Unknown symptoms or empty lists return `400` with fuzzy suggestions.

### `GET /api/model-info`
```bash
curl http://127.0.0.1:5000/api/model-info
```

---

## Local Setup & Tests

```bash
git clone https://github.com/furydarkknight/CodeAlpha_Disease_prediction.git
cd CodeAlpha_Disease_prediction

python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Run locally (Windows/dev)
python app.py
# Or on Linux/macOS with Gunicorn:
gunicorn app:app --workers 1 --threads 4 --timeout 120
```

Run the automated test suite:
```bash
pip install pytest
pytest -v
```

---

## Deploy on Render

1. Push this repository to GitHub (`main` branch).
2. Log in to [Render](https://render.com) and click **New +** &rarr; **Blueprint** (recommended, uses `render.yaml`), OR click **New +** &rarr; **Web Service**:
   - **Repository**: `furydarkknight/CodeAlpha_Disease_prediction`
   - **Branch**: `main`
   - **Runtime**: `Python 3`
   - **Region**: `Oregon (US West)`
   - **Instance Type**: `Free`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `gunicorn app:app --workers 1 --threads 4 --timeout 120`
   - **Health Check Path**: `/health`
   - **Environment Variable**: `PYTHON_VERSION` = `3.12.7`
3. Click **Deploy Web Service**.

> **Free-tier cold start note**: Render free instances spin down after inactivity; the first request after sleep can take **~30–60 seconds** while the container wakes and loads the model.

---

## Project Structure

```text
CodeAlpha_Disease_prediction/
├── app.py
├── disease_model.py
├── symptom_categories.py
├── model/
│   ├── symptom_model.joblib
│   └── model_metadata.json
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── model_info.html
│   ├── about.html
│   └── 404.html
├── static/
│   ├── css/styles.css
│   ├── js/
│   │   ├── theme.js
│   │   ├── common.js
│   │   └── predictor.js
│   └── img/
│       ├── favicon.svg
│       ├── cv_model_comparison.png
│       └── confusion_matrix_best_model.png
├── notebooks_or_reports/
│   ├── report.md
│   ├── cv_results.csv
│   └── predict_example.py
├── docs/screenshots/
├── tests/test_app.py
├── requirements.txt
├── render.yaml
├── .gitignore
├── LICENSE
└── README.md
```

---

## Disclaimer

Educational machine-learning project. NOT a medical tool. Outputs are not diagnoses, medical advice or validated probabilities and must not be used for health decisions.

---

## Author

- **Yash Singhla** — B.Tech CST, MAIT (Maharaja Agrasen Institute of Technology)
- Built for **CodeAlpha Machine Learning Internship (Task 4)**
- GitHub: [https://github.com/furydarkknight/CodeAlpha_Disease_prediction](https://github.com/furydarkknight/CodeAlpha_Disease_prediction)
