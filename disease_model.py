"""Model loading, validation, prediction, explainability, and safety rules.

This module wraps the pre-trained scikit-learn Logistic Regression pipeline
and metadata for educational demonstration purposes only.
"""

from __future__ import annotations

import csv
import difflib
import json
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from symptom_categories import CATEGORIES, get_display_label, get_symptom_catalog

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "symptom_model.joblib"
METADATA_PATH = BASE_DIR / "model" / "model_metadata.json"
CV_RESULTS_PATH = BASE_DIR / "notebooks_or_reports" / "cv_results.csv"

INCONCLUSIVE_MIN_TOP_SCORE = 0.35
INCONCLUSIVE_MIN_MARGIN = 0.12
FEW_SYMPTOMS_THRESHOLD = 3
MAX_SYMPTOMS_INPUT = 132

RED_FLAG_MESSAGE = (
    "Some selected symptoms can be urgent. "
    "Please contact a doctor or local emergency services."
)

# Rule-based (NOT model-based) single-symptom emergency flags using real feature names only.
RED_FLAG_SINGLE_SYMPTOMS: dict[str, str] = {
    "chest_pain": "Chest pain can be associated with urgent heart or lung conditions.",
    "breathlessness": "Difficulty breathing can require prompt medical evaluation.",
    "slurred_speech": "Slurred speech can be a warning sign of an acute neurological event.",
    "weakness_of_one_body_side": "Weakness on one side of the body can be an urgent neurological sign.",
    "altered_sensorium": "Confusion or altered consciousness requires urgent assessment.",
    "coma": "Unconsciousness or coma is a medical emergency.",
    "acute_liver_failure": "Acute liver failure is a life-threatening condition.",
    "stomach_bleeding": "Stomach bleeding requires urgent medical attention.",
    "blood_in_sputum": "Coughing up blood should be evaluated promptly by a clinician.",
    "bloody_stool": "Blood in the stool can indicate gastrointestinal bleeding.",
    "weakness_in_limbs": "Limb weakness can be a sign of an urgent neurological condition.",
    "loss_of_balance": "Sudden loss of balance can indicate an acute neurological issue.",
}

# Rule-based severe symptom combinations using real feature names only.
RED_FLAG_COMBO_RULES: list[tuple[str, set[str], set[str], str]] = [
    (
        "high_fever_neuro_or_toxic",
        {"high_fever"},
        {"stiff_neck", "toxic_look_(typhos)"},
        "High fever combined with stiff neck or severe systemic illness can be urgent.",
    ),
    (
        "tachycardia_distress",
        {"fast_heart_rate"},
        {"dizziness", "sweating", "palpitations"},
        "Fast heart rate paired with dizziness, sweating, or palpitations warrants prompt care.",
    ),
    (
        "severe_dehydration_trio",
        {"vomiting", "dehydration", "sunken_eyes"},
        set(),
        "Persistent vomiting with dehydration signs can become urgent quickly.",
    ),
    (
        "hepatic_ascites_trio",
        {"yellowish_skin", "yellowing_of_eyes", "distention_of_abdomen"},
        set(),
        "Yellowing of skin/eyes with abdominal swelling requires prompt medical evaluation.",
    ),
]

INFO_DISCLAIMER_LABEL = "General information, not medical advice"

# Brief, generic, plain-language descriptions for all 41 disease labels in metadata.
DISEASE_DESCRIPTIONS: dict[str, str] = {
    "AIDS": "A chronic immune-system condition caused by HIV that weakens the body's ability to fight infections.",
    "Acne": "A common skin condition where hair follicles become clogged with oil and dead skin cells, causing pimples or blackheads.",
    "Alcoholic Hepatitis": "Liver inflammation linked to heavy or long-term alcohol use.",
    "Allergy": "An immune reaction to a typically harmless substance such as pollen, dust, food, or pet dander.",
    "Arthritis": "Joint inflammation that commonly causes pain, swelling, and stiffness.",
    "Bronchial Asthma": "A chronic airway condition marked by narrowed, inflamed airways that can cause wheezing and shortness of breath.",
    "Cervical Spondylosis": "Age-related wear and tear of the spinal discs and joints in the neck.",
    "Chickenpox": "A contagious viral illness known for an itchy, blister-like skin rash and fever.",
    "Chronic Cholestasis": "A long-term reduction or blockage in bile flow from the liver.",
    "Common Cold": "A mild, contagious viral infection of the nose and throat causing sneezing, congestion, and sore throat.",
    "Dengue": "A mosquito-borne viral infection that often causes high fever, headache, body aches, and rash.",
    "Diabetes": "A metabolic condition affecting how the body regulates blood sugar (glucose).",
    "Dimorphic Hemmorhoids (piles)": "Swollen blood vessels in or around the lower rectum and anus that can cause discomfort or bleeding.",
    "Drug Reaction": "An unwanted or allergic-type reaction triggered by a medication.",
    "Fungal Infection": "An infection caused by fungi, frequently affecting the skin, nails, or scalp.",
    "GERD": "Gastroesophageal reflux disease, where stomach acid frequently flows back into the food pipe (esophagus).",
    "Gastroenteritis": "Inflammation of the stomach and intestines, commonly causing vomiting, diarrhoea, and cramps.",
    "Heart Attack": "A medical emergency in which blood flow to part of the heart muscle is blocked.",
    "Hepatitis A": "A contagious viral liver infection typically spread through contaminated food or water.",
    "Hepatitis B": "A viral liver infection spread through contact with infectious blood or body fluids.",
    "Hepatitis C": "A viral infection that causes liver inflammation and can become chronic if untreated.",
    "Hepatitis D": "A viral liver infection that occurs only in people who also have Hepatitis B.",
    "Hepatitis E": "A viral liver infection commonly transmitted through contaminated drinking water.",
    "Hypertension": "Consistently elevated blood pressure in the arteries, often without obvious day-to-day symptoms.",
    "Hyperthyroidism": "A condition where the thyroid gland produces too much thyroid hormone, speeding up metabolism.",
    "Hypoglycemia": "Abnormally low blood sugar levels, which can cause shakiness, sweating, or confusion.",
    "Hypothyroidism": "A condition where the thyroid gland produces too little thyroid hormone, slowing down metabolism.",
    "Impetigo": "A contagious bacterial skin infection that forms red sores and yellowish crusts, often around the nose and mouth.",
    "Jaundice": "A yellowing of the skin and eyes caused by elevated bilirubin levels in the blood.",
    "Malaria": "A mosquito-borne parasitic infection characterized by recurring fever, chills, and sweating.",
    "Migraine": "A neurological headache disorder often accompanied by throbbing head pain, nausea, or visual sensitivity.",
    "Osteoarthritis": "A degenerative joint condition in which protective cartilage wears down over time.",
    "Paralysis (brain hemorrhage)": "Loss of muscle function resulting from bleeding inside the brain, a serious emergency.",
    "Peptic Ulcer Disease": "Sores that develop on the inner lining of the stomach or upper small intestine.",
    "Pneumonia": "An infection that inflames the air sacs in one or both lungs, which may fill with fluid.",
    "Psoriasis": "An immune-mediated skin condition that speeds up skin cell turnover, forming scaly patches.",
    "Tuberculosis": "A bacterial infection, most commonly affecting the lungs, characterized by persistent cough and fever.",
    "Typhoid": "A bacterial infection spread via contaminated food or water causing prolonged fever and abdominal symptoms.",
    "Urinary Tract Infection": "An infection in any part of the urinary system, commonly affecting the bladder or urethra.",
    "Varicose Veins": "Enlarged, twisted veins, most often appearing in the legs due to weakened vein valves.",
    "Vertigo": "A sensation of spinning or loss of balance, often linked to inner ear or balance-pathway issues.",
}

DEMO_PROFILES: list[dict[str, Any]] = [
    {
        "id": "example_skin",
        "title": "Skin Rash (Model Example)",
        "subtitle": "Built-in metadata example",
        "symptoms": ["itching", "skin_rash", "nodal_skin_eruptions", "dischromic_patches"],
    },
    {
        "id": "respiratory_red_flag",
        "title": "Fever & Chest Symptoms",
        "subtitle": "Triggers red-flag banner",
        "symptoms": ["high_fever", "cough", "phlegm", "breathlessness", "chest_pain", "rusty_sputum"],
    },
    {
        "id": "digestive_reflux",
        "title": "Acidity & Upper GI",
        "subtitle": "Digestive symptom cluster",
        "symptoms": ["stomach_pain", "acidity", "ulcers_on_tongue", "vomiting", "cough"],
    },
    {
        "id": "joint_stiffness",
        "title": "Joints & Mobility",
        "subtitle": "Musculoskeletal cluster",
        "symptoms": ["joint_pain", "neck_pain", "knee_pain", "hip_joint_pain", "swelling_joints", "painful_walking"],
    },
    {
        "id": "minimal_uncertain",
        "title": "Single Symptom (Unsure)",
        "subtitle": "Shows inconclusive state",
        "symptoms": ["headache"],
    },
]


def clean_name(name: str) -> str:
    """Normalize whitespace and underscores identically to predict_example.py."""
    return re.sub(r"_+", "_", re.sub(r"\s+", "_", str(name).strip()))


def check_red_flags(selected_symptoms: list[str]) -> dict[str, Any]:
    """Run deterministic rule-based urgency checks on selected symptoms."""
    selected_set = set(selected_symptoms)
    reasons: list[str] = []

    for sym in selected_symptoms:
        if sym in RED_FLAG_SINGLE_SYMPTOMS:
            reasons.append(f"{get_display_label(sym)}: {RED_FLAG_SINGLE_SYMPTOMS[sym]}")

    for _rule_id, all_req, any_req, reason in RED_FLAG_COMBO_RULES:
        if all_req.issubset(selected_set) and (not any_req or bool(any_req & selected_set)):
            reasons.append(reason)

    return {
        "red_flag": len(reasons) > 0,
        "red_flag_message": RED_FLAG_MESSAGE if reasons else "",
        "red_flag_reasons": reasons,
    }


def load_cv_results() -> list[dict[str, str]]:
    """Read cross-validation summary CSV for the Model Info page."""
    if not CV_RESULTS_PATH.exists():
        return []
    with open(CV_RESULTS_PATH, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class DiseasePredictor:
    """Thread-safe wrapper around the loaded Logistic Regression pipeline."""

    def __init__(self) -> None:
        self.model = joblib.load(MODEL_PATH)
        with open(METADATA_PATH, "r", encoding="utf-8") as handle:
            self.metadata: dict[str, Any] = json.load(handle)

        self.feature_names: list[str] = list(self.metadata["feature_names"])
        self.feature_index: dict[str, int] = {name: idx for idx, name in enumerate(self.feature_names)}
        self.feature_lookup_lower: dict[str, str] = {name.lower(): name for name in self.feature_names}
        self.never_observed: set[str] = set(self.metadata.get("features_never_observed_as_1", []))

        # Validate category mapping covers all 132 features 1-to-1.
        self.symptom_catalog = get_symptom_catalog(self.feature_names)
        self.catalog_by_name = {item["name"]: item for item in self.symptom_catalog}

        # Extract underlying LogisticRegression estimator and verify class ordering.
        if hasattr(self.model, "named_steps"):
            self.estimator = list(self.model.named_steps.values())[-1]
        else:
            self.estimator = self.model

        self.classes: list[str] = [str(c) for c in self.model.classes_]
        self.class_index: dict[str, int] = {label: idx for idx, label in enumerate(self.classes)}
        self.coef_matrix: np.ndarray = np.asarray(self.estimator.coef_, dtype=float)
        self.cv_results = load_cv_results()

    def symptoms_to_frame(self, symptoms: list[str]) -> tuple[pd.DataFrame, list[str]]:
        """Validate, normalize, and encode symptoms into a 1-row DataFrame."""
        if not isinstance(symptoms, list):
            raise ValueError("Symptoms must be provided as a list of symptom names.")
        if len(symptoms) > MAX_SYMPTOMS_INPUT:
            raise ValueError(f"At most {MAX_SYMPTOMS_INPUT} symptoms may be submitted per request.")

        chosen: list[str] = []
        seen: set[str] = set()
        problems: list[str] = []

        for raw in symptoms:
            if not isinstance(raw, str) or not raw.strip():
                problems.append("Empty or non-string symptom value supplied.")
                continue
            key = clean_name(raw).lower()
            if key in self.feature_lookup_lower:
                canonical = self.feature_lookup_lower[key]
                if canonical not in seen:
                    seen.add(canonical)
                    chosen.append(canonical)
            else:
                close = difflib.get_close_matches(
                    key, list(self.feature_lookup_lower.keys()), n=3, cutoff=0.6
                )
                hint = (
                    " Did you mean: " + ", ".join(self.feature_lookup_lower[c] for c in close) + "?"
                    if close
                    else ""
                )
                problems.append(f"'{raw}' is not a known symptom.{hint}")

        if problems:
            raise ValueError("Unknown symptom name(s): " + " ".join(problems))
        if not chosen:
            raise ValueError("Please select at least one symptom.")

        vector = np.zeros(len(self.feature_names), dtype=int)
        for name in chosen:
            vector[self.feature_index[name]] = 1

        frame = pd.DataFrame([vector], columns=self.feature_names)
        return frame, chosen

    def explain_top_prediction(
        self, selected_symptoms: list[str], top_disease: str
    ) -> list[dict[str, Any]]:
        """Compute Logistic Regression coefficient * input contributions for top_disease."""
        class_idx = self.class_index[top_disease]
        class_coefs = self.coef_matrix[class_idx]

        contributions: list[dict[str, Any]] = []
        for sym in selected_symptoms:
            feat_idx = self.feature_index[sym]
            coef_val = float(class_coefs[feat_idx])
            # Input is 1 for every selected symptom.
            contributions.append(
                {
                    "name": sym,
                    "label": get_display_label(sym),
                    "contribution": round(coef_val, 4),
                    "direction": "positive" if coef_val >= 0 else "negative",
                }
            )

        contributions.sort(key=lambda item: item["contribution"], reverse=True)
        return contributions

    def suggest_next_symptoms(
        self,
        selected_symptoms: list[str],
        top_diseases: list[str],
        limit: int = 4,
    ) -> list[dict[str, Any]]:
        """Suggest unselected symptoms that best separate the top candidate diseases."""
        if len(top_diseases) < 2:
            return []

        selected_set = set(selected_symptoms)
        candidate_indices = [self.class_index[d] for d in top_diseases[:3]]
        c0, c1 = candidate_indices[0], candidate_indices[1]

        scored_candidates: list[tuple[float, dict[str, Any]]] = []
        for feat_idx, sym in enumerate(self.feature_names):
            if sym in selected_set or sym in self.never_observed:
                continue

            weights = [float(self.coef_matrix[ci, feat_idx]) for ci in candidate_indices]
            diff_top2 = abs(weights[0] - weights[1])
            spread_top3 = max(weights) - min(weights)
            separation_score = 0.65 * diff_top2 + 0.35 * spread_top3
            if separation_score <= 0.05:
                continue

            best_pos = int(np.argmax(weights))
            favored_disease = top_diseases[best_pos]
            cat_meta = self.catalog_by_name[sym]
            scored_candidates.append(
                (
                    separation_score,
                    {
                        "name": sym,
                        "label": cat_meta["label"],
                        "category": cat_meta["category"],
                        "category_short": cat_meta["category_short"],
                        "separation_score": round(separation_score, 3),
                        "favors": favored_disease,
                        "distinguishes": [top_diseases[0], top_diseases[1]],
                    },
                )
            )

        scored_candidates.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in scored_candidates[:limit]]

    def predict(self, symptoms: list[str], top_k: int = 5) -> dict[str, Any]:
        """Run full prediction, explainability, smart suggestions, and safety checks."""
        if not isinstance(top_k, int) or isinstance(top_k, bool):
            raise ValueError("top_k must be an integer.")
        k = max(1, min(top_k, len(self.classes)))

        frame, normalized_symptoms = self.symptoms_to_frame(symptoms)
        scores = np.asarray(self.model.predict_proba(frame)[0], dtype=float)
        order = np.argsort(scores)[::-1][:k]

        results: list[dict[str, Any]] = []
        for idx in order:
            label = self.classes[int(idx)]
            score = float(scores[int(idx)])
            results.append(
                {
                    "disease": label,
                    "score": round(score, 6),
                    "score_pct": round(score * 100.0, 1),
                    "description": DISEASE_DESCRIPTIONS.get(
                        label, "No summary available for this label."
                    ),
                    "info_label": INFO_DISCLAIMER_LABEL,
                }
            )

        top1 = results[0]["score"]
        top2 = results[1]["score"] if len(results) > 1 else 0.0
        margin = top1 - top2

        inconclusive_reasons: list[str] = []
        if top1 < INCONCLUSIVE_MIN_TOP_SCORE:
            inconclusive_reasons.append(
                f"Top model match score ({results[0]['score_pct']}%) is below the {int(INCONCLUSIVE_MIN_TOP_SCORE * 100)}% clarity threshold."
            )
        if len(results) > 1 and margin < INCONCLUSIVE_MIN_MARGIN:
            inconclusive_reasons.append(
                f"Top two candidates differ by only {round(margin * 100, 1)} percentage points (threshold: {int(INCONCLUSIVE_MIN_MARGIN * 100)} pts)."
            )

        inconclusive = len(inconclusive_reasons) > 0
        few_symptoms_hint = len(normalized_symptoms) < FEW_SYMPTOMS_THRESHOLD
        red_flag_info = check_red_flags(normalized_symptoms)

        top_disease = results[0]["disease"]
        explanation = self.explain_top_prediction(normalized_symptoms, top_disease)
        suggestions = self.suggest_next_symptoms(
            normalized_symptoms, [r["disease"] for r in results[:3]], limit=4
        )

        return {
            "selected_symptoms": [
                {
                    "name": sym,
                    "label": get_display_label(sym),
                    "category": self.catalog_by_name[sym]["category"],
                }
                for sym in normalized_symptoms
            ],
            "n_selected": len(normalized_symptoms),
            "few_symptoms_hint": few_symptoms_hint,
            "inconclusive": inconclusive,
            "inconclusive_reason": " ".join(inconclusive_reasons),
            "results": results,
            "explanation": {
                "target_disease": top_disease,
                "contributions": explanation,
            },
            "suggested_next_symptoms": suggestions,
            "red_flag": red_flag_info["red_flag"],
            "red_flag_message": red_flag_info["red_flag_message"],
            "red_flag_reasons": red_flag_info["red_flag_reasons"],
            "score_label": "Model match score (not a calibrated probability or diagnosis)",
            "disclaimer": self.metadata["disclaimer"],
        }

    def get_public_model_info(self) -> dict[str, Any]:
        """Return safe public metadata subset without internal filesystem paths."""
        return {
            "model_name": self.metadata.get("model_name"),
            "pipeline_steps": self.metadata.get("pipeline_steps"),
            "selection_rule": self.metadata.get("selection_rule"),
            "created_utc": self.metadata.get("created_utc"),
            "n_features": self.metadata.get("n_features"),
            "n_classes": self.metadata.get("n_classes"),
            "library_versions": self.metadata.get("library_versions"),
            "training_data": self.metadata.get("training_data"),
            "cross_validation": self.metadata.get("cross_validation"),
            "reality_check": self.metadata.get("reality_check"),
            "limitations": self.metadata.get("limitations"),
            "features_never_observed_as_1": self.metadata.get("features_never_observed_as_1"),
            "output_note": self.metadata.get("output_note"),
            "disclaimer": self.metadata.get("disclaimer"),
            "inconclusive_thresholds": {
                "min_top_score": INCONCLUSIVE_MIN_TOP_SCORE,
                "min_top2_margin": INCONCLUSIVE_MIN_MARGIN,
            },
            "categories": CATEGORIES,
        }
