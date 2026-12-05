# predict_example.py
# Educational demo ONLY - this is NOT a medical tool. The numbers it prints are MODEL SCORES,
# not validated medical probabilities, and they must never be read as a diagnosis.
#
# Usage (run from any folder; needs pandas, numpy, scikit-learn and joblib):
#   python predict_example.py --list-symptoms
#   python predict_example.py --symptoms itching skin_rash nodal_skin_eruptions
import argparse
import difflib
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "symptom_model.joblib"
METADATA_PATH = HERE / "model_metadata.json"


def clean_name(name):
    return re.sub(r"_+", "_", re.sub(r"\s+", "_", str(name).strip()))


def load_model_and_metadata():
    model = joblib.load(MODEL_PATH)
    with open(METADATA_PATH, "r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    return model, metadata


def symptoms_to_frame(symptoms, feature_names):
    lookup = {name.lower(): name for name in feature_names}
    chosen, problems = [], []
    for symptom in symptoms:
        key = clean_name(symptom).lower()
        if key in lookup:
            chosen.append(lookup[key])
        else:
            close = difflib.get_close_matches(key, list(lookup), n=3, cutoff=0.6)
            hint = " Did you mean: " + ", ".join(lookup[c] for c in close) + "?" if close else ""
            problems.append("  '" + str(symptom) + "' is not a known symptom." + hint)
    if problems:
        raise ValueError("Unknown symptom name(s):\n" + "\n".join(problems))
    if not chosen:
        raise ValueError("Please give at least one symptom.")
    vector = np.zeros(len(feature_names), dtype=int)
    for name in set(chosen):
        vector[feature_names.index(name)] = 1
    return pd.DataFrame([vector], columns=feature_names)


def top_k_scores(model, metadata, symptoms, k=3):
    frame = symptoms_to_frame(symptoms, metadata["feature_names"])
    scores = model.predict_proba(frame)[0]
    order = np.argsort(scores)[::-1][:k]
    classes = np.asarray(model.classes_)
    return [(str(classes[i]), float(scores[i])) for i in order]


def main():
    parser = argparse.ArgumentParser(description="Educational demo: top model scores for a list of symptoms.")
    parser.add_argument("--symptoms", nargs="+", help="symptom names, for example: itching skin_rash")
    parser.add_argument("--list-symptoms", action="store_true", help="print every symptom name and exit")
    parser.add_argument("-k", type=int, default=3, help="how many labels to show (default 3)")
    args = parser.parse_args()

    model, metadata = load_model_and_metadata()
    if args.list_symptoms:
        print("\n".join(metadata["feature_names"]))
        return
    symptoms = args.symptoms
    if not symptoms:
        symptoms = metadata.get("example_symptoms", [])
        print("No --symptoms given; using the built-in example:", symptoms)
    print("Symptoms supplied:", symptoms)
    print("Top model scores (NOT diagnoses, NOT validated probabilities):")
    for rank, (label, score) in enumerate(top_k_scores(model, metadata, symptoms, args.k), start=1):
        print("  " + str(rank) + ". " + label.ljust(40) + " model score " + format(score, ".3f"))
    print()
    print(metadata["disclaimer"])


if __name__ == "__main__":
    main()
