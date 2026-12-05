# Symptom-to-disease classification: report
*Generated 2026-12-05 07:08 UTC from `symbipredict_2022.csv`.*

> **Educational machine-learning project. NOT a medical tool. Outputs are not diagnoses, medical advice or validated probabilities and must not be used for health decisions.**

## 1. Dataset checks
| Check | Result |
| --- | --- |
| Rows in the uploaded file | 4,961 |
| Rows usable after value checks | 4,961 |
| Symptom (feature) columns | 132 |
| Target column | prognosis |
| Disease labels (classes) | 41 |
| Missing symptom cells | 0 |
| Symptom cells not equal to 0/1 | 0 |
| Exact duplicate rows (extra copies) | 4,657  (93.9% of rows) |
| Unique examples (symptoms + label) | 304 |
| Distinct symptom patterns | 304 |
| Symptom patterns that have 2+ different labels | 0 |
| Rows with no symptoms at all | 0 |
| Symptom columns that are always 0 (no information) | 1  ['fluid_overload'] |
| Symptom columns that are always 1 | 0 |
| Examples per class (original rows): min / median / max | 121 / 121 / 121 |

Exact duplicates were removed before evaluation: 4,657 rows removed, 304 unique examples kept. No synthetic oversampling was used.

Unique examples per class: min 5, median 7, max 10.

Column names changed: `spotting_ urination` -> `spotting_urination`, `foul_smell_of urine` -> `foul_smell_of_urine`, `dischromic _patches` -> `dischromic_patches`, `fluid_overload` -> `fluid_overload.1`.

The file repeats the column header(s) ['fluid_overload']; each repeat was kept as a separate column (always-zero symptom columns: ['fluid_overload']).

## 2. Evaluation design
Stratified 5-fold cross-validation (shuffled, seed 42) on the 304 unique examples. All models are scikit-learn pipelines, so any preprocessing is fitted on training folds only. Test folds hold about 1.5 examples per disease, so estimates are uncertain.

## 3. Cross-validation results (mean ± std across folds)
| Model (5-fold stratified CV) | Accuracy | Balanced accuracy | Macro F1 | Weighted F1 |
| --- | --- | --- | --- | --- |
| Logistic Regression | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| SVM (RBF kernel) | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| Random Forest | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| Dummy baseline | 0.033 ± 0.000 | 0.024 ± 0.000 | 0.002 ± 0.000 | 0.002 ± 0.000 |

Main comparison metrics: macro F1 and balanced accuracy. Pure guessing would score about 0.024. **Selected model: Logistic Regression** (highest mean macro F1 among non-baseline models).

## 4. Most frequent confusions (held-out predictions)

**Dummy baseline**: 294 of 304 held-out examples misclassified.

**Logistic Regression**: 0 of 304 held-out examples misclassified.

**SVM (RBF kernel)**: 0 of 304 held-out examples misclassified.

**Random Forest**: 0 of 304 held-out examples misclassified.

## 5. Reality check: near-duplicates
- 100% of unique examples have another unique example differing by at most 1 symptom.
- 92% of held-out examples had a training example differing by at most 1 symptom.
- A trivial rule that copies the label of the nearest training example scored 100%.
- 80 of 131 symptoms that occur at all appear in only one disease.

## 6. Limitations
- Only 5 to 10 unique examples per disease (median 7); cross-validation estimates are therefore uncertain.
- 94% of the usable rows were exact duplicates (4,657 of 4,961); only 304 distinct examples exist.
- Near-duplicate check: 92% of held-out examples had a training example within 1 symptom, and a no-learning 'copy the nearest example' rule scored 100%. Cross-validation scores are therefore probably optimistic.
- Every class had exactly 121 rows in the uploaded file, which is unusual for real-world data and suggests the data may be artificial or template-generated.
- Unknown provenance: how, when and from whom the data was collected, and whether clinicians reviewed it, is not known; the data may be artificial or template-generated.
- No external validation on independent data (other sources, sites, countries or time periods).
- Symptoms only: no age, sex, history, severity, duration, examination or test results.
- Closed list of diseases; the model cannot answer 'none of these' or flag urgency.
- Model scores are not calibrated probabilities.
- Unsuitable for real-world health decisions.

**Good cross-validation scores do not mean this model works for real patients. It is unsuitable for real-world health decisions.**

## 7. Files in this folder
- `symptom_model.joblib`: fitted model (load with `joblib.load`; use the same scikit-learn version if possible)
- `model_metadata.json`: symptom names in input order, class labels, input encoding, settings
- `predict_example.py`: standalone demo script (`python predict_example.py --list-symptoms`)
- `cv_results.csv`, `cv_model_comparison.png`, `confusion_matrix_best_model.png`
