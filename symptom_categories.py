"""Symptom categorization and human-friendly display labels.

Every one of the 132 binary symptom features in model_metadata.json is mapped
to exactly one body-area / clinical-grouping category, with typo-corrected
display labels (used in the UI only; raw feature names are always preserved
for model inference).
"""

from __future__ import annotations

CATEGORIES: list[dict[str, str]] = [
    {
        "id": "general",
        "name": "General, Fever & Metabolic",
        "short_name": "General & Fever",
        "icon": "thermometer",
        "description": "Fever, fatigue, chills, sweating, weight, and metabolic signs",
    },
    {
        "id": "skin",
        "name": "Skin, Hair & Nails",
        "short_name": "Skin & Nails",
        "icon": "droplet",
        "description": "Rashes, itching, patches, lesions, and nail changes",
    },
    {
        "id": "head_neuro",
        "name": "Head & Neurological",
        "short_name": "Head & Neuro",
        "icon": "brain",
        "description": "Headache, balance, speech, consciousness, and limb weakness",
    },
    {
        "id": "eyes_ent",
        "name": "Eyes, Nose & Throat",
        "short_name": "Eyes & ENT",
        "icon": "eye",
        "description": "Vision, eyes, sinuses, nose, mouth, and throat symptoms",
    },
    {
        "id": "chest_heart",
        "name": "Chest, Lungs & Heart",
        "short_name": "Chest & Heart",
        "icon": "heart-pulse",
        "description": "Breathing, cough, sputum, chest pain, and heart rhythm",
    },
    {
        "id": "stomach_gi",
        "name": "Stomach & Digestion",
        "short_name": "Digestion",
        "icon": "stomach",
        "description": "Abdominal pain, nausea, bowel habits, and liver signs",
    },
    {
        "id": "urinary_repro",
        "name": "Urinary & Reproductive",
        "short_name": "Urinary",
        "icon": "flask",
        "description": "Urination discomfort, urine appearance, and menstrual signs",
    },
    {
        "id": "muscles_joints",
        "name": "Muscles, Joints & Circulation",
        "short_name": "Muscles & Joints",
        "icon": "bone",
        "description": "Joint pain, stiffness, muscle weakness, and limb swelling/veins",
    },
    {
        "id": "mental_history",
        "name": "Mood, Lifestyle & History",
        "short_name": "Mood & History",
        "icon": "clipboard",
        "description": "Mood, concentration, exposures, and medical history factors",
    },
]

CATEGORY_BY_ID: dict[str, dict[str, str]] = {c["id"]: c for c in CATEGORIES}

# Explicit 1-to-1 mapping of all 132 feature_names -> category id
SYMPTOM_CATEGORY_MAP: dict[str, str] = {
    # General, Fever & Metabolic (20)
    "shivering": "general",
    "chills": "general",
    "fatigue": "general",
    "weight_gain": "general",
    "cold_hands_and_feets": "general",
    "weight_loss": "general",
    "lethargy": "general",
    "irregular_sugar_level": "general",
    "high_fever": "general",
    "sweating": "general",
    "dehydration": "general",
    "mild_fever": "general",
    "fluid_overload": "general",
    "fluid_overload.1": "general",
    "swelled_lymph_nodes": "general",
    "malaise": "general",
    "obesity": "general",
    "enlarged_thyroid": "general",
    "excessive_hunger": "general",
    "increased_appetite": "general",
    "toxic_look_(typhos)": "general",
    # Skin, Hair & Nails (17)
    "itching": "skin",
    "skin_rash": "skin",
    "nodal_skin_eruptions": "skin",
    "yellowish_skin": "skin",
    "bruising": "skin",
    "brittle_nails": "skin",
    "red_spots_over_body": "skin",
    "dischromic_patches": "skin",
    "pus_filled_pimples": "skin",
    "blackheads": "skin",
    "scurring": "skin",
    "skin_peeling": "skin",
    "silver_like_dusting": "skin",
    "small_dents_in_nails": "skin",
    "inflammatory_nails": "skin",
    "blister": "skin",
    "red_sore_around_nose": "skin",
    "yellow_crust_ooze": "skin",
    # Head & Neurological (10)
    "headache": "head_neuro",
    "weakness_in_limbs": "head_neuro",
    "dizziness": "head_neuro",
    "slurred_speech": "head_neuro",
    "spinning_movements": "head_neuro",
    "loss_of_balance": "head_neuro",
    "unsteadiness": "head_neuro",
    "weakness_of_one_body_side": "head_neuro",
    "altered_sensorium": "head_neuro",
    "coma": "head_neuro",
    # Eyes, Nose & Throat (16)
    "continuous_sneezing": "eyes_ent",
    "ulcers_on_tongue": "eyes_ent",
    "patches_in_throat": "eyes_ent",
    "sunken_eyes": "eyes_ent",
    "pain_behind_the_eyes": "eyes_ent",
    "yellowing_of_eyes": "eyes_ent",
    "blurred_and_distorted_vision": "eyes_ent",
    "throat_irritation": "eyes_ent",
    "redness_of_eyes": "eyes_ent",
    "sinus_pressure": "eyes_ent",
    "runny_nose": "eyes_ent",
    "puffy_face_and_eyes": "eyes_ent",
    "drying_and_tingling_lips": "eyes_ent",
    "loss_of_smell": "eyes_ent",
    "watering_from_eyes": "eyes_ent",
    "visual_disturbances": "eyes_ent",
    # Chest, Lungs & Heart (10)
    "cough": "chest_heart",
    "breathlessness": "chest_heart",
    "phlegm": "chest_heart",
    "congestion": "chest_heart",
    "chest_pain": "chest_heart",
    "fast_heart_rate": "chest_heart",
    "mucoid_sputum": "chest_heart",
    "rusty_sputum": "chest_heart",
    "blood_in_sputum": "chest_heart",
    "palpitations": "chest_heart",
    # Stomach & Digestion (20)
    "stomach_pain": "stomach_gi",
    "acidity": "stomach_gi",
    "vomiting": "stomach_gi",
    "indigestion": "stomach_gi",
    "nausea": "stomach_gi",
    "loss_of_appetite": "stomach_gi",
    "constipation": "stomach_gi",
    "abdominal_pain": "stomach_gi",
    "diarrhoea": "stomach_gi",
    "acute_liver_failure": "stomach_gi",
    "swelling_of_stomach": "stomach_gi",
    "pain_during_bowel_movements": "stomach_gi",
    "pain_in_anal_region": "stomach_gi",
    "bloody_stool": "stomach_gi",
    "irritation_in_anus": "stomach_gi",
    "passage_of_gases": "stomach_gi",
    "internal_itching": "stomach_gi",
    "belly_pain": "stomach_gi",
    "stomach_bleeding": "stomach_gi",
    "distention_of_abdomen": "stomach_gi",
    # Urinary & Reproductive (9)
    "burning_micturition": "urinary_repro",
    "spotting_urination": "urinary_repro",
    "dark_urine": "urinary_repro",
    "yellow_urine": "urinary_repro",
    "bladder_discomfort": "urinary_repro",
    "foul_smell_of_urine": "urinary_repro",
    "continuous_feel_of_urine": "urinary_repro",
    "abnormal_menstruation": "urinary_repro",
    "polyuria": "urinary_repro",
    # Muscles, Joints & Circulation (16)
    "joint_pain": "muscles_joints",
    "muscle_wasting": "muscles_joints",
    "back_pain": "muscles_joints",
    "neck_pain": "muscles_joints",
    "cramps": "muscles_joints",
    "swollen_legs": "muscles_joints",
    "swollen_blood_vessels": "muscles_joints",
    "swollen_extremeties": "muscles_joints",
    "knee_pain": "muscles_joints",
    "hip_joint_pain": "muscles_joints",
    "muscle_weakness": "muscles_joints",
    "stiff_neck": "muscles_joints",
    "swelling_joints": "muscles_joints",
    "movement_stiffness": "muscles_joints",
    "muscle_pain": "muscles_joints",
    "prominent_veins_on_calf": "muscles_joints",
    "painful_walking": "muscles_joints",
    # Mood, Lifestyle & History (11)
    "anxiety": "mental_history",
    "mood_swings": "mental_history",
    "restlessness": "mental_history",
    "extra_marital_contacts": "mental_history",
    "depression": "mental_history",
    "irritability": "mental_history",
    "family_history": "mental_history",
    "lack_of_concentration": "mental_history",
    "receiving_blood_transfusion": "mental_history",
    "receiving_unsterile_injections": "mental_history",
    "history_of_alcohol_consumption": "mental_history",
}

# Fix dataset typos and clarify technical feature names in UI labels only.
SYMPTOM_LABEL_OVERRIDES: dict[str, str] = {
    "cold_hands_and_feets": "Cold hands and feet",
    "swollen_extremeties": "Swollen extremities",
    "scurring": "Skin scarring",
    "burning_micturition": "Burning urination (micturition)",
    "spotting_urination": "Spotting during urination",
    "polyuria": "Frequent urination (polyuria)",
    "altered_sensorium": "Altered consciousness / confusion",
    "toxic_look_(typhos)": "Toxic look (severe illness)",
    "dischromic_patches": "Discoloured skin patches",
    "nodal_skin_eruptions": "Nodal skin eruptions (bumps)",
    "silver_like_dusting": "Silver-like skin scaling",
    "swelled_lymph_nodes": "Swollen lymph nodes",
    "malaise": "General malaise (feeling unwell)",
    "phlegm": "Phlegm (mucus)",
    "mucoid_sputum": "Clear/white phlegm (mucoid sputum)",
    "rusty_sputum": "Rusty-coloured sputum",
    "blood_in_sputum": "Blood in sputum",
    "fluid_overload": "Fluid overload (unused col 1)",
    "fluid_overload.1": "Fluid overload",
    "extra_marital_contacts": "High-risk / extra-marital sexual contacts",
    "foul_smell_of_urine": "Foul-smelling urine",
    "continuous_feel_of_urine": "Continuous urge to urinate",
    "distention_of_abdomen": "Abdominal distention (bloating)",
    "pain_during_bowel_movements": "Pain during bowel movements",
    "pain_in_anal_region": "Anal pain",
    "irritation_in_anus": "Anal irritation",
    "weakness_of_one_body_side": "Weakness on one side of body",
    "spinning_movements": "Spinning sensation (vertigo)",
    "blurred_and_distorted_vision": "Blurred or distorted vision",
}


def get_display_label(raw_name: str) -> str:
    """Return a clean, typo-corrected human-friendly label for a raw feature name."""
    if raw_name in SYMPTOM_LABEL_OVERRIDES:
        return SYMPTOM_LABEL_OVERRIDES[raw_name]
    cleaned = raw_name.replace("_", " ").strip()
    if not cleaned:
        return raw_name
    return cleaned[0].upper() + cleaned[1:]


def get_symptom_catalog(feature_names: list[str]) -> list[dict[str, str]]:
    """Build the ordered symptom catalog and validate 1-to-1 category coverage."""
    feature_set = set(feature_names)
    mapped_set = set(SYMPTOM_CATEGORY_MAP.keys())
    missing = feature_set - mapped_set
    extra = mapped_set - feature_set
    if missing or extra:
        raise ValueError(
            f"Symptom category mapping mismatch. Missing: {sorted(missing)}, Extra: {sorted(extra)}"
        )

    catalog: list[dict[str, str]] = []
    for raw_name in feature_names:
        cat_id = SYMPTOM_CATEGORY_MAP[raw_name]
        if cat_id not in CATEGORY_BY_ID:
            raise ValueError(f"Unknown category '{cat_id}' for symptom '{raw_name}'")
        cat = CATEGORY_BY_ID[cat_id]
        label = get_display_label(raw_name)
        catalog.append(
            {
                "name": raw_name,
                "label": label,
                "category": cat_id,
                "category_name": cat["name"],
                "category_short": cat["short_name"],
            }
        )
    return catalog
