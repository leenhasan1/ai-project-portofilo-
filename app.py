#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import hashlib
import json
import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)
CORS(app)

BASE_DIR = os.getcwd()
DATA_PATH = os.path.join(BASE_DIR, "sample_meals_100g.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "meal_matcher.pkl")

BASIS_LABEL = "per_100g"
UI_NOTE = "ملاحظة: جميع القيم الغذائية ومعايير التوافق محسوبة لكل 100 غرام من الصنف الغذائي وفق المعايير التغذوية الإرشادية المعتمدة."

NUTRIENT_COLS = [
    "calories",
    "protein",
    "carbs",
    "fat",
    "sugar",
    "sodium",
    "cholesterol",
    "iron",
    "magnesium",
    "vit_c",
    "vit_b12",
    "vit_d",
]

FLAG_COLS = [
    "is_healthy_friendly",
    "is_diabetic_friendly",
    "is_hypertension_friendly",
    "is_lipid_friendly",
    "is_keto",
    "is_mediterranean",
    "is_vegetarian_strict",
]

MEDICAL_LIMITS = {
    "diabetes": {
        "ideal": {"max_sugar": 5.0, "max_carbs": 30.0},
        "acceptable": {"max_sugar": 10.0, "max_carbs": 45.0},
        "reference": "ADA / FDA Low-Sugar Guidelines",
    },
    "hypertension": {
        "ideal": {"max_sodium": 140.0},
        "acceptable": {"max_sodium": 300.0},
        "reference": "AHA / DASH & FDA Low-Sodium Standard (<=140mg)",
    },
    "high_cholesterol": {
        "ideal": {"max_fat": 10.0, "max_cholesterol": 30.0},
        "acceptable": {"max_fat": 15.0, "max_cholesterol": 60.0},
        "reference": "NCEP ATP III (TLC) / AHA Lipid Guidelines",
    },
}

CONDITION_MAP = {
    "healthy": "healthy",
    "none": "healthy",
    "سليم": "healthy",
    "diabetes": "diabetes",
    "diabetic": "diabetes",
    "سكري": "diabetes",
    "سكر": "diabetes",
    "hypertension": "hypertension",
    "pressure": "hypertension",
    "ضغط": "hypertension",
    "lipid": "high_cholesterol",
    "cholesterol": "high_cholesterol",
    "high_cholesterol": "high_cholesterol",
    "شحوم": "high_cholesterol",
}

CONDITION_AR_LABELS = {
    "healthy": "سليم",
    "diabetes": "سكر",
    "hypertension": "ضغط",
    "high_cholesterol": "شحوم",
}

SERVED_HISTORY = {}


def load_meals_dataset(csv_path, chunk_size=100000):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    chunks = []
    for chunk in pd.read_csv(csv_path, chunksize=chunk_size):
        chunk.columns = [c.strip() for c in chunk.columns]

        for col in NUTRIENT_COLS:
            if col in chunk.columns:
                vals = pd.to_numeric(chunk[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
                chunk[col] = vals.round(2)
            else:
                chunk[col] = 0.0

        for flag in FLAG_COLS:
            if flag in chunk.columns:
                chunk[flag] = pd.to_numeric(chunk[flag], errors="coerce").fillna(0).astype(int)
            else:
                chunk[flag] = 0

        if "fdc_id" in chunk.columns:
            chunk["fdc_id"] = pd.to_numeric(chunk["fdc_id"], errors="coerce")

        if "meal_name" not in chunk.columns and "description" in chunk.columns:
            chunk["meal_name"] = chunk["description"].astype(str).str.strip()
        elif "meal_name" in chunk.columns:
            chunk["meal_name"] = chunk["meal_name"].fillna("").astype(str).str.strip()
        else:
            chunk["meal_name"] = ""

        if "ingredients" in chunk.columns:
            chunk["ingredients"] = chunk["ingredients"].fillna("").astype(str).str.strip()
        else:
            chunk["ingredients"] = ""

        chunks.append(chunk)

    return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()


def build_and_save_matcher(df, cols, threshold=1.0):
    valid_cols = [c for c in cols if c in df.columns]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[valid_cols])
    n_nb = min(30, max(1, len(df)))
    matcher = NearestNeighbors(n_neighbors=n_nb, metric="euclidean")
    matcher.fit(X_scaled)

    artifact = {
        "scaler": scaler,
        "matcher": matcher,
        "feature_cols": valid_cols,
        "match_rate_threshold": float(threshold),
    }
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(artifact, MODEL_PATH)
    return artifact


MEALS_DF = load_meals_dataset(DATA_PATH)
if os.path.exists(MODEL_PATH):
    MODEL_ARTIFACT = joblib.load(MODEL_PATH)
else:
    MODEL_ARTIFACT = build_and_save_matcher(MEALS_DF, NUTRIENT_COLS)

SCALER = MODEL_ARTIFACT.get("scaler")
MATCHER = MODEL_ARTIFACT.get("matcher")
MODEL_FEATURES = [c for c in (MODEL_ARTIFACT.get("feature_cols") or NUTRIENT_COLS) if c in MEALS_DF.columns]


def normalize_conditions(raw_conditions):
    if not raw_conditions:
        return ["healthy"]
    if isinstance(raw_conditions, str):
        raw_list = [raw_conditions]
    elif isinstance(raw_conditions, list):
        raw_list = raw_conditions
    else:
        return ["healthy"]

    conds = []
    for item in raw_list:
        key = str(item).strip().lower()
        mapped = CONDITION_MAP.get(key)
        if mapped and mapped not in conds:
            conds.append(mapped)

    if len(conds) > 1 and "healthy" in conds:
        conds = [c for c in conds if c != "healthy"]

    return conds if conds else ["healthy"]


def get_healthy_values_for_conditions(conds):
    active = [c for c in conds if c != "healthy"]
    healthy_vals = {
        "basis": BASIS_LABEL,
        "sugar_ideal_max_g": 15.0,
        "carbs_ideal_max_g": None,
        "sodium_ideal_max_mg": 500.0,
        "fat_ideal_max_g": None,
        "cholesterol_ideal_max_mg": None,
        "protein_min_g": 5.0,
        "calories_range_kcal": "120 - 450",
    }

    if "diabetes" in active:
        healthy_vals["sugar_ideal_max_g"] = MEDICAL_LIMITS["diabetes"]["ideal"]["max_sugar"]
        healthy_vals["carbs_ideal_max_g"] = MEDICAL_LIMITS["diabetes"]["ideal"]["max_carbs"]
    if "hypertension" in active:
        healthy_vals["sodium_ideal_max_mg"] = MEDICAL_LIMITS["hypertension"]["ideal"]["max_sodium"]
    if "high_cholesterol" in active:
        healthy_vals["fat_ideal_max_g"] = MEDICAL_LIMITS["high_cholesterol"]["ideal"]["max_fat"]
        healthy_vals["cholesterol_ideal_max_mg"] = MEDICAL_LIMITS["high_cholesterol"]["ideal"]["max_cholesterol"]

    return healthy_vals


def build_consultation_text(conds):
    active = [c for c in conds if c != "healthy"]
    labels_str = " + ".join(CONDITION_AR_LABELS.get(c, c) for c in conds)

    if not active:
        return (
            "استشارة الحالة (سليم) لكل 100 غرام: اختر أصنافاً متوازنة السعرات (120-450 kcal) "
            "ببروتين جيد (>=5g) وسكر معتدل (<=15g) وصوديوم معتدل (<=500mg)."
        )

    parts = [f"استشارة الحالة ({labels_str}) لكل 100 غرام:"]
    if "diabetes" in active:
        d = MEDICAL_LIMITS["diabetes"]
        parts.append(
            f"للسكر: المثالي سكر <= {d['ideal']['max_sugar']}g وكارب <= {d['ideal']['max_carbs']}g "
            f"(المقبول حتى سكر {d['acceptable']['max_sugar']}g وكارب {d['acceptable']['max_carbs']}g)."
        )
    if "hypertension" in active:
        h = MEDICAL_LIMITS["hypertension"]
        parts.append(
            f"للضغط: المثالي صوديوم <= {h['ideal']['max_sodium']}mg "
            f"(المقبول حتى {h['acceptable']['max_sodium']}mg) وفق معيار DASH/FDA."
        )
    if "high_cholesterol" in active:
        c = MEDICAL_LIMITS["high_cholesterol"]
        parts.append(
            f"للشحوم: المثالي دهون <= {c['ideal']['max_fat']}g وكوليسترول <= {c['ideal']['max_cholesterol']}mg "
            f"(المقبول حتى دهون {c['acceptable']['max_fat']}g وكوليسترول {c['acceptable']['max_cholesterol']}mg)."
        )
    return " ".join(parts)


def filter_by_tier(df, active_conds, tier="ideal"):
    filtered = df.copy()
    if not active_conds:
        substantive = filtered[(filtered["calories"] >= 30.0) & (filtered["sugar"] <= 15.0) & (filtered["sodium"] <= 500.0)]
        return substantive if len(substantive) >= 30 else filtered[filtered["calories"] >= 20.0]

    for cond in active_conds:
        limits = MEDICAL_LIMITS.get(cond, {}).get(tier, {})
        if "max_sugar" in limits and "sugar" in filtered.columns:
            filtered = filtered[filtered["sugar"] <= float(limits["max_sugar"])]
        if "max_carbs" in limits and "carbs" in filtered.columns:
            filtered = filtered[filtered["carbs"] <= float(limits["max_carbs"])]
        if "max_sodium" in limits and "sodium" in filtered.columns:
            filtered = filtered[filtered["sodium"] <= float(limits["max_sodium"])]
        if "max_fat" in limits and "fat" in filtered.columns:
            filtered = filtered[filtered["fat"] <= float(limits["max_fat"])]
        if "max_cholesterol" in limits and "cholesterol" in filtered.columns:
            filtered = filtered[filtered["cholesterol"] <= float(limits["max_cholesterol"])]
    return filtered


def apply_medical_constraints(df, conds, min_needed=30):
    active = [c for c in conds if c != "healthy"]
    ideal_df = filter_by_tier(df, active, tier="ideal")
    if not active:
        return ideal_df if not ideal_df.empty else df.copy()

    if len(ideal_df) >= min_needed:
        return ideal_df

    acc_df = filter_by_tier(df, active, tier="acceptable")
    if not acc_df.empty:
        ideal_idx = set(ideal_df.index)
        rest_acc = acc_df[~acc_df.index.isin(ideal_idx)]
        return pd.concat([ideal_df, rest_acc], ignore_index=False)

    return ideal_df


def meal_unique_key(row_idx, row):
    if "fdc_id" in row and pd.notna(row["fdc_id"]):
        return f"fdc_{int(row['fdc_id'])}_{int(row_idx)}"
    return f"idx_{int(row_idx)}"


def serialize_meal(row_idx, row, consultation_text="", healthy_vals=None):
    payload = {
        "row_index": int(row_idx),
        "fdc_id": int(row["fdc_id"]) if "fdc_id" in row and pd.notna(row["fdc_id"]) else None,
        "meal_name": str(row.get("meal_name", "")),
        "ingredients": str(row.get("ingredients", "")),
        "basis": BASIS_LABEL,
        "consultation": consultation_text,
        "healthy_values": healthy_vals or {},
    }
    for col in NUTRIENT_COLS:
        payload[col] = round(float(row.get(col, 0.0)), 2)
    for flag in FLAG_COLS:
        payload[flag] = int(row.get(flag, 0))
    return payload


def make_state_key(conds, activity, bmr):
    sig = {
        "conditions": sorted(conds),
        "activity": str(activity).strip().lower(),
        "bmr": round(float(bmr or 0.0), 2),
    }
    return hashlib.md5(json.dumps(sig, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


@app.errorhandler(Exception)
def handle_unexpected_error(err):
    return jsonify({"error": str(err)}), 500


@app.get("/health")
def health_check():
    return jsonify({
        "status": "ok",
        "rows_loaded": int(len(MEALS_DF)),
        "dataset": os.path.basename(DATA_PATH),
        "model_loaded": MODEL_ARTIFACT is not None,
        "model_path": MODEL_PATH,
        "basis": BASIS_LABEL,
        "note": UI_NOTE,
        "medical_limits": MEDICAL_LIMITS,
    })


@app.post("/get_smart_meals")
def get_smart_meals():
    payload = request.get_json(silent=True) or {}
    conds = normalize_conditions(payload.get("conditions") or [])
    activity = str(payload.get("activity") or "low").lower()
    bmr = float(payload.get("bmr") or 0)
    top_k = max(1, min(int(payload.get("top_k") or 30), 30))

    consultation_text = build_consultation_text(conds)
    healthy_vals = get_healthy_values_for_conditions(conds)

    if MEALS_DF.empty:
        return jsonify([])

    filtered = apply_medical_constraints(MEALS_DF, conds, min_needed=top_k)
    if filtered.empty:
        return jsonify([])

    if bmr > 0 and "calories" in filtered.columns:
        multiplier = {"high": 0.45, "moderate": 0.35, "mid": 0.35}.get(activity, 0.30)
        target_cal = (bmr * multiplier) / 3.0
        filtered = filtered.assign(_cal_diff=(filtered["calories"] - target_cal).abs())
        filtered = filtered.sort_values(["_cal_diff", "protein"], ascending=[True, False])
    else:
        filtered = filtered.sort_values(["protein", "calories"], ascending=[False, True])

    state_key = make_state_key(conds, activity, bmr)
    seen_keys = SERVED_HISTORY.get(state_key, set())

    unseen_rows = []
    for idx, r in filtered.iterrows():
        k = meal_unique_key(idx, r)
        if k not in seen_keys:
            unseen_rows.append((idx, r, k))

    if not unseen_rows:
        seen_keys = set()
        for idx, r in filtered.iterrows():
            unseen_rows.append((idx, r, meal_unique_key(idx, r)))

    selected = unseen_rows[:top_k]
    for _, _, k in selected:
        seen_keys.add(k)
    SERVED_HISTORY[state_key] = seen_keys

    result = [
        serialize_meal(idx, r, consultation_text=consultation_text, healthy_vals=healthy_vals)
        for idx, r, _ in selected
    ]
    return jsonify(result)


@app.get("/search")
def search_meals():
    q = request.args.get("q", "").strip().lower()
    if not q:
        return jsonify([])

    name_mask = MEALS_DF["meal_name"].str.lower().str.contains(q, na=False)
    ing_mask = MEALS_DF["ingredients"].str.lower().str.contains(q, na=False)
    matched = MEALS_DF[name_mask | ing_mask].head(30)
    return jsonify([serialize_meal(idx, r) for idx, r in matched.iterrows()])


@app.post("/predict")
def predict_meal():
    payload = request.get_json(silent=True) or {}
    if MEALS_DF.empty:
        return jsonify({"error": "Dataset is empty"}), 400

    conds = normalize_conditions(payload.get("conditions") or [])
    consultation_text = build_consultation_text(conds)
    healthy_vals = get_healthy_values_for_conditions(conds)

    target_map = {
        "calories": float(payload.get("calories") or 0.0),
        "protein": float(payload.get("protein") or 0.0),
        "carbs": float(payload.get("carbs") or 0.0),
        "fat": float(payload.get("fat") if payload.get("fat") not in (None, "") else (payload.get("fats") or 0.0)),
        "sugar": float(payload.get("sugar") or 0.0),
        "sodium": float(payload.get("sodium") or 0.0),
        "cholesterol": float(payload.get("cholesterol") or 0.0),
        "iron": float(payload.get("iron") or 0.0),
        "magnesium": float(payload.get("magnesium") or 0.0),
        "vit_c": float(payload.get("vit_c") or 0.0),
    }

    if SCALER is not None and MATCHER is not None and MODEL_FEATURES:
        vec = [target_map.get(col, 0.0) for col in MODEL_FEATURES]
        q_df = pd.DataFrame([vec], columns=MODEL_FEATURES)
        q_scaled = SCALER.transform(q_df)
        _, idxs = MATCHER.kneighbors(q_scaled, n_neighbors=1)
        best_pos = int(idxs[0][0])
        best_row = MEALS_DF.iloc[best_pos]
        best_idx = best_row.name
    else:
        df = MEALS_DF.copy()
        dist_sq = pd.Series(0.0, index=df.index)
        for col, target_val in target_map.items():
            if col in df.columns:
                col_vals = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
                scale = max(float(col_vals.std()), 1.0)
                dist_sq = dist_sq + (((col_vals - target_val) / scale) ** 2)
        best_idx = dist_sq.idxmin()
        best_row = df.loc[best_idx]

    result = serialize_meal(best_idx, best_row, consultation_text=consultation_text, healthy_vals=healthy_vals)
    result["fats"] = result["fat"]
    return jsonify(result)


@app.get("/api/meals")
def list_meals():
    q = request.args.get("q", "").strip().lower()
    flag = request.args.get("flag", "").strip()
    strict = request.args.get("strict", default=0, type=int) == 1
    max_sugar = request.args.get("max_sugar", type=float)
    max_carbs = request.args.get("max_carbs", type=float)
    max_sodium = request.args.get("max_sodium", type=float)
    max_fat = request.args.get("max_fat", type=float)
    max_cholesterol = request.args.get("max_cholesterol", type=float)
    max_calories = request.args.get("max_calories", type=float)
    limit = min(max(request.args.get("limit", default=20, type=int), 1), 100)
    offset = max(request.args.get("offset", default=0, type=int), 0)

    df = MEALS_DF

    if q:
        name_mask = df["meal_name"].str.lower().str.contains(q, na=False)
        ing_mask = df["ingredients"].str.lower().str.contains(q, na=False)
        df = df[name_mask | ing_mask]

    if flag:
        df = df[df[flag] == 1] if (flag in df.columns and (df[flag] == 1).any()) else df
        if strict and flag in CONDITION_MAP.values():
            df = apply_medical_constraints(df, [flag])

    df = df[df["sugar"] <= round(float(max_sugar), 2)] if max_sugar is not None else df
    df = df[df["carbs"] <= round(float(max_carbs), 2)] if max_carbs is not None else df
    df = df[df["sodium"] <= round(float(max_sodium), 2)] if max_sodium is not None else df
    df = df[df["fat"] <= round(float(max_fat), 2)] if max_fat is not None else df
    df = df[df["cholesterol"] <= round(float(max_cholesterol), 2)] if max_cholesterol is not None else df
    df = df[df["calories"] <= round(float(max_calories), 2)] if max_calories is not None else df

    total = int(len(df))
    page = df.iloc[offset : offset + limit]

    return jsonify({
        "basis": BASIS_LABEL,
        "note": UI_NOTE,
        "total": total,
        "limit": limit,
        "offset": offset,
        "items": [serialize_meal(idx, r) for idx, r in page.iterrows()],
    })


@app.get("/api/meals/<int:fdc_id>")
def get_meal(fdc_id):
    if "fdc_id" not in MEALS_DF.columns:
        return jsonify({"error": "fdc_id column not found"}), 400
    matched = MEALS_DF[MEALS_DF["fdc_id"] == fdc_id]
    if matched.empty:
        return jsonify({"error": "Meal not found"}), 404
    best_idx = matched.index[0]
    return jsonify({
        "basis": BASIS_LABEL,
        "note": UI_NOTE,
        "meal": serialize_meal(best_idx, matched.iloc[0]),
    })


if __name__ == "__main__":
    print("REGISTERED ROUTES:", [str(r) for r in app.url_map.iter_rules()])
    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)

