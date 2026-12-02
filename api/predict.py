from http.server import BaseHTTPRequestHandler
from pathlib import Path
from functools import lru_cache
import json
import math

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"

MODEL_FILES = {
    "e1_phone": MODEL_DIR / "e1_phone_only.joblib",
    "e1_combined": MODEL_DIR / "e1_combined.joblib",
    "e2": MODEL_DIR / "e2_random_forest.joblib",
    "e3": MODEL_DIR / "e3_exhaustion.joblib",
}

# These are the midpoint encodings used by the research feature conversion.
B2_MIDPOINTS = {
    "0 minutes": 0.0,
    "1–15 minutes": 8.0,
    "16–30 minutes": 23.0,
    "31–45 minutes": 38.0,
    "46–60 minutes": 53.0,
}
B8_MIDPOINTS = {
    "Less than 2 hours": 1.0,
    "2 to less than 4 hours": 3.0,
    "4 to less than 6 hours": 5.0,
    "6 to less than 8 hours": 7.0,
    "8 hours or more": 9.0,
    "Not sure": np.nan,
}
B9_MIDPOINT_HOURS = {
    "Before 10:00 p.m.": 21.5,
    "10:00–10:59 p.m.": 22.5,
    "11:00–11:59 p.m.": 23.5,
    "12:00–12:59 a.m.": 0.5,
    "1:00 a.m. or later": 1.5,
}

ALLOWED = {
    "A2": {"Public university", "Private university"},
    "A4": {"18 - 20", "21 - 23", "24 - 26", "27 or above"},
    "A5": {"Man", "Woman"},
    "A6": {"1st year", "2nd year", "3rd year", "4th year", "5th year or above", "Postgraduate"},
    "A7": {"University hall / hostel", "Shared rented accommodation / mess", "With family", "Alone / other arrangement"},
    "A8": {"No", "Yes, part-time", "Yes, full-time"},
    "A9": {"Less than 1 hour", "1 to less than 2 hours", "2 to less than 4 hours", "4 hours or more"},
    "A10": {"Never", "1-2 days per week", "3-4 days per week", "5 or more days per week"},
    "E1": {"None", "A little", "Moderate", "High", "Very High"},
    "E2": {"Never", "Less than once a week", "1 - 2 nights a week", "3 - 4 nights a week", "5 - 7 nights a week"},
    "B6": {"Yes", "No", "It varies"},
    "B7": {
        "Academic work / study",
        "I usually do not use a phone near bedtime",
        "Messaging / calls",
        "News / browsing",
        "Other",
        "Social media scrolling",
        "Videos / entertainment / gaming",
    },
    "B2": set(B2_MIDPOINTS),
    "B8": set(B8_MIDPOINTS),
    "B9": set(B9_MIDPOINT_HOURS) | {"No consistent time"},
}


@lru_cache(maxsize=1)
def load_models():
    # Artifacts were saved with scikit-learn 1.6.1; keep that version pinned
    # in requirements.txt to preserve pickle compatibility.
    return {name: joblib.load(path) for name, path in MODEL_FILES.items()}


def require_category(group, key, value):
    if value not in ALLOWED[key]:
        raise ValueError(f"Invalid value for {key}: {value}")


def build_features(payload, models):
    academic = payload.get("academic") or {}
    phone = payload.get("phone") or {}
    sleep = payload.get("sleep") or {}

    required_academic = ["A2", "A4", "A5", "A6", "A7", "A8", "A9", "A10", "E1", "E2"]
    required_phone = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9"]

    for key in required_academic:
        if key not in academic:
            raise ValueError(f"Missing questionnaire field: {key}")
        require_category("academic", key, academic[key])

    for key in ["B2", "B6", "B7", "B8", "B9"]:
        if key not in phone:
            raise ValueError(f"Missing questionnaire field: {key}")
        require_category("phone", key, phone[key])

    nights = {}
    for key in ["B1", "B3", "B4", "B5"]:
        if key not in phone:
            raise ValueError(f"Missing questionnaire field: {key}")
        try:
            value = int(phone[key])
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be an integer from 0 to 7.")
        if value < 0 or value > 7:
            raise ValueError(f"{key} must be between 0 and 7 nights per week.")
        nights[key] = value

    try:
        c2 = float(sleep.get("C2"))
    except (TypeError, ValueError):
        raise ValueError("C2 must be a numeric sleep duration in hours.")
    if not 4.0 <= c2 <= 10.0:
        raise ValueError("C2 must be between 4 and 10 hours, matching the observed research-data range.")

    b9 = phone["B9"]
    if b9 == "No consistent time":
        b9_sin = np.nan
        b9_cos = np.nan
        b9_no_consistent = 1.0
    else:
        bedtime_hours = B9_MIDPOINT_HOURS[b9]
        angle = 2.0 * math.pi * bedtime_hours / 24.0
        b9_sin = math.sin(angle)
        b9_cos = math.cos(angle)
        b9_no_consistent = 0.0

    # "None" for workload and "Not sure" for daily screen time were treated
    # as missing values and are handled by the saved pipeline's imputers.
    workload = np.nan if academic["E1"] == "None" else academic["E1"]

    row = {
        "A2": academic["A2"],
        "A4": academic["A4"],
        "A5": academic["A5"],
        "A6": academic["A6"],
        "A7": academic["A7"],
        "A8": academic["A8"],
        "A9": academic["A9"],
        "A10": academic["A10"],
        "E1": workload,
        "E2": academic["E2"],
        "B1_nights": nights["B1"],
        "B2_active_minutes_midpoint": B2_MIDPOINTS[phone["B2"]],
        "B3_nights": nights["B3"],
        "B4_nights": nights["B4"],
        "B5_nights": nights["B5"],
        "B6_notifications": phone["B6"],
        "B7_primary_use": phone["B7"],
        "B8_screen_hours_midpoint": B8_MIDPOINTS[phone["B8"]],
        "B9_bedtime_sin": b9_sin,
        "B9_bedtime_cos": b9_cos,
        "B9_no_consistent_time": b9_no_consistent,
        "C2_numeric": c2,
    }

    combined_columns = list(models["e1_combined"].feature_names_in_)
    phone_columns = list(models["e1_phone"].feature_names_in_)
    e3_columns = list(models["e3"].feature_names_in_)

    combined_frame = pd.DataFrame([{col: row[col] for col in combined_columns}], columns=combined_columns)
    phone_frame = pd.DataFrame([{col: row[col] for col in phone_columns}], columns=phone_columns)
    e3_frame = pd.DataFrame([{col: row[col] for col in e3_columns}], columns=e3_columns)

    # C2 is deliberately absent from the E1 and E2 frames; it is used only by E3.
    return phone_frame, combined_frame, e3_frame


def make_predictions(payload):
    models = load_models()
    phone_frame, combined_frame, e3_frame = build_features(payload, models)

    e1_phone = float(np.asarray(models["e1_phone"].predict(phone_frame)).ravel()[0])
    e1_combined = float(np.asarray(models["e1_combined"].predict(combined_frame)).ravel()[0])

    e2_model = models["e2"]
    e2_class = int(np.asarray(e2_model.predict(combined_frame)).ravel()[0])
    e2_probabilities = np.asarray(e2_model.predict_proba(combined_frame)).ravel()
    classes = [int(value) for value in e2_model.classes_]
    short_index = classes.index(1)
    short_probability = float(e2_probabilities[short_index])

    e3_score = float(np.asarray(models["e3"].predict(e3_frame)).ravel()[0])

    return {
        "e1": {
            "phone_only_hours": round(e1_phone, 3),
            "combined_hours": round(e1_combined, 3),
            "phone_only_model": "Saved fixed-CatBoost pipeline",
            "combined_model": "Saved CV-selected CatBoost pipeline",
        },
        "e2": {
            "class_code": e2_class,
            "predicted_class": "Short sleep" if e2_class == 1 else "Non-short sleep",
            "short_sleep_probability": round(short_probability, 4),
            "non_short_sleep_probability": round(1.0 - short_probability, 4),
            "threshold": "C2 < 7 hours",
        },
        "e3": {
            "exhaustion_composite": round(e3_score, 3),
            "scale": "Exploratory six-item composite; original item coding 1–5",
        },
    }


class handler(BaseHTTPRequestHandler):
    def _send_json(self, status, body):
        encoded = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_OPTIONS(self):
        self._send_json(204, {})

    def do_GET(self):
        try:
            models = load_models()
            self._send_json(200, {
                "status": "ready",
                "models_loaded": len(models),
                "message": "SleepLens prediction API is ready."
            })
        except Exception:
            self._send_json(503, {
                "status": "unavailable",
                "error": "The saved model pipelines could not be loaded. Check the pinned Python dependencies."
            })

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 20000:
                self._send_json(400, {"error": "Invalid request size."})
                return
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            predictions = make_predictions(payload)
            self._send_json(200, {
                "status": "success",
                "predictions": predictions,
                "notice": "Research model outputs; not a clinical assessment."
            })
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
        except Exception:
            self._send_json(500, {
                "error": "Prediction failed. Check that the deployed model files and pinned dependencies are intact."
            })
