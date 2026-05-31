"""
app.py
------
Wildlife Survival Predictor — Flask Web Server

This file is the software engineering layer of the project.
It takes the trained ML model (saved by main.py) and exposes it
as a web service that anyone can query through a browser.

How it works:
    1. When the server starts, it loads the trained model from disk
    2. When a user visits http://localhost:5000, it serves the webpage
    3. When the user submits an animal, the browser sends the details
       to /predict as JSON
    4. We encode the input exactly like training data, run it through
       the model, and return the survival probability as JSON
    5. The browser displays the result without reloading the page

Why Flask?
    Flask is a lightweight Python web framework. It maps URL routes
    to Python functions. When a browser requests /predict, Flask
    calls our predict() function and returns the result.

Why save/load the model rather than retrain?
    Training takes minutes and requires the full dataset. A prediction
    should take milliseconds. Separating training (main.py) from
    serving (app.py) is standard ML deployment practice.

Run with:
    python app.py
Then open: http://localhost:5000
"""

import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from flask import Flask, request, jsonify, render_template
import sys

# __file__ refers to the specific file that the code is currently written in 
sys.path.insert(0, str(Path(__file__).parent)) #  Built-in Python module that contains parameters specific to the system 

from src.features import FEATURE_COLUMNS, encode_month_cyclically

app = Flask(__name__) # Create Flask web app instance

# ── File paths ────────────────────────────────────────────────────────────────
MODEL_PATH    = Path("data/model.pkl")
SCALER_PATH   = Path("data/scaler.pkl")
FEATURES_PATH = Path("data/feature_columns.pkl")

# ── Load model once at startup ────────────────────────────────────────────────
# We load the model ONCE when the server starts, not on every request.
# Loading from disk takes ~100ms — doing it per request would make the
# app feel slow. Storing it in a module-level variable means it stays
# in memory for the lifetime of the server.

MODEL          = None
SCALER         = None
SAVED_FEATURES = None

def load_model_from_disk():
    """
    Load the trained model, scaler, and feature columns from disk.
    Called once when the server starts.

    If the files don't exist, the server still starts but /predict
    will return a helpful error message rather than crashing.
    """
    # Allows the function to modify the variables defined outside of it.
    global MODEL, SCALER, SAVED_FEATURES

    if not MODEL_PATH.exists():
        print(f"Model not found at {MODEL_PATH}")
        print(f"Run 'python main.py' first to train and save the model.")
        return

    # rb = "Read Binary" - required for opening .pkl files
    # Converts the file back into a Python object with load()
    with open(MODEL_PATH,    "rb") as f: MODEL          = pickle.load(f)
    with open(SCALER_PATH,   "rb") as f: SCALER         = pickle.load(f)
    with open(FEATURES_PATH, "rb") as f: SAVED_FEATURES = pickle.load(f)
    print("Model loaded successfully")


# ── UK Wildlife rescue centres ────────────────────────────────────────────────
# In a production system this would come from a database.
# For this project it's hardcoded — but the structure (list of dicts
# served as JSON) is exactly how a real API would work.

RESCUE_CENTRES = [
    {
        "name":       "RSPCA National Helpline",
        "phone":      "0300 1234 999",
        "address":    "National — 24hr helpline",
        "lat":        51.5074, "lon": -0.1278,
        "specialisms": ["All wildlife", "Emergency advice"]
    },
    {
        "name":       "Chilterns Wildlife Hospital",
        "phone":      "01494 865 823",
        "address":    "Great Missenden, Buckinghamshire",
        "lat":        51.7035, "lon": -0.7072,
        "specialisms": ["Hedgehogs", "Birds", "Small mammals"]
    },
    {
        "name":       "Vale Wildlife Hospital",
        "phone":      "01386 882 288",
        "address":    "Tewkesbury, Gloucestershire",
        "lat":        52.0039, "lon": -2.0655,
        "specialisms": ["All wildlife", "Deer", "Foxes"]
    },
    {
        "name":       "Swan Support",
        "phone":      "07968 629 27",
        "address":    "Datchet, Berkshire",
        "lat":        51.4818, "lon": -0.5701,
        "specialisms": ["Swans", "Waterfowl"]
    },
    {
        "name":       "South Essex Wildlife Hospital",
        "phone":      "01375 893 893",
        "address":    "Orsett, Essex",
        "lat":        51.5244, "lon":  0.3769,
        "specialisms": ["All wildlife"]
    },
]

# ── First aid advice per species ──────────────────────────────────────────────
FIRST_AID = {
    "Pigeon/Dove": [
        "Place in a ventilated cardboard box lined with a towel",
        "Keep in a warm, dark, quiet place — darkness reduces stress",
        "Do NOT give food or water (risk of aspiration)",
        "Do NOT handle more than necessary",
    ],
    "Raptor": [
        "Wear thick gloves — talons cause serious injury",
        "Cover with a towel to calm, then place in a box",
        "Do NOT attempt to straighten wings yourself",
        "Raptors need specialist care — contact a wildlife centre immediately",
    ],
    "Waterfowl": [
        "Wrap in a towel to prevent wing flapping",
        "Keep away from water until assessed by a professional",
        "Do not feed bread",
        "If oiled, keep warm — do NOT attempt to clean yourself",
    ],
    "Other Bird": [
        "Place in a small ventilated box",
        "Keep warm and dark — minimise handling",
        "Never attempt to force feed",
        "Transport to a rescue centre as soon as possible",
    ],
    "Other Wildlife": [
        "Wear gloves — even small animals bite when frightened",
        "Place a box over the animal and slide cardboard underneath",
        "Keep in a warm, quiet place away from pets and children",
        "Contact your nearest wildlife rescue centre",
    ],
}

DEFAULT_FIRST_AID = [
    "Keep the animal in a warm, dark, ventilated box",
    "Do not give food or water",
    "Minimise handling — wild animals are stressed by human contact",
    "Contact your nearest wildlife rescue centre immediately",
]

# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """
    Accesses main HTML page.

    Flask's render_template() looks in the templates/ folder for
    index.html and returns it to the browser.
    """
    return render_template("index.html")

# This route only accepts data being "posted" to it (not just viewed).
@app.route("/predict", methods=["POST"])
def predict():
    """
    Accept animal details as JSON, return survival prediction.

    This is the core endpoint — the bridge between the user's input
    and the trained ML model.

    Expected JSON body:
    {
        "species_group": "Pigeon/Dove",
        "age_days": 45,
        "month": 6,
        "sex": "Unknown"
    }

    Returns JSON:
    {
        "survival_probability": 0.67,
        "prediction": "Likely to survive",
        "confidence": "Moderate",
        "first_aid": [...],
        "species_group": "Pigeon/Dove"
    }
    """
    # Check model is loaded
    if MODEL is None:
        return jsonify({
            "error": "Model not loaded. Please run 'python main.py' first."
        }), 503   # 503 = Service Unavailable

    # Parse incoming JSON
    # Gets the animal data sent by the user's browser.
    data = request.get_json()
    if not data:
        return jsonify({"error": "No JSON data received"}), 400

    try:
        species_group = data.get("species_group", "Other Wildlife")
        age_days      = float(data.get("age_days", 90))
        month         = int(data.get("month", datetime.now().month))
        sex           = data.get("sex", "Unknown")

        # ── Build feature row ──────────────────────────────────────────────
        # We must encode input exactly as training data was encoded.
        # The same feature columns, same encoding, same order.

        # Binary sex flags
        is_male   = int(sex == "Male")
        is_female = int(sex == "Female")

        # Derived features
        is_juvenile = int(age_days < 90)
        is_summer   = int(month in [6, 7, 8])

        # Species one-hot flags
        is_pigeon_dove = int(species_group == "Pigeon/Dove")
        is_raptor      = int(species_group == "Raptor")
        is_waterfowl   = int(species_group == "Waterfowl")
        is_other_bird  = int(species_group == "Other Bird")

        # Cyclical month encoding
        angle     = 2 * np.pi * month / 12
        month_sin = float(np.sin(angle))
        month_cos = float(np.cos(angle))

        # Assemble into a single-row DataFrame
        # Column order MUST match FEATURE_COLUMNS from features.py
        input_row = {
            "age_days":          age_days,
            "intake_month_sin":  month_sin,
            "intake_month_cos":  month_cos,
            "is_male":           is_male,
            "is_female":         is_female,
            "is_juvenile":       is_juvenile,
            "is_summer":         is_summer,
            "is_pigeon_dove":    is_pigeon_dove,
            "is_raptor":         is_raptor,
            "is_waterfowl":      is_waterfowl,
            "is_other_bird":     is_other_bird,
        }
        input_df = pd.DataFrame([input_row])

        # Align columns to saved feature order
        # fill_value=0 handles any column that might be missing
        input_aligned = input_df.reindex(
            columns=SAVED_FEATURES, fill_value=0
        )

        # Scale using the fitted scaler from training
        input_scaled = SCALER.transform(input_aligned)

        # ── Get prediction ─────────────────────────────────────────────────
        # predict_proba returns probability for each class [died, survived]
        # We want index [1] — the probability of survival
        survival_prob = float(MODEL.predict_proba(input_scaled)[0][1])
        prediction    = "Likely to survive" if survival_prob >= 0.5 else "At risk"

        # Confidence label based on how certain the model is
        if survival_prob >= 0.75 or survival_prob <= 0.25:
            confidence = "High"
        elif survival_prob >= 0.60 or survival_prob <= 0.40:
            confidence = "Moderate"
        else:
            confidence = "Uncertain"

        # ── Build response ─────────────────────────────────────────────────
        # Map species_group to first aid key
        if species_group in FIRST_AID:
            aid_key = species_group
        else:
            aid_key = "Other Wildlife"
        
        first_aid = FIRST_AID[aid_key]

        return jsonify({
            "survival_probability": round(survival_prob, 3),
            "survival_percent":     round(survival_prob * 100, 1),
            "prediction":           prediction,
            "confidence":           confidence,
            "first_aid":            first_aid,
            "species_group":        species_group,
        })

    except Exception as e:
        # Return a clear error rather than a 500 crash
        return jsonify({"error": str(e)}), 500


@app.route("/centres")
def centres():
    """
    Return list of wildlife rescue centres as JSON.
    Called by the map on the frontend when the page loads.
    """
    return jsonify(RESCUE_CENTRES)


@app.route("/health")
def health():
    """
    Simple health check endpoint.
    Returns whether the model is loaded and ready.
    Useful for checking the server is running correctly.
    """
    return jsonify({
        "status":       "ok",
        "model_loaded": MODEL is not None,
        "timestamp":    datetime.now().isoformat(),
    })


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    load_model_from_disk()
    print("\n  Wildlife Survival Predictor")
    print("  Open http://localhost:5000 in your browser\n")
    app.run(debug=True, port=8000)
