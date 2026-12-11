"""AI305 Task 4 - Flask API serving the best regression and classification models."""
import logging
import sys

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

logging.basicConfig(stream=sys.stdout, level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("ai305-api")

app = Flask(__name__)

# ---- Load models once at startup -------------------------------------------
REG_MODEL = joblib.load("models/best_regression_model.joblib")      # SVR, predicts log1p(Price)
CLF_MODEL = joblib.load("models/best_options_classifier.joblib")    # Random Forest, predicts Options
log.info("Models loaded successfully")

# ---- Feature definitions (must match the training notebooks) ---------------
REG_FEATURES = ["Make", "Type", "Year", "Origin", "Color", "Options",
                "Engine_Size", "Fuel_Type", "Gear_Type", "Mileage", "Region"]
CLF_FEATURES = ["Make", "Type", "Year", "Origin", "Color", "Engine_Size",
                "Fuel_Type", "Gear_Type", "Mileage", "Region", "Price"]
NUMERIC = {"Year", "Engine_Size", "Mileage", "Price"}
# Fields the user must send; the others may be missing (the pipeline imputes them).
REQUIRED = {"Make", "Type", "Year", "Mileage", "Region"}


def build_frame(data, features, required):
    """Validate the JSON body and return a one-row DataFrame in the right column order."""
    if not isinstance(data, dict):
        raise ValueError("Request body must be a JSON object.")
    missing = [f for f in required if data.get(f) in (None, "")]
    if missing:
        raise ValueError(f"Missing required field(s): {missing}")
    row = {}
    for f in features:
        v = data.get(f)
        if v in (None, ""):
            row[f] = np.nan
        elif f in NUMERIC:
            try:
                row[f] = float(v)
            except (TypeError, ValueError):
                raise ValueError(f"Field '{f}' must be a number, got {v!r}")
        else:
            row[f] = str(v)
    return pd.DataFrame([row], columns=features)


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "service": "AI305 Saudi Used Cars API",
        "endpoints": {
            "POST /predict/price": {"required": sorted(REQUIRED),
                                    "all_fields": REG_FEATURES},
            "POST /predict/options": {"required": sorted(REQUIRED | {"Price"}),
                                      "all_fields": CLF_FEATURES},
            "GET /health": "health check",
        },
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/predict/price", methods=["POST"])
def predict_price():
    data = request.get_json(silent=True)
    log.info("POST /predict/price  body=%s", data)
    try:
        X = build_frame(data, REG_FEATURES, REQUIRED)
        pred_log = float(REG_MODEL.predict(X)[0])
        price = float(np.expm1(pred_log))          # model predicts log1p(Price)
    except ValueError as e:
        log.warning("Bad request: %s", e)
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        log.exception("Prediction failed")
        return jsonify({"error": f"Prediction failed: {e}"}), 500
    log.info("Predicted price = %.0f SAR", price)
    return jsonify({"model": "SVR", "predicted_price_sar": round(price, 2)})


@app.route("/predict/options", methods=["POST"])
def predict_options():
    data = request.get_json(silent=True)
    log.info("POST /predict/options  body=%s", data)
    try:
        X = build_frame(data, CLF_FEATURES, REQUIRED | {"Price"})
        label = str(CLF_MODEL.predict(X)[0])
        probs = CLF_MODEL.predict_proba(X)[0]
        classes = [str(c) for c in CLF_MODEL.classes_]
    except ValueError as e:
        log.warning("Bad request: %s", e)
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        log.exception("Prediction failed")
        return jsonify({"error": f"Prediction failed: {e}"}), 500
    log.info("Predicted Options = %s", label)
    return jsonify({
        "model": "Random Forest",
        "predicted_options": label,
        "probabilities": {c: round(float(p), 4) for c, p in zip(classes, probs)},
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
