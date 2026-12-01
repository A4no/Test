import math
import os
from pathlib import Path

import joblib
import pandas as pd
import yaml
from flask import Flask, render_template, request


ROOT = Path(__file__).resolve().parents[1]
FEATURES = (
    "longitude",
    "latitude",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
)
DEFAULTS = {
    "longitude": "-114.310000",
    "latitude": "34.190000",
    "housing_median_age": "15.000000",
    "total_rooms": "5612.000000",
    "total_bedrooms": "1283.0",
    "population": "1015.0",
    "households": "472.0",
    "median_income": "1.4936",
}


def load_predictors():
    with (ROOT / "config" / "config.yaml").open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    model_paths = {
        "XGBoost": config["XGBModel"]["xgb_model_path"],
        "Decision Tree": config["DecisionTreeModel"]["dt_model_path"],
        "SGD": config["SGDModel"]["sgd_model_path"],
    }
    return {
        name: joblib.load(ROOT / model_path)
        for name, model_path in model_paths.items()
    }


app = Flask(__name__, template_folder="templates")
PREDICTORS = load_predictors()


@app.route("/", methods=["GET", "POST"])
def index():
    values = DEFAULTS.copy()
    predictions = None
    error = None

    if request.method == "POST":
        values = {feature: request.form.get(feature, "").strip() for feature in FEATURES}
        try:
            row = {feature: float(values[feature]) for feature in FEATURES}
        except ValueError:
            error = "Enter a valid finite number for every field."
        else:
            if not all(math.isfinite(value) for value in row.values()):
                error = "Enter a valid finite number for every field."
            else:
                custom_data = pd.DataFrame([row], columns=FEATURES)
                predictions = {
                    name: float(model.predict(custom_data)[0])
                    for name, model in PREDICTORS.items()
                }

    return render_template(
        "index.html",
        features=FEATURES,
        values=values,
        predictions=predictions,
        error=error,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))