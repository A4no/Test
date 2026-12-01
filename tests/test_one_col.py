import joblib
import pandas as pd
import yaml

with open("config/config.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

xgb_model = joblib.load(config["XGBModel"]["xgb_model_path"])
sgd_model = joblib.load(config["SGDModel"]["sgd_model_path"])
dt_model = joblib.load(config["DecisionTreeModel"]["dt_model_path"])

custom_data = pd.DataFrame([
    {
        "longitude": -114.310000,
        "latitude": 34.190000,
        "housing_median_age": 15.000000,
        "total_rooms": 5612.000000,
        "total_bedrooms": 1283.0,
        "population": 1015.0,
        "households": 472.0,
        "median_income": 1.4936,
    }
])

print("XGBoost prediction:", xgb_model.predict(custom_data)[0])
print("Decision Tree prediction:", dt_model.predict(custom_data)[0])
print("SGD prediction:", sgd_model.predict(custom_data)[0])