from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.ensemble import VotingRegressor
from sklearn.linear_model import SGDRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor


ROOT = Path(__file__).resolve().parents[2]


def final_model():
    config_path = ROOT / "config" / "config.yaml"
    with config_path.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    data_path = ROOT / config["paths"]["cleaned_data"]
    df = pd.read_csv(data_path)
    target_col = config["target_col"]
    X = df.drop(columns=[target_col])
    y = df[target_col]

    estimators = [
        ("xgb", XGBRegressor(**config["XGBModel"]["parameters"])),
        ("sgd", SGDRegressor(**config["SGDModel"]["parameters"])),
        ("dt", DecisionTreeRegressor(**config["DecisionTreeModel"]["parameters"])),
    ]

    model = VotingRegressor(estimators=estimators)
    model.fit(X, y)

    model_path = ROOT / config["VotingRegressorModel"]["voting_model_path"]
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    print(f"Voting Regressor trained and saved to: {model_path}")
    return model


if __name__ == "__main__":
    final_model()
