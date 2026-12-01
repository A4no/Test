from pathlib import Path
import joblib

from main_models.desicion_tree import train_decision_tree_model
from main_models.sgd_model import SGD_model
from main_models.xgb_model import train_xgb_model

def save_model(model, file_path: str):
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    print(f"Saved model to: {path}")


if __name__ == "__main__":

    dt_model = train_decision_tree_model()
    sgd_model = SGD_model()
    xgb_model = train_xgb_model()

    save_model(dt_model, "models/test_models/dt.pkl")
    save_model(sgd_model, "models/test_models/sgd.pkl")
    save_model(xgb_model, "models/test_models/xgb.pkl")