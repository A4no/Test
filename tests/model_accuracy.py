from sklearn.metrics import mean_squared_error, r2_score
import pandas as pd
import yaml
import joblib

def models_accuracy(model, X_test, y_test):
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    return {"MSE": mse, "R2": r2}

with open("config/config.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)
    
df = pd.read_csv(config["paths"]["cleaned_data"])

xbg_model = joblib.load(config["XGBModel"]["xgb_model_path"])
sgd_model = joblib.load(config["SGDModel"]["sgd_model_path"])
dt_model = joblib.load(config["DecisionTreeModel"]["dt_model_path"])

print('XGBoost: ', models_accuracy(xbg_model, df.drop(columns=[config["target_col"]]), df[config["target_col"]]))
print('SGD: ', models_accuracy(sgd_model, df.drop(columns=[config["target_col"]]), df[config["target_col"]]))
print('Decision Tree: ', models_accuracy(dt_model, df.drop(columns=[config["target_col"]]), df[config["target_col"]]))