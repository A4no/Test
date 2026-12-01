from sklearn.model_selection import RandomizedSearchCV
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import SGDRegressor
from xgboost import XGBRegressor
from scipy.stats import randint, uniform
import pandas as pd
import yaml

with open("config/config.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

df = pd.read_csv(config["paths"]["cleaned_data"])

X_train = df.drop(columns=[config["target_col"]])
y_train = df[config["target_col"]]

class FastBestParams:
    def __init__(self, model, param_distributions, X_train, y_train, n_iter=20, cv=3):
        self.model = model
        self.param_distributions = param_distributions
        self.X_train = X_train
        self.y_train = y_train
        self.n_iter = n_iter
        self.cv = cv

    def get_best_params(self):
        search = RandomizedSearchCV(
            estimator=self.model,
            param_distributions=self.param_distributions,
            n_iter=self.n_iter,
            cv=self.cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
            random_state=42,
        )
        search.fit(self.X_train, self.y_train)
        return search.best_params_


xgb = XGBRegressor(tree_method="hist", device="cuda")  
xgb_params = {
    "n_estimators": [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000],
    "learning_rate": [0.01, 0.05, 0.1],
    "max_depth": [3, 4, 5, 6],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
}
print("XGBoost:", FastBestParams(xgb, xgb_params, X_train, y_train, n_iter=20).get_best_params())

dt = DecisionTreeRegressor(random_state=42)
dt_params = {
    "max_depth": [None, 5, 10, 15, 20], 
    "min_samples_split": [2, 5, 10, 20],
    "min_samples_leaf": [1, 2, 4, 8],
    "max_features": [None, "sqrt", "log2"],
}
print("Decision Tree:", FastBestParams(dt, dt_params, X_train, y_train, n_iter=20).get_best_params())

sgd = SGDRegressor(random_state=42, max_iter=1000, tol=1e-3)
sgd_params = {
    "loss": ["squared_error", "huber", "epsilon_insensitive"],
    "penalty": ["l2", "l1", "elasticnet"],
    "alpha": [1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0],
}
print("SGD:", FastBestParams(sgd, sgd_params, X_train, y_train, n_iter=15).get_best_params())