from sklearn.linear_model import SGDRegressor
import pandas as pd
import yaml

def SGD_model():
    with open("config/config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    df = pd.read_csv(config["paths"]["cleaned_data"])

    X_train = df.drop(columns=[config["target_col"]])
    y_train = df[config["target_col"]]

    sgd_params = config["SGDModel"]["parameters"]

    model = SGDRegressor(**sgd_params)

    model.fit(X_train, y_train)
    print("SGD model trained successfully with the following parameters:")
    for param, value in sgd_params.items():
        print(f"  {param}: {value}")
    return model