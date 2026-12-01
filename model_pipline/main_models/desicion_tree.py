from sklearn.tree import DecisionTreeRegressor
import pandas as pd
import yaml

def train_decision_tree_model():
    with open("config/config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    df = pd.read_csv(config["paths"]["cleaned_data"])

    X_train = df.drop(columns=[config["target_col"]])
    y_train = df[config["target_col"]]

    dt_params = config["DecisionTreeModel"]["parameters"]

    model = DecisionTreeRegressor(**dt_params)

    model.fit(X_train, y_train)
    print("Decision Tree model trained successfully with the following parameters:")
    for param, value in dt_params.items():
        print(f"  {param}: {value}")
    return model