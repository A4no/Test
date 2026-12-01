import app.app as flask_application
from app.app import DEFAULTS, FEATURES


class FixedPredictor:
    def __init__(self, value):
        self.value = value

    def predict(self, data):
        assert list(data.columns) == list(FEATURES)
        assert len(data) == 1
        return [self.value]


def test_form_prefills_example_and_shows_all_model_predictions(monkeypatch):
    monkeypatch.setattr(
        flask_application,
        "PREDICTORS",
        {
            "XGBoost": FixedPredictor(123456.78),
            "Decision Tree": FixedPredictor(234567.89),
            "SGD": FixedPredictor(345678.90),
        },
    )
    client = flask_application.app.test_client()

    response = client.get("/")
    assert response.status_code == 200
    assert b'value="-114.310000"' in response.data

    response = client.post("/", data=DEFAULTS)
    assert response.status_code == 200
    assert b"XGBoost:" in response.data
    assert b"$123,456.78" in response.data
    assert b"Decision Tree:" in response.data
    assert b"SGD:" in response.data


def test_form_rejects_non_numeric_and_non_finite_values(monkeypatch):
    monkeypatch.setattr(
        flask_application, "PREDICTORS", {"XGBoost": FixedPredictor(1)}
    )
    client = flask_application.app.test_client()

    for invalid_value in ("not-a-number", "nan"):
        form_data = DEFAULTS.copy()
        form_data["median_income"] = invalid_value
        response = client.post("/", data=form_data)
        assert response.status_code == 200
        assert b"Enter a valid finite number" in response.data
        assert b"Predictions" not in response.data
