# House Price Prediction

This project provides a production-oriented machine learning pipeline for predicting California house prices.

## Project Structure

- `app/` - application code
- `config/` - model and data configuration
- `data/` - raw and preprocessed datasets
- `model_pipline/` - data ingestion and model pipeline components
- `models/` - trained model artifacts
- `reports/` - generated reports and visualizations
- `tests/` - automated tests
- `dvc.yaml` - DVC pipeline stages
- `pyproject.toml` - Python project and test configuration

## Models

The project configuration includes XGBoost, SGD Regressor, and Decision Tree Regressor models. These models are designed for median house value prediction.

## Setup

Create and activate a virtual environment, then install the project dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Install the project in editable mode if needed:

```bash
pip install -e .
```

## Run the Pipeline

Run the DVC pipeline from the project directory:

```bash
dvc repro
```

## Run Tests

```bash
pytest
```

## Configuration

Update [config/config.yaml](config/config.yaml) to change data paths, the target column, model types, model paths, or model parameters.
