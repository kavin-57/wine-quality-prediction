# Task 1 — Wine Quality Prediction (Training + FastAPI Serving)

This project builds an end-to-end machine learning pipeline for predicting wine quality using physicochemical features from the UCI Wine Quality dataset, and serves predictions through a FastAPI REST API.

## 1) Approach Choice (Classification vs Regression)

I chose **binary classification**:
- **good** wine if `quality >= 7`
- **not_good** wine if `quality < 7`

### Why this choice?
1. It aligns with a practical business decision boundary (good vs not good).
2. It enables confidence/probability output naturally via `predict_proba`.
3. It supports clear precision/recall/F1 monitoring in production.

---

## 2) Project Structure

```text
task1-wine-api/
├── data/                 # downloaded raw CSV files
├── artifacts/            # model, scaler, metrics and EDA plots
├── app/
│   ├── __init__.py
│   ├── main.py           # FastAPI app + routes
│   ├── schemas.py        # Pydantic request/response models
│   └── predictor.py      # model loading + inference logic
├── train.py              # training pipeline
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## 3) Setup

```bash
cd task1-wine-api
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## 4) Train the Model

Run training end-to-end:

```bash
python train.py
```

What `train.py` does:
1. Downloads red and white wine CSV files (if missing) into `data/`.
2. Performs EDA:
   - prints shape and missing values
   - prints target distribution
   - saves plots to `artifacts/`
3. Preprocesses data:
   - median imputation for missing values
   - IQR-based outlier clipping
   - standard scaling via `StandardScaler`
4. Splits data into train/test with fixed `random_state=42` and stratification.
5. Trains 2 baseline models with cross-validation:
   - Logistic Regression
   - Random Forest Classifier
6. Compares models using classification metrics.
7. Tunes best baseline model via `GridSearchCV`.
8. Saves outputs:
   - `artifacts/model.joblib`
   - `artifacts/scaler.joblib`
   - `artifacts/metrics.json`
   - `artifacts/model_info.json`
   - EDA and confusion matrix plots

---

## 5) Run the API

```bash
uvicorn app.main:app --reload
```

API docs:
- Swagger UI: `http://127.0.0.1:8000/docs`

---

## 6) Endpoints

### GET `/` or `/health`
Health check and model status.

### GET `/model-info`
Returns model type, expected features, target definition, and final test metrics.

### POST `/predict`
Predict one record.

Example:
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
        "fixed_acidity": 7.4,
        "volatile_acidity": 0.70,
        "citric_acid": 0.0,
        "residual_sugar": 1.9,
        "chlorides": 0.076,
        "free_sulfur_dioxide": 11,
        "total_sulfur_dioxide": 34,
        "density": 0.9978,
        "pH": 3.51,
        "sulphates": 0.56,
        "alcohol": 9.4
      }'
```

### POST `/predict-batch`
Predict multiple records in one request.

Body format:
```json
{
  "records": [
    {
      "fixed_acidity": 7.4,
      "volatile_acidity": 0.70,
      "citric_acid": 0.0,
      "residual_sugar": 1.9,
      "chlorides": 0.076,
      "free_sulfur_dioxide": 11,
      "total_sulfur_dioxide": 34,
      "density": 0.9978,
      "pH": 3.51,
      "sulphates": 0.56,
      "alcohol": 9.4
    }
  ]
}
```

---

## 7) Validation and Error Handling

- All 11 input features are validated with Pydantic type and range constraints.
- Invalid input automatically returns clear 422 validation errors.
- If model artifacts are missing, API returns 503/500 with clear message.
- Model is loaded once at startup via FastAPI lifespan.

---

## 8) Docker (Bonus)

Build image:
```bash
docker build -t wine-quality-api .
```

Run container:
```bash
docker run --rm -p 8000:8000 wine-quality-api
```

---

## 9) Reproducibility Notes

- Fixed random seed (`random_state=42`) is used for data split, CV, and model training.
- Evaluation metrics and selected hyperparameters are stored in `artifacts/metrics.json`.
- `train.py` is a single-command reproducible pipeline.
