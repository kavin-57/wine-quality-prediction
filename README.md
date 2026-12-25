# Wine Quality Prediction

Predicts whether a wine is **good** (quality 7 or higher) from 11 laboratory measurements, and serves the model through a FastAPI REST API. Data: [UCI Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality), red and white combined.

## Results

Random Forest, measured on a 20% test set that was not used to train or choose the model:

| Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|
| 0.83 | 0.53 | 0.64 | 0.58 | 0.87 |

About 81% of wines are "not good", so accuracy alone says little: always answering "not good" would score about as high. F1 and ROC AUC are the better guides.

## Run the API

A trained model is included. Needs Python 3.10 to 3.13.

```powershell
cd task1-wine-api
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app
```

Try it at http://127.0.0.1:8000/docs.

With Docker:

```powershell
cd task1-wine-api
docker build -t wine-quality-api .
docker run --rm -p 127.0.0.1:8000:8000 wine-quality-api
```

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Whether the model is loaded |
| GET | `/model-info` | Model type, features and test scores |
| POST | `/predict` | One wine |
| POST | `/predict-batch` | Up to 1000 wines: `{"records": [...]}` |

```powershell
$wine = '{"fixed_acidity":7.4,"volatile_acidity":0.7,"citric_acid":0,"residual_sugar":1.9,"chlorides":0.076,"free_sulfur_dioxide":11,"total_sulfur_dioxide":34,"density":0.9978,"pH":3.51,"sulphates":0.56,"alcohol":9.4}'
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType application/json -Body $wine
```

## Retrain

```powershell
python train.py
```

This removes duplicate rows, compares Logistic Regression and Random Forest by 5-fold cross-validated F1, tests the winner once, and writes the model, metrics and plots to `artifacts/`.

## Notes

- Wine colour is not used as a feature.
- The API has no sign-in. Run it on a trusted network.
