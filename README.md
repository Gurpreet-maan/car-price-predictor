# Used Car Price Predictor

A used-car resale price predictor trained on 4,300+ real listings, built with a proper
ML workflow: feature engineering, model comparison, and hyperparameter tuning — not just
a single `.fit()` call.

## What makes this different from a typical beginner project

| | Typical version | This version |
|---|---|---|
| Dataset | Small (300 rows) or unclear source | 4,340 real CarDekho listings |
| Features | Raw year, raw km | Car age, km/year (usage intensity), grouped brand |
| Target | Raw price | Log-transformed price (handles right-skew properly) |
| Model | Single XGBoost with default params | 3 models compared + RandomizedSearchCV tuning (5-fold CV) |
| Evaluation | R² only | R², MAE, RMSE, model comparison table |
| Output | Point prediction | Prediction + confidence range + explanation of key drivers |
| Metric honesty | 94%+ R² (usually inflated / overfit) | 84.7% R² — realistic and defensible |

## Why 84.7% R² is *better* than a suspicious 94.98%

A used car's price depends on things this dataset doesn't even capture — condition, exact
model/variant, accident history, local demand, negotiation. Given only brand, age, km driven,
fuel, transmission, seller type, and ownership, ~85% R² is a strong, honest result. A claimed
94–96% R² on a similarly small feature set is a red flag for data leakage or an
unrealistically easy dataset — and any interviewer with ML experience will ask about it.
Being able to explain *why* your score is what it is (and defend it) is worth more than a
bigger number you can't justify.

## How it works

1. **`train.py`** — loads the dataset, engineers features (car age, km/year, grouped rare
   brands), log-transforms the target, compares Linear Regression / Random Forest / XGBoost,
   then tunes XGBoost with `RandomizedSearchCV` over 40 parameter combinations with 5-fold CV.
   Saves `model.joblib` and `meta.json`.
2. **`app.py`** — Streamlit app that loads the saved model, takes car details as input, and
   returns a predicted price with a confidence range (based on the model's residual spread)
   and a plain-English explanation of what drove the estimate.

## Run it locally

```bash
pip install -r requirements.txt
python train.py        # retrains the model, writes model.joblib + meta.json
streamlit run app.py
```

## Deploy it for free (so you have a live link for your resume)

1. Push this folder to a public GitHub repo.
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub.
3. Click "New app", pick the repo, set the main file to `app.py`, deploy.
4. You'll get a live `.streamlit.app` URL — put that link on your resume, not just a GitHub link.
   A working demo beats a repo link every time in a screening round.

## Suggested resume bullets

- Built a used-car price prediction system on 4,300+ real listings, engineering features
  (vehicle age, usage intensity, brand grouping) and comparing Linear Regression, Random
  Forest, and XGBoost models
- Tuned XGBoost via RandomizedSearchCV with 5-fold cross-validation, achieving 84.7% R²
  (110K MAE) on held-out data, and deployed an interactive Streamlit app with prediction
  confidence ranges

## Files

- `data/cardekho.csv` — training data
- `train.py` — full training pipeline
- `app.py` — Streamlit app
- `model.joblib` — trained model (regenerate by running `train.py`)
- `meta.json` — model metadata used by the app
- `requirements.txt` — dependencies
