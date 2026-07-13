"""
Car Price Prediction — Training Pipeline
Dataset: CarDekho used car listings (4340 rows)
"""
import pandas as pd
import numpy as np
import joblib
import json
from sklearn.model_selection import train_test_split, RandomizedSearchCV, KFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

RANDOM_STATE = 42
CURRENT_YEAR = 2026

# ---------- 1. Load ----------
df = pd.read_csv("data/cardekho.csv")
print(f"Raw shape: {df.shape}")

# ---------- 2. Feature engineering ----------
# Brand = first word of the car name (Maruti, Hyundai, etc.)
df["brand"] = df["name"].str.split().str[0].str.title()

# Group rare brands into "Other" (reduces overfitting on one-hot dims)
brand_counts = df["brand"].value_counts()
rare_brands = brand_counts[brand_counts < 20].index
df["brand"] = df["brand"].apply(lambda b: "Other" if b in rare_brands else b)

# Car age instead of raw year — more meaningful to a regressor
df["car_age"] = CURRENT_YEAR - df["year"]

# km driven per year of life — captures usage intensity, not just total km
df["km_per_year"] = df["km_driven"] / df["car_age"].replace(0, 1)

# Drop rows with obviously broken data
df = df[(df["selling_price"] > 10000) & (df["selling_price"] < 1e7)]
df = df[df["km_driven"] < 800000]
df = df[df["car_age"] >= 0]

# Log-transform the target — selling price is heavily right-skewed,
# log target lets the model treat a 10% error the same at low and high prices
df["log_price"] = np.log1p(df["selling_price"])

print(f"After cleaning: {df.shape}")

FEATURES = ["brand", "car_age", "km_driven", "km_per_year",
            "fuel", "seller_type", "transmission", "owner"]
CATEGORICAL = ["brand", "fuel", "seller_type", "transmission", "owner"]
NUMERIC = ["car_age", "km_driven", "km_per_year"]

X = df[FEATURES]
y = df["log_price"]
y_actual = df["selling_price"]

X_train, X_test, y_train, y_test, y_train_actual, y_test_actual = train_test_split(
    X, y, y_actual, test_size=0.2, random_state=RANDOM_STATE
)

preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
], remainder="passthrough")

# ---------- 3. Baseline model comparison ----------
results = {}

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
    "XGBoost (default)": XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1),
}

for name, model in models.items():
    pipe = Pipeline([("prep", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)
    pred_log = pipe.predict(X_test)
    pred = np.expm1(pred_log)
    r2 = r2_score(y_test_actual, pred)
    mae = mean_absolute_error(y_test_actual, pred)
    rmse = np.sqrt(mean_squared_error(y_test_actual, pred))
    results[name] = {"r2": r2, "mae": mae, "rmse": rmse}
    print(f"{name:20s}  R2={r2:.4f}  MAE={mae:,.0f}  RMSE={rmse:,.0f}")

# ---------- 4. Hyperparameter tuning on XGBoost ----------
param_dist = {
    "model__n_estimators": [200, 300, 400, 600],
    "model__max_depth": [3, 4, 5, 6, 8],
    "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
    "model__subsample": [0.6, 0.8, 1.0],
    "model__colsample_bytree": [0.6, 0.8, 1.0],
    "model__min_child_weight": [1, 3, 5],
}

xgb_pipe = Pipeline([("prep", preprocessor), ("model", XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1))])

search = RandomizedSearchCV(
    xgb_pipe, param_dist, n_iter=40, cv=KFold(5, shuffle=True, random_state=RANDOM_STATE),
    scoring="r2", random_state=RANDOM_STATE, n_jobs=-1, verbose=0
)
search.fit(X_train, y_train)

best_pipe = search.best_estimator_
pred_log = best_pipe.predict(X_test)
pred = np.expm1(pred_log)
r2 = r2_score(y_test_actual, pred)
mae = mean_absolute_error(y_test_actual, pred)
rmse = np.sqrt(mean_squared_error(y_test_actual, pred))
results["XGBoost (tuned)"] = {"r2": r2, "mae": mae, "rmse": rmse}

print("\nBest params:", search.best_params_)
print(f"{'XGBoost (tuned)':20s}  R2={r2:.4f}  MAE={mae:,.0f}  RMSE={rmse:,.0f}")

# residual std (in actual rupee terms) — used later for a confidence range in the app
residuals = y_test_actual.values - pred
resid_std = float(np.std(residuals))

# ---------- 5. Save everything the app needs ----------
joblib.dump(best_pipe, "model.joblib")

meta = {
    "results": results,
    "best_params": search.best_params_,
    "resid_std": resid_std,
    "brands": sorted(df["brand"].unique().tolist()),
    "fuels": sorted(df["fuel"].unique().tolist()),
    "seller_types": sorted(df["seller_type"].unique().tolist()),
    "transmissions": sorted(df["transmission"].unique().tolist()),
    "owners": sorted(df["owner"].unique().tolist()),
    "current_year": CURRENT_YEAR,
    "min_year": int(df["year"].min()),
    "max_year": int(df["year"].max()),
}
with open("meta.json", "w") as f:
    json.dump(meta, f, indent=2)

print("\nSaved model.joblib and meta.json")
print(f"\nFinal model R2 on held-out test set: {r2:.4f} ({r2*100:.2f}%)")
