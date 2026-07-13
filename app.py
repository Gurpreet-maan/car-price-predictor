import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json

st.set_page_config(page_title="Car Price Predictor", page_icon="🚗", layout="centered")

@st.cache_resource
def load_model():
    model = joblib.load("model.joblib")
    with open("meta.json") as f:
        meta = json.load(f)
    return model, meta

model, meta = load_model()

st.title("🚗 Used Car Price Predictor")
st.caption("Trained on 4,300+ real CarDekho listings with a tuned XGBoost model (84.7% R² on held-out test data)")

with st.sidebar:
    st.header("About this model")
    st.write("Algorithm: **XGBoost Regressor**, hyperparameter-tuned with RandomizedSearchCV (5-fold CV)")
    st.write("Target: log-transformed selling price (handles the right-skew in car prices)")
    st.metric("Test R²", f"{meta['results']['XGBoost (tuned)']['r2']*100:.1f}%")
    st.metric("Mean Absolute Error", f"₹{meta['results']['XGBoost (tuned)']['mae']:,.0f}")
    st.divider()
    st.subheader("Model comparison")
    comp_df = pd.DataFrame(meta["results"]).T
    comp_df["r2"] = (comp_df["r2"] * 100).round(1).astype(str) + "%"
    comp_df["mae"] = comp_df["mae"].round(0).map(lambda x: f"₹{x:,.0f}")
    comp_df["rmse"] = comp_df["rmse"].round(0).map(lambda x: f"₹{x:,.0f}")
    st.dataframe(comp_df, use_container_width=True)

st.subheader("Enter car details")

col1, col2 = st.columns(2)
with col1:
    brand = st.selectbox("Brand", meta["brands"])
    year = st.slider("Manufacturing year", meta["min_year"], meta["max_year"], 2018)
    km_driven = st.number_input("Kilometers driven", min_value=0, max_value=800000, value=40000, step=1000)
    fuel = st.selectbox("Fuel type", meta["fuels"])

with col2:
    transmission = st.selectbox("Transmission", meta["transmissions"])
    seller_type = st.selectbox("Seller type", meta["seller_types"])
    owner = st.selectbox("Ownership", meta["owners"])

car_age = meta["current_year"] - year
km_per_year = km_driven / max(car_age, 1)

st.divider()

if st.button("Predict price", type="primary", use_container_width=True):
    input_df = pd.DataFrame([{
        "brand": brand,
        "car_age": car_age,
        "km_driven": km_driven,
        "km_per_year": km_per_year,
        "fuel": fuel,
        "seller_type": seller_type,
        "transmission": transmission,
        "owner": owner,
    }])

    log_pred = model.predict(input_df)[0]
    pred_price = np.expm1(log_pred)

    resid_std = meta["resid_std"]
    low = max(pred_price - resid_std, 0)
    high = pred_price + resid_std

    st.success(f"### Estimated price: ₹{pred_price:,.0f}")
    st.write(f"Likely range: **₹{low:,.0f} – ₹{high:,.0f}** (based on model's typical prediction error)")

    with st.expander("What influenced this estimate?"):
        st.write(f"- Car age: **{car_age} years** — older cars lose significant value")
        st.write(f"- Usage intensity: **{km_per_year:,.0f} km/year** — high usage lowers resale value")
        st.write(f"- Brand: **{brand}**, Fuel: **{fuel}**, Transmission: **{transmission}**")
        st.write(f"- Ownership: **{owner}** — first-owner cars typically command a premium")

st.divider()
st.caption("Built with XGBoost + scikit-learn + Streamlit · Dataset: CarDekho used car listings (India)")
