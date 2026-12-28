import joblib
import numpy as np
import streamlit as st
import tensorflow as tf

SITE_ADI = "Bank Customer Churn Predictor"

st.set_page_config(page_title=SITE_ADI, layout="centered")


@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model("churn_prediction_model.keras")
    ct = joblib.load("geography_encoder.pkl")
    le = joblib.load("gender_encoder.pkl")
    sc = joblib.load("standard_scaler.pkl")
    return model, ct, le, sc


model, ct, le, sc = load_artifacts()

st.title(SITE_ADI)
st.caption("Eğitilmiş ANN modeli ile müşteri ayrılma olasılığı tahmini")

col1, col2 = st.columns(2)

with col1:
    credit_score = st.number_input("Kredi Puanı", min_value=300, max_value=900, value=650)
    geography = st.selectbox("Coğrafya", ["France", "Germany", "Spain"])
    gender = st.selectbox("Cinsiyet", ["Female", "Male"])
    age = st.number_input("Yaş", min_value=18, max_value=100, value=35)
    tenure = st.number_input("Görev Süresi (Yıl)", min_value=0, max_value=20, value=5)

with col2:
    balance = st.number_input("Denge", min_value=0.0, value=50000.0, step=1000.0)
    num_of_products = st.selectbox("Ürün Sayısı", [1, 2, 3, 4])
    has_cr_card = st.selectbox("Kredi Kartı Var mı?", [1, 0], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
    is_active_member = st.selectbox("Aktif Üye mi?", [1, 0], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
    estimated_salary = st.number_input("Tahmini Maaş", min_value=0.0, value=100000.0, step=1000.0)

if st.button("Müşteri Kaybını Tahmin Et", type="primary"):
    gender_encoded = le.transform([gender])[0]

    raw_row = np.array([[
        credit_score,
        geography,
        gender_encoded,
        age,
        tenure,
        balance,
        num_of_products,
        has_cr_card,
        is_active_member,
        estimated_salary,
    ]], dtype=object)

    x_encoded = ct.transform(raw_row)
    if hasattr(x_encoded, "toarray"):
        x_encoded = x_encoded.toarray()
    x_encoded = np.asarray(x_encoded, dtype=np.float64)

    x_scaled = sc.transform(x_encoded)

    prob = float(model.predict(x_scaled, verbose=0)[0][0])
    pct = prob * 100.0

    st.subheader("Tahmin Sonucu")
    st.metric("Ayrılma olasılığı", f"%{pct:.2f}")

    if prob >= 0.5:
        st.warning("Model tahmini: Müşterinin bankadan ayrılma riski yüksek (Exited).")
    else:
        st.success("Model tahmini: Müşterinin bankada kalma olasılığı yüksek (Stayed).")