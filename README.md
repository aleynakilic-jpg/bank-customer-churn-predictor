# Bank Customer Churn Predictor

An end-to-end Artificial Neural Network (ANN) web application built with **TensorFlow/Keras**, **scikit-learn**, and **Streamlit** to estimate the probability of bank customer churn (`Exited` vs. `Stayed`).

## Features
- Interactive Streamlit UI for real-time churn probability predictions.
- Preprocessing pipeline using `ColumnTransformer` (`OneHotEncoder`), `LabelEncoder`, and `StandardScaler`.
- Clear risk readout with probability percentage and threshold indicator.

## Setup & Run
```bash
pip install -r requirements.txt
streamlit run app.py
