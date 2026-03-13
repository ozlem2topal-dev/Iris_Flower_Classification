import streamlit as st
import numpy as np
import joblib

st.title("🌸 Iris Flower Classification")

model = joblib.load("iris_model.pkl")
classes = ['Setosa', 'Versicolor', 'Virginica']

# Inputlar
sl = st.number_input("Sepal Length (cm)", 0.0, 10.0, 5.1, 0.1)
sw = st.number_input("Sepal Width (cm)", 0.0, 10.0, 3.5, 0.1)
pl = st.number_input("Petal Length (cm)", 0.0, 10.0, 1.4, 0.1)
pw = st.number_input("Petal Width (cm)", 0.0, 10.0, 0.2, 0.1)

# ID değeri (1-150 arası, varsayılan 1)
id_val = st.number_input("ID (1-150)", 1, 150, 1, 1)

if st.button("Predict"):
    # 5 feature: [ID, sl, sw, pl, pw]
    input_data = np.array([[id_val, sl, sw, pl, pw]])
    pred = model.predict(input_data)[0]
    st.success(f"### {classes[pred]}")