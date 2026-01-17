import streamlit as st
import joblib

model = joblib.load("models/phishing_model.pkl")

st.title("Phishing Email Detector")

email = st.text_area("Paste an email here")

if st.button("Analyze"):
    prediction = model.predict([email])[0]
    prob = model.predict_proba([email])[0][1]

    if prediction == 1:
        st.error(f"⚠️ Phishing detected (confidence {prob:.2f})")
    else:
        st.success(f"✅ Legitimate email (confidence {1-prob:.2f})")
