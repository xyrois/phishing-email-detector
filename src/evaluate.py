import pandas as pd
import joblib
from sklearn.metrics import classification_report

df = pd.read_csv("data/processed/emails_clean.csv")
model = joblib.load("models/phishing_model.pkl")

X = df["text"]
y = df["label"]

preds = model.predict(X)

print(classification_report(y, preds))
