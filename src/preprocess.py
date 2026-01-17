import pandas as pd
import re

def clean_text(text):
    if pd.isna(text):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+", " URL ", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# Load raw data
df = pd.read_csv("data/raw/enron_spam_data.csv")

# Combine subject + message safely
df["Subject"] = df["Subject"].fillna("")
df["Message"] = df["Message"].fillna("")

df["text"] = df["Subject"] + " " + df["Message"]
df["text"] = df["text"].apply(clean_text)

# Drop rows that are STILL empty after cleaning
df = df[df["text"].str.len() > 0]

# Label encoding
df["label"] = df["Spam/Ham"].map({"ham": 0, "spam": 1})

# Save processed data
df[["text", "label"]].to_csv("data/processed/emails_clean.csv", index=False)

print("✅ Cleaned dataset saved.")
print(df["label"].value_counts())
