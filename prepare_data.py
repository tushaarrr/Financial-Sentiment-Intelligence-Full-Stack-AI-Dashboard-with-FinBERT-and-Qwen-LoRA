import pandas as pd
from sklearn.model_selection import train_test_split
import os

os.makedirs("data/processed", exist_ok=True)

file_path = "data/all-data.csv"

df = pd.read_csv(
    file_path,
    header=None,
    names=["label", "text"],
    encoding="latin-1"
)

df["label"] = df["label"].astype(str).str.lower().str.strip()
df["text"] = df["text"].astype(str).str.strip()

df = df.dropna()
df = df[df["text"] != ""]

train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

train_df.to_csv("data/processed/train.csv", index=False)
test_df.to_csv("data/processed/test.csv", index=False)

print("Total rows:", len(df))
print("Train rows:", len(train_df))
print("Test rows:", len(test_df))
print(df["label"].value_counts())