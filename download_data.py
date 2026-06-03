from datasets import load_dataset
import pandas as pd
import os

os.makedirs("data", exist_ok=True)

print("Downloading dataset...")

dataset = load_dataset("takala/financial_phrasebank")

df = pd.DataFrame(dataset["train"])

label_map = {
    0: "negative",
    1: "neutral",
    2: "positive"
}

df["label_text"] = df["label"].map(label_map)

print(df.head())
print("Total Rows:", len(df))

df.to_csv("data/financial_phrasebank.csv", index=False)

print("Saved to data/financial_phrasebank.csv")