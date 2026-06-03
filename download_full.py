from datasets import load_dataset
import pandas as pd
import os

os.makedirs("data", exist_ok=True)

# Full set = 50% agreement version
ds = load_dataset("takala/financial_phrasebank", "sentences_50agree")

df = pd.DataFrame(ds["train"])
print(df.head())
print("Rows:", len(df))

df.to_csv("data/financial_phrasebank_full.csv", index=False)
print("Saved: data/financial_phrasebank_full.csv")