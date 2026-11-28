import pandas as pd
import random
from pathlib import Path

DATA_PATH = Path("data/processed/ratings_features.csv")
OUTPUT_PATH = Path("data/processed")

df = pd.read_csv(DATA_PATH)

# Reproducible shuffle
random.seed(42)
indices = list(range(len(df)))
random.shuffle(indices)

split_index = int(len(df) * 0.8)

train_indices = indices[:split_index]
test_indices = indices[split_index:]

train_df = df.iloc[train_indices].reset_index(drop=True)
test_df = df.iloc[test_indices].reset_index(drop=True)

train_df.to_csv(OUTPUT_PATH / "train_data.csv", index=False)
test_df.to_csv(OUTPUT_PATH / "test_data.csv", index=False)

print("Train-test split completed.")
print("Train shape:", train_df.shape)
print("Test shape:", test_df.shape)
print("Train interactions:", len(train_df))
print("Test interactions:", len(test_df))
print("Saved train_data.csv and test_data.csv")