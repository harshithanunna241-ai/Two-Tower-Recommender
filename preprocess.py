import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/raw/ml-100k/ml-100k")
OUTPUT_PATH = Path("data/processed")

OUTPUT_PATH.mkdir(exist_ok=True)

ratings = pd.read_csv(
    DATA_PATH / "u.data",
    sep="\t",
    names=["user_id", "movie_id", "rating", "timestamp"]
)

movies = pd.read_csv(
    DATA_PATH / "u.item",
    sep="|",
    encoding="latin-1",
    header=None,
    usecols=[0, 1],
    names=["movie_id", "title"]
)

# Merge ratings with movie titles
df = ratings.merge(
    movies,
    on="movie_id",
    how="left"
)

# Remove duplicate interactions
df = df.drop_duplicates(
    subset=["user_id", "movie_id"]
)

# Sort records
df = df.sort_values(
    ["user_id", "timestamp"]
).reset_index(drop=True)

# Save processed data
output_file = OUTPUT_PATH / "ratings_processed.csv"

df.to_csv(output_file, index=False)

print("Preprocessing completed.")
print("Processed shape:", df.shape)
print("Missing movie titles:", df["title"].isna().sum())
print("Saved:", output_file)