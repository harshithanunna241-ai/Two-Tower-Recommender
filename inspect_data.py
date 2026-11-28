import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/raw/ml-100k/ml-100k")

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

print("=" * 50)
print("MOVIELENS DATASET INSPECTION")
print("=" * 50)

print("\nRatings shape:", ratings.shape)
print("Movies shape:", movies.shape)

print("\nRatings sample:")
print(ratings.head())

print("\nMovies sample:")
print(movies.head())

print("\nUnique users:", ratings["user_id"].nunique())
print("Unique movies rated:", ratings["movie_id"].nunique())
print("Total ratings:", len(ratings))

print("\nRating distribution:")
print(ratings["rating"].value_counts().sort_index())

print("\nDataset inspection completed.")