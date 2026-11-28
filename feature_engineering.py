import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/processed/ratings_processed.csv")
OUTPUT_PATH = Path("data/processed")

df = pd.read_csv(DATA_PATH)

# Create integer mappings for users
unique_users = df["user_id"].unique()
user_mapping = {user: idx for idx, user in enumerate(unique_users)}
df["user_idx"] = df["user_id"].map(user_mapping)

# Create integer mappings for movies
unique_movies = df["movie_id"].unique()
movie_mapping = {movie: idx for idx, movie in enumerate(unique_movies)}
df["movie_idx"] = df["movie_id"].map(movie_mapping)

# Save mappings
pd.DataFrame(
    list(user_mapping.items()),
    columns=["user_id", "user_idx"]
).to_csv(OUTPUT_PATH / "user_mapping.csv", index=False)

pd.DataFrame(
    list(movie_mapping.items()),
    columns=["movie_id", "movie_idx"]
).to_csv(OUTPUT_PATH / "movie_mapping.csv", index=False)

# Save engineered dataset
df.to_csv(OUTPUT_PATH / "ratings_features.csv", index=False)

print("Feature engineering completed.")
print("Users:", len(user_mapping))
print("Movies:", len(movie_mapping))
print("Dataset shape:", df.shape)
print("Saved: ratings_features.csv")