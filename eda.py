import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

DATA_PATH = Path("data/raw/ml-100k/ml-100k")
REPORTS_PATH = Path("reports")

REPORTS_PATH.mkdir(exist_ok=True)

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

# Rating distribution
plt.figure(figsize=(8, 5))
ratings["rating"].value_counts().sort_index().plot(kind="bar")
plt.title("Movie Rating Distribution")
plt.xlabel("Rating")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(REPORTS_PATH / "rating_distribution.png")
plt.close()

# User activity
user_counts = ratings.groupby("user_id").size()

plt.figure(figsize=(8, 5))
plt.hist(user_counts, bins=30)
plt.title("Ratings per User")
plt.xlabel("Number of Ratings")
plt.ylabel("Number of Users")
plt.tight_layout()
plt.savefig(REPORTS_PATH / "user_activity.png")
plt.close()

# Popular movies
movie_counts = ratings.groupby("movie_id").size()
top_movies = movie_counts.sort_values(ascending=False).head(10)

top_movies = top_movies.reset_index()
top_movies = top_movies.merge(movies, on="movie_id")

plt.figure(figsize=(10, 6))
plt.barh(top_movies["title"], top_movies[0] if 0 in top_movies.columns else top_movies.iloc[:, 1])
plt.title("Top 10 Most Rated Movies")
plt.xlabel("Number of Ratings")
plt.tight_layout()
plt.savefig(REPORTS_PATH / "popular_movies.png")
plt.close()

print("EDA completed successfully.")
print("Average rating:", round(ratings["rating"].mean(), 3))
print("Median rating:", ratings["rating"].median())
print("Unique users:", ratings["user_id"].nunique())
print("Unique movies:", ratings["movie_id"].nunique())
print("EDA charts saved inside reports.")