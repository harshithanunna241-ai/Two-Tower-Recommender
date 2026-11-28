import argparse
import os

import pandas as pd
import torch

from src.models.two_tower import TwoTowerModel

EMBEDDING_DIM = 64

parser = argparse.ArgumentParser()
parser.add_argument("--user_id", type=int, required=True)
parser.add_argument("--k", type=int, default=10)
args = parser.parse_args()

device = torch.device("cpu")

train_df = pd.read_csv("data/processed/train_data.csv")
test_df = pd.read_csv("data/processed/test_data.csv")
user_mapping = pd.read_csv("data/processed/user_mapping.csv")
movie_mapping = pd.read_csv("data/processed/movie_mapping.csv")

user_id_to_idx = dict(zip(user_mapping["user_id"], user_mapping["user_idx"]))
idx_to_movie_id = dict(zip(movie_mapping["movie_idx"], movie_mapping["movie_id"]))
movie_id_to_idx = dict(zip(movie_mapping["movie_id"], movie_mapping["movie_idx"]))

# Titles: use the mapping file if it has them, otherwise try common raw files
titles = {}
if "title" in movie_mapping.columns:
    titles = dict(zip(movie_mapping["movie_id"], movie_mapping["title"]))
else:
       for path in ["data/raw/ml-100k/u.item", "data/raw/movies.csv"]:
        if os.path.exists(path):
            try:
                if path.endswith(".item"):
                    m = pd.read_csv(path, sep="|", header=None, encoding="latin-1")
                    titles = dict(zip(m[0], m[1]))
                else:
                    m = pd.read_csv(path)
                    id_col = "movieId" if "movieId" in m.columns else "movie_id"
                    titles = dict(zip(m[id_col], m["title"]))
            except Exception:
                pass
            break

if args.user_id not in user_id_to_idx:
    raise SystemExit(f"User {args.user_id} not found in training data.")

user_idx = user_id_to_idx[args.user_id]
num_users = len(user_mapping)
num_movies = len(movie_mapping)

model = TwoTowerModel(
    num_users=num_users,
    num_movies=num_movies,
    embedding_dim=EMBEDDING_DIM,
).to(device)
model.load_state_dict(torch.load("artifacts/two_tower_model.pth", map_location=device))
model.eval()

# Score every movie for this user
all_movies = torch.arange(num_movies, dtype=torch.long)
users = torch.full((num_movies,), user_idx, dtype=torch.long)
with torch.no_grad():
    scores = model(users, all_movies).reshape(-1)

# Hide movies the user has already rated
rated = pd.concat([train_df, test_df])
rated_ids = set(rated[rated["user_id"] == args.user_id]["movie_id"])
for movie_id in rated_ids:
    if movie_id in movie_id_to_idx:
        scores[movie_id_to_idx[movie_id]] = float("-inf")

top = torch.topk(scores, args.k)

print(f"\nTop {args.k} recommendations for user {args.user_id}:\n")
for rank, (idx, score) in enumerate(zip(top.indices.tolist(), top.values.tolist()), 1):
    movie_id = idx_to_movie_id[idx]
    name = titles.get(movie_id, f"movie_id {movie_id}")
    print(f"{rank:>2}. {name}  (score {score:.3f})")