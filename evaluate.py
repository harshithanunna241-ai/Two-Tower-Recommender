import numpy as np
import pandas as pd
import torch

from src.models.two_tower import TwoTowerModel

K_VALUES = [10, 20]
TEST_PATH = "data/processed/test_data.csv"

device = torch.device("cpu")

train_df = pd.read_csv("data/processed/train_data.csv")
test_df = pd.read_csv(TEST_PATH)
user_mapping = pd.read_csv("data/processed/user_mapping.csv")
movie_mapping = pd.read_csv("data/processed/movie_mapping.csv")

num_users = len(user_mapping)
num_movies = len(movie_mapping)

user_id_to_idx = dict(zip(user_mapping["user_id"], user_mapping["user_idx"]))
movie_id_to_idx = dict(zip(movie_mapping["movie_id"], movie_mapping["movie_idx"]))

# Model
model = TwoTowerModel(
    num_users=num_users,
    num_movies=num_movies,
    embedding_dim=64,
).to(device)
model.load_state_dict(torch.load("artifacts/two_tower_model.pth", map_location=device))
model.eval()

# Items each user already saw in training (must not be recommended again)
seen = {}
for row in train_df.itertuples(index=False):
    if row.user_id in user_id_to_idx and row.movie_id in movie_id_to_idx:
        seen.setdefault(user_id_to_idx[row.user_id], set()).add(
            movie_id_to_idx[row.movie_id]
        )

# Ground truth: test movies the user liked
test_pos = test_df[test_df["rating"] >= 4]
truth = {}
for row in test_pos.itertuples(index=False):
    if row.user_id in user_id_to_idx and row.movie_id in movie_id_to_idx:
        truth.setdefault(user_id_to_idx[row.user_id], set()).add(
            movie_id_to_idx[row.movie_id]
        )

# Popularity baseline scores
pop_pos = train_df[train_df["rating"] >= 4]
pop_scores = np.zeros(num_movies)
for movie_id, count in pop_pos["movie_id"].value_counts().items():
    if movie_id in movie_id_to_idx:
        pop_scores[movie_id_to_idx[movie_id]] = count

all_movies = torch.arange(num_movies, dtype=torch.long, device=device)


def metrics_for(scores, user_idx, max_k):
    scores = scores.copy()
    for m in seen.get(user_idx, ()):
        scores[m] = -np.inf
    top = np.argsort(-scores)[:max_k]
    return top


def evaluate(score_fn, name):
    results = {k: {"recall": [], "hit": [], "ndcg": []} for k in K_VALUES}
    max_k = max(K_VALUES)

    for user_idx, relevant in truth.items():
        scores = score_fn(user_idx)
        top = metrics_for(scores, user_idx, max_k)

        for k in K_VALUES:
            top_k = top[:k]
            hits = [1 if m in relevant else 0 for m in top_k]

            results[k]["recall"].append(sum(hits) / len(relevant))
            results[k]["hit"].append(1.0 if sum(hits) > 0 else 0.0)

            dcg = sum(h / np.log2(i + 2) for i, h in enumerate(hits))
            ideal = sum(1 / np.log2(i + 2) for i in range(min(len(relevant), k)))
            results[k]["ndcg"].append(dcg / ideal if ideal > 0 else 0.0)

    print(f"\n{name}  (users evaluated: {len(truth)})")
    for k in K_VALUES:
        print(
            f"  K={k:<3} Recall: {np.mean(results[k]['recall']):.4f} | "
            f"HitRate: {np.mean(results[k]['hit']):.4f} | "
            f"NDCG: {np.mean(results[k]['ndcg']):.4f}"
        )


def model_scores(user_idx):
    users = torch.full((num_movies,), user_idx, dtype=torch.long, device=device)
    with torch.no_grad():
        return model(users, all_movies).reshape(-1).cpu().numpy()


def popularity_scores(user_idx):
    return pop_scores


print("Evaluating...")
evaluate(popularity_scores, "Popularity baseline")
evaluate(model_scores, "Two-Tower model")