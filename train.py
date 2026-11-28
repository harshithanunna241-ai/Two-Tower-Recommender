import os
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

from src.models.two_tower import TwoTowerModel


# Configuration
SEED = 42
BATCH_SIZE = 1024
EPOCHS = 30
LEARNING_RATE = 0.001
EMBEDDING_DIM = 64
NEG_RATIO = 4          # negatives per positive
POP_SHARE = 0.5        # fraction of negatives sampled by popularity

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Load data
train_df = pd.read_csv("data/processed/train_data.csv")
user_mapping = pd.read_csv("data/processed/user_mapping.csv")
movie_mapping = pd.read_csv("data/processed/movie_mapping.csv")

num_users = len(user_mapping)
num_movies = len(movie_mapping)

user_id_to_idx = dict(zip(user_mapping["user_id"], user_mapping["user_idx"]))
movie_id_to_idx = dict(zip(movie_mapping["movie_id"], movie_mapping["movie_idx"]))

# Everything a user has rated in training (index space)
seen = {}
for row in train_df.itertuples(index=False):
    if row.user_id in user_id_to_idx and row.movie_id in movie_id_to_idx:
        seen.setdefault(user_id_to_idx[row.user_id], set()).add(
            movie_id_to_idx[row.movie_id]
        )

positive_df = train_df[train_df["rating"] >= 4]
pos_users = np.array([user_id_to_idx[u] for u in positive_df["user_id"]])
pos_movies = np.array([movie_id_to_idx[m] for m in positive_df["movie_id"]])
N = len(pos_users)

# Popularity distribution for negative sampling (smoothed)
counts = np.bincount(pos_movies, minlength=num_movies).astype(np.float64)
pop_probs = counts ** 0.75
pop_probs = pop_probs / pop_probs.sum()


def build_epoch_data():
    """Fresh negatives every epoch."""
    pop_draws = np.random.choice(num_movies, size=(N, NEG_RATIO), p=pop_probs)
    uni_draws = np.random.randint(0, num_movies, size=(N, NEG_RATIO))
    use_pop = np.random.rand(N, NEG_RATIO) < POP_SHARE
    negs = np.where(use_pop, pop_draws, uni_draws)

    # Replace any negative the user has actually rated
    for i in range(N):
        user_seen = seen.get(pos_users[i], ())
        for j in range(NEG_RATIO):
            while negs[i, j] in user_seen:
                negs[i, j] = random.randrange(num_movies)

    users = np.concatenate([pos_users, np.repeat(pos_users, NEG_RATIO)])
    movies = np.concatenate([pos_movies, negs.reshape(-1)])
    labels = np.concatenate([np.ones(N), np.zeros(N * NEG_RATIO)])

    return TensorDataset(
        torch.tensor(users, dtype=torch.long),
        torch.tensor(movies, dtype=torch.long),
        torch.tensor(labels, dtype=torch.float32),
    )


# Model
model = TwoTowerModel(
    num_users=num_users,
    num_movies=num_movies,
    embedding_dim=EMBEDDING_DIM,
).to(device)

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)


# Training
print("Starting Two-Tower training (v2)", flush=True)
print(f"Device: {device}", flush=True)
print(f"Positive interactions: {N}", flush=True)
print(f"Samples per epoch: {N * (1 + NEG_RATIO)}", flush=True)

for epoch in range(EPOCHS):

    model.train()
    loader = DataLoader(build_epoch_data(), batch_size=BATCH_SIZE, shuffle=True)

    total_loss = 0.0

    for user_idx, movie_idx, labels in loader:
        user_idx = user_idx.to(device)
        movie_idx = movie_idx.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        predictions = model(user_idx, movie_idx).reshape(-1)
        loss = criterion(predictions, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(
        f"Epoch {epoch + 1}/{EPOCHS} - Loss: {total_loss / len(loader):.4f}",
        flush=True,
    )


# Save model
os.makedirs("artifacts", exist_ok=True)
torch.save(model.state_dict(), "artifacts/two_tower_model.pth")

print("\nTraining completed.", flush=True)
print("Model saved: artifacts/two_tower_model.pth", flush=True)