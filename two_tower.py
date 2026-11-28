import torch
import torch.nn as nn


class TwoTowerModel(nn.Module):

    def __init__(
        self,
        num_users,
        num_movies,
        embedding_dim=64
    ):
        super().__init__()

        # User tower
        self.user_embedding = nn.Embedding(
            num_users,
            embedding_dim
        )

        # Movie tower
        self.movie_embedding = nn.Embedding(
            num_movies,
            embedding_dim
        )

        # User tower network
        self.user_tower = nn.Sequential(
            nn.Linear(embedding_dim, 128),
            nn.ReLU(),
            nn.Linear(128, embedding_dim)
        )

        # Movie tower network
        self.movie_tower = nn.Sequential(
            nn.Linear(embedding_dim, 128),
            nn.ReLU(),
            nn.Linear(128, embedding_dim)
        )

    def forward(self, user_idx, movie_idx):

        user_emb = self.user_embedding(user_idx)
        movie_emb = self.movie_embedding(movie_idx)

        user_vector = self.user_tower(user_emb)
        movie_vector = self.movie_tower(movie_emb)

        # Similarity score
        score = torch.sum(
            user_vector * movie_vector,
            dim=1
        )

        return score

    def get_user_embeddings(self):

        users = torch.arange(
            self.user_embedding.num_embeddings
        )

        user_emb = self.user_embedding(users)
        return self.user_tower(user_emb)

    def get_movie_embeddings(self):

        movies = torch.arange(
            self.movie_embedding.num_embeddings
        )

        movie_emb = self.movie_embedding(movies)
        return self.movie_tower(movie_emb)