import torch
import pandas as pd
from pathlib import Path

from src.models.two_tower import TwoTowerModel

def main():

    DATA_PATH = Path("data/processed")
    ARTIFACT_PATH = Path("artifacts")

    num_users = len(pd.read_csv(DATA_PATH / "user_mapping.csv"))
    num_movies = len(pd.read_csv(DATA_PATH / "movie_mapping.csv"))

    model = TwoTowerModel(
        num_users=num_users,
        num_movies=num_movies,
        embedding_dim=64
    )

    model.load_state_dict(
        torch.load(
            ARTIFACT_PATH / "two_tower_model.pth",
            map_location="cpu"
        )
    )

    model.eval()

    with torch.no_grad():

        user_embeddings = model.get_user_embeddings()
        movie_embeddings = model.get_movie_embeddings()

    torch.save(
        user_embeddings,
        ARTIFACT_PATH / "user_embeddings.pt"
    )

    torch.save(
        movie_embeddings,
        ARTIFACT_PATH / "movie_embeddings.pt"
    )

    print("Embedding generation completed.")
    print("User embeddings:", user_embeddings.shape)
    print("Movie embeddings:", movie_embeddings.shape)

    print("Saved:")
    print("artifacts/user_embeddings.pt")
    print("artifacts/movie_embeddings.pt")


if __name__ == "__main__":
    main()