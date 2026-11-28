
import pandas as pd

# Load datasets
train_df = pd.read_csv("data/processed/train_data.csv")
test_df = pd.read_csv("data/processed/test_data.csv")

# Positive ratings = relevant movies
train_positive = train_df[train_df["rating"] >= 4]
test_positive = test_df[test_df["rating"] >= 4]

# User statistics
train_users = set(train_df["user_id"])
test_users = set(test_df["user_id"])

train_positive_users = set(train_positive["user_id"])
test_positive_users = set(test_positive["user_id"])

# Movie statistics
train_movies = set(train_df["movie_id"])
test_movies = set(test_df["movie_id"])

train_positive_movies = set(train_positive["movie_id"])
test_positive_movies = set(test_positive["movie_id"])

# --------------------------------------------------
# Analysis
# --------------------------------------------------
print("\n" + "=" * 55)
print(" TWO-TOWER RECOMMENDER - DATA ANALYSIS")
print("=" * 55)

print("\nDataset statistics:")
print(f"Training interactions: {len(train_df)}")
print(f"Test interactions: {len(test_df)}")

print(f"\nTraining users: {len(train_users)}")
print(f"Test users: {len(test_users)}")
print(f"Training positive users: {len(train_positive_users)}")
print(f"Test positive users: {len(test_positive_users)}")

print(f"\nTraining movies: {len(train_movies)}")
print(f"Test movies: {len(test_movies)}")
print(f"Training positive movies: {len(train_positive_movies)}")
print(f"Test positive movies: {len(test_positive_movies)}")

# --------------------------------------------------
# Cold-start analysis
# --------------------------------------------------
new_test_users = test_users - train_users
new_test_movies = test_movies - train_movies

print("\nCold-start analysis:")
print(f"Users unseen during training: {len(new_test_users)}")
print(f"Movies unseen during training: {len(new_test_movies)}")

# --------------------------------------------------
# Positive interaction coverage
# --------------------------------------------------
new_positive_movies = test_positive_movies - train_movies

print("\nPositive movie coverage:")
print(f"Test positive movies: {len(test_positive_movies)}")
print(f"Positive movies not in training: {len(new_positive_movies)}")

# --------------------------------------------------
# Overlap
# --------------------------------------------------
common_users = train_users & test_users
common_movies = train_movies & test_movies

print("\nTrain-Test overlap:")
print(f"Common users: {len(common_users)}")
print(f"Common movies: {len(common_movies)}")

print("\n" + "=" * 55)
print(" ANALYSIS COMPLETED")
print("=" * 55)
