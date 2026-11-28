\# Two-Tower Deep Recommender System



\## Project Overview

A deep learning-based movie recommendation system built using a Two-Tower Neural Network architecture.



The model learns user and movie embeddings and generates personalized movie recommendations.



\## Dataset

\- Dataset: MovieLens 100K

\- Users: 943

\- Movies: 1,682

\- Interactions: 100,000



\## Technologies

\- Python

\- PyTorch

\- Pandas

\- NumPy

\- FastAPI

\- HTML, CSS and JavaScript



\## Model Architecture

\- User embedding dimension: 64

\- Movie embedding dimension: 64

\- Two neural network towers

\- Dot-product scoring

\- Negative sampling

\- Binary Cross Entropy with Logits Loss



\## Evaluation Results



| Metric | Score |

|---|---:|

| Precision@10 | 0.1480 |

| Recall@10 | 0.1520 |

| NDCG@10 | 0.1940 |



Evaluation users: 918



\## Project Features

\- Movie recommendation for a selected user

\- Top-K recommendations

\- User interaction history

\- Movie details popup

\- IMDb search link

\- FastAPI backend

\- Browser-based frontend



\## Dataset Preparation

The project includes scripts for data inspection, exploratory data analysis, preprocessing, feature engineering and train/test splitting.



\## Model Artifacts

Generated artifacts include:

\- `artifacts/two\_tower\_model.pth`

\- `artifacts/user\_embeddings.pt`

\- `artifacts/movie\_embeddings.pt`



\## Running the Project

Run the backend and frontend using the startup instructions documented after verifying the project entry points.



\## Project Status

Model evaluation and frontend recommendation functionality have been tested. Training reproducibility and fresh application startup should be verified before final release.



