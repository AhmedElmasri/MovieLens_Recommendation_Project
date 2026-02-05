#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
train.py
Train item-item KNN recommender and save artifacts.

Artifacts are saved to:
D:\Data Science_Epslion\Internship\Project 4\MovieLens_Recommendation_Project\models

Cleaned data is loaded from:
D:\Data Science_Epslion\Internship\Project 4\MovieLens_Recommendation_Project\Data\clean
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.neighbors import NearestNeighbors
import joblib

DATA_DIR = Path(r"D:\Data Science_Epslion\Internship\Project 4\MovieLens_Recommendation_Project\Data\clean")
ART_DIR = Path(r"D:\Data Science_Epslion\Internship\Project 4\MovieLens_Recommendation_Project\models")

ART_DIR.mkdir(parents=True, exist_ok=True)

def main():
    ratings = pd.read_parquet(DATA_DIR / "ratings_clean.parquet")
    movies  = pd.read_parquet(DATA_DIR / "movies_clean.parquet")

    ratings = ratings.dropna(subset=["userId","movieId","rating"])
    ratings = ratings.astype({"userId":"int32","movieId":"int32","rating":"float32"})

    # Mean-centering
    user_mean = ratings.groupby("userId")["rating"].mean().astype("float32")
    ratings = ratings.join(user_mean.rename("user_mean"), on="userId")
    ratings["rating_centered"] = ratings["rating"] - ratings["user_mean"]

    # Build sparse matrix
    users = ratings["userId"].unique()
    movies_ids = ratings["movieId"].unique()

    u2i = {u:i for i,u in enumerate(users)}
    m2i = {m:i for i,m in enumerate(movies_ids)}
    i2m = {i:m for m,i in m2i.items()}

    row = ratings["userId"].map(u2i).to_numpy()
    col = ratings["movieId"].map(m2i).to_numpy()
    data = ratings["rating_centered"].to_numpy(np.float32)

    R = sparse.csr_matrix((data,(row,col)), shape=(len(users),len(movies_ids)))

    knn = NearestNeighbors(metric="cosine", algorithm="brute", n_neighbors=50, n_jobs=-1)
    knn.fit(R.T)

    # Popular fallback
    popular = (
        ratings.groupby("movieId")
        .size()
        .rename("num_ratings")
        .reset_index()
        .merge(movies, on="movieId")
        .sort_values("num_ratings", ascending=False)
        .head(200)
    )

    sparse.save_npz(ART_DIR / "R_user_item_centered.npz", R)
    joblib.dump(knn, ART_DIR / "knn_item_cosine.joblib")
    joblib.dump(
        {
            "user_id_to_idx": u2i,
            "idx_to_movie_id": i2m,
            "user_mean": user_mean.to_dict()
        },
        ART_DIR / "mappings.joblib"
    )

    movies.to_parquet(ART_DIR / "movies_clean.parquet")
    popular.to_parquet(ART_DIR / "popular_movies.parquet")

    print("Training complete. Artifacts saved to:", ART_DIR)

if __name__ == "__main__":
    main()
