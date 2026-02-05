#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
inference.py
Run inference using trained artifacts.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
import joblib

ART_DIR = Path(r"D:\Data Science_Epslion\Internship\Project 4\MovieLens_Recommendation_Project\models")

def load():
    R = sparse.load_npz(ART_DIR / "R_user_item_centered.npz").tocsr()
    knn = joblib.load(ART_DIR / "knn_item_cosine.joblib")
    maps = joblib.load(ART_DIR / "mappings.joblib")
    movies = pd.read_parquet(ART_DIR / "movies_clean.parquet")
    popular = pd.read_parquet(ART_DIR / "popular_movies.parquet")
    return R, knn, maps, movies, popular

def recommend(user_id, top_k=10):
    R, knn, maps, movies, popular = load()

    if user_id not in maps["user_id_to_idx"]:
        return popular.head(top_k)

    uidx = maps["user_id_to_idx"][user_id]
    user_vec = R[uidx]

    scores = {}
    for m_idx, r in zip(user_vec.indices, user_vec.data):
        dists, neigh = knn.kneighbors(R.T[m_idx], n_neighbors=50)
        for n,d in zip(neigh[0], dists[0]):
            scores[n] = scores.get(n,0) + (1-d)*r

    top = sorted(scores.items(), key=lambda x:x[1], reverse=True)[:top_k]
    rec_ids = [maps["idx_to_movie_id"][i] for i,_ in top]

    return movies[movies["movieId"].isin(rec_ids)]

if __name__ == "__main__":
    print(recommend(1))
