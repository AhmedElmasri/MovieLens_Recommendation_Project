#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
evaluate.py
Quick offline evaluation (sampled).
"""

import pandas as pd
import numpy as np
from pathlib import Path
from scipy import sparse
from sklearn.neighbors import NearestNeighbors

DATA_DIR = Path(r"D:\Data Science_Epslion\Internship\Project 4\MovieLens_Recommendation_Project\Data\clean")

def main():
    ratings = pd.read_parquet(DATA_DIR / "ratings_clean.parquet")
    ratings = ratings.astype({"userId":"int32","movieId":"int32","rating":"float32"})

    users = ratings["userId"].unique()[:5000]
    subset = ratings[ratings["userId"].isin(users)]

    train = subset.groupby("userId").apply(lambda x: x.iloc[:-1]).reset_index(drop=True)
    test  = subset.groupby("userId").apply(lambda x: x.iloc[-1:]).reset_index(drop=True)

    mean = train.groupby("userId")["rating"].mean()
    train = train.join(mean.rename("mean"), on="userId")
    train["rating_centered"] = train["rating"] - train["mean"]

    u = train["userId"].unique()
    m = train["movieId"].unique()
    u2i = {u:i for i,u in enumerate(u)}
    m2i = {m:i for i,m in enumerate(m)}

    R = sparse.csr_matrix((train["rating_centered"], (train["userId"].map(u2i), train["movieId"].map(m2i))))

    knn = NearestNeighbors(metric="cosine", algorithm="brute", n_neighbors=50)
    knn.fit(R.T)

    hits = 0
    for _,row in test.iterrows():
        if row.movieId not in m2i: continue
        recs = knn.kneighbors(R.T[m2i[row.movieId]], n_neighbors=10, return_distance=False)
        if m2i[row.movieId] in recs:
            hits += 1

    print("Hit rate:", hits/len(test))

if __name__ == "__main__":
    main()
