
# 🎬 Movie Recommendation System (User-Based Inference)

## Project Overview
This project builds a **movie recommendation web application** where the input is a **User ID**, and the system recommends **top-N movies** for that user.

The system is designed to work efficiently with **large-scale datasets** (e.g. MovieLens 32M ratings) using **sparse matrices** and **Item–Item Collaborative Filtering (KNN with cosine similarity)**.  
It is optimized to run on a **local machine** and structured in a clean, professional, and human-readable way.

---

## Project Structure
```
movie_recommender_project/
│
├── data/
│   └── cleaned/
│       ├── ratings_clean.parquet
│       ├── movies_clean.parquet
│       └── tags_clean.parquet (optional)
│
├── artifacts/
│   ├── user_item_matrix.npz
│   ├── knn_model.joblib
│   ├── id_mappings.joblib
│   └── movies.parquet
│
├── train.py
├── inference.py
├── evaluate.py
├── app.py
├── README.md
└── requirements.txt
```

---

## Data
The system expects **cleaned Parquet files**:

- `ratings_clean.parquet`
  - `userId` (int)
  - `movieId` (int)
  - `rating` (float)

- `movies_clean.parquet`
  - `movieId` (int)
  - `title` (string)
  - `genres` (string)

Parquet is used for:
- Faster loading
- Lower memory usage
- Strong typing for ML pipelines

---

## Model Choice
### Item–Item Collaborative Filtering
- Uses **cosine similarity**
- Built with **sklearn NearestNeighbors**
- Operates on a **sparse user–item matrix**
- Scales well for millions of ratings

This approach avoids building a dense similarity matrix, which is not feasible for large datasets.

---

## Training
Build the recommender model and save artifacts:

```bash
python train.py   --data_dir data/cleaned   --artifact_dir artifacts   --n_neighbors 50
```

Artifacts saved:
- Sparse matrix (`.npz`)
- Trained KNN model
- ID mappings
- Movies metadata

---

## Inference
Generate recommendations for a user:

```bash
python inference.py   --user_id 10   --artifact_dir artifacts   --top_k 10
```

Returns:
- Movie titles
- Genres
- Predicted relevance score

---

## Evaluation
Offline evaluation using a simple train/test split:

```bash
python evaluate.py   --ratings_path data/cleaned/ratings_clean.parquet   --movies_path data/cleaned/movies_clean.parquet   --k 10
```

Metrics:
- Precision@K
- Recall@K

---

## Web Application
Run the Streamlit app:

```bash
streamlit run app.py
```

Features:
- Input: `User ID`
- Output: Top recommended movies
- Fast startup using cached artifacts

---

## Requirements
Main dependencies:
- Python 3.9+
- pandas
- numpy
- scipy
- scikit-learn
- joblib
- pyarrow
- streamlit

---

## Notes
- Designed for **large datasets**
- Clean, linear pipeline (similar to clustering projects)
- Ready for extension into **Hybrid Recommender Systems**
  (genres, tags, content-based features)

