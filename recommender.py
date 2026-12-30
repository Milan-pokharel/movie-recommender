"""Content-based recommender: data preparation, training and lookup."""
import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd
from nltk.stem.porter import PorterStemmer
from scipy.sparse import load_npz, save_npz
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"

# How far one standard deviation of rating, or of log vote count, moves a movie
# in cosine units. Small on purpose: it reorders close matches and rarely
# overrides content. Tuned on half of the benchmark queries (see readme).
QUALITY_WEIGHT = 0.005

_stemmer = PorterStemmer()


def _names(raw, limit=None):
    return [item["name"] for item in ast.literal_eval(raw)][:limit]


def _director(raw):
    return [p["name"] for p in ast.literal_eval(raw) if p["job"] == "Director"][:1]


def clean_text(text):
    """Lowercase, strip punctuation, remove stopwords, then stem.

    Stopwords must go before stemming: "this" stems to "thi", which no
    stopword list recognises.
    """
    words = re.findall(r"[^\W_]+", text.lower())
    return " ".join(_stemmer.stem(w) for w in words if w not in ENGLISH_STOP_WORDS)


def load_movies(movies_csv, credits_csv):
    """Return one row per movie, indexed 0..n-1, with a cleaned `tags` column."""
    movies = pd.read_csv(movies_csv)
    credits = pd.read_csv(credits_csv)[["movie_id", "cast", "crew"]]

    # Join on ID, not title: different films can share a title.
    df = movies.merge(
        credits, left_on="id", right_on="movie_id", validate="one_to_one"
    )
    # Row position must equal matrix row, so reset the index after dropping.
    df = df.dropna(subset=["overview"]).reset_index(drop=True)

    tags = [
        " ".join([overview, *_names(genres), *_names(keywords), *_names(cast, 3), *_director(crew)])
        for overview, genres, keywords, cast, crew in zip(
            df["overview"], df["genres"], df["keywords"], df["cast"], df["crew"]
        )
    ]
    year = pd.to_datetime(df["release_date"], errors="coerce").dt.year.astype("Int64")
    return pd.DataFrame(
        {
            "movie_id": df["movie_id"],
            "title": df["title"],
            "year": year,
            "vote_average": df["vote_average"],
            "vote_count": df["vote_count"],
            "tags": [clean_text(t) for t in tags],
        }
    )


def build_matrix(tags):
    vectorizer = TfidfVectorizer(max_features=30_000, ngram_range=(1, 2), sublinear_tf=True)
    return vectorizer.fit_transform(tags)


def quality_boost(movies, prior_votes=200):
    """Ranking bonus for well-rated, widely seen movies.

    Ratings are pulled towards the average when there are few votes, so a 10/10
    from two people does not beat an 8/10 from thousands.
    """
    votes, rating = movies["vote_count"], movies["vote_average"]
    weighted = (votes * rating + prior_votes * rating.mean()) / (votes + prior_votes)

    def standardise(values):
        spread = values.std()
        return (values - values.mean()) / spread if spread > 0 else values * 0.0

    return QUALITY_WEIGHT * (standardise(weighted) + standardise(np.log1p(votes))).to_numpy()


class Recommender:
    """Finds similar movies. Movies are identified by row position."""

    def __init__(self, movies, matrix):
        if len(movies) != matrix.shape[0]:
            raise ValueError(f"{len(movies)} movies but {matrix.shape[0]} matrix rows")
        self.movies = movies.reset_index(drop=True)
        self.matrix = matrix.tocsr()
        self.boost = quality_boost(self.movies)

    @classmethod
    def load(cls, folder=ARTIFACTS):
        folder = Path(folder)
        return cls(pd.read_parquet(folder / "movies.parquet"), load_npz(folder / "tfidf_matrix.npz"))

    def save(self, folder=ARTIFACTS):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.movies.to_parquet(folder / "movies.parquet", index=False)
        save_npz(folder / "tfidf_matrix.npz", self.matrix)

    def label(self, position):
        """Title with year, so same-name films can be told apart."""
        row = self.movies.iloc[position]
        return row["title"] if pd.isna(row["year"]) else f"{row['title']} ({row['year']})"

    def recommend(self, position, k=5):
        """Return the k best matches, best first. `score` is content similarity only."""
        if not 0 <= position < len(self.movies):
            raise IndexError(f"No movie at position {position}")
        # Rows are L2-normalised, so the dot product is cosine similarity.
        scores = (self.matrix @ self.matrix[position].T).toarray().ravel()
        order = np.argsort(-(scores + self.boost), kind="stable")
        best = order[order != position][:k]
        return self.movies.iloc[best].assign(score=scores[best])
