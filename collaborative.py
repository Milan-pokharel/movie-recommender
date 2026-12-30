"""Learn which movies are liked by the same people, from MovieLens ratings."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

LIKED = 4.0  # stars


def load_likes(folder, movie_ids, chunk_rows=4_000_000):
    """Return (likes, first_seen).

    `likes` has columns user, position (row in the catalogue) and timestamp.
    `first_seen` maps each user to their first rating of any movie. Ratings
    are read in chunks because the full file does not fit in small memory.
    """
    folder = Path(folder)
    links = pd.read_csv(folder / "links.csv").dropna(subset=["tmdbId"])
    catalogue = {movie_id: i for i, movie_id in enumerate(movie_ids)}
    position = links.set_index("movieId")["tmdbId"].astype(int).map(catalogue).dropna().astype(int)

    likes, first_seen = [], []
    columns = {"userId": "int32", "movieId": "int32", "rating": "float32", "timestamp": "int64"}
    for chunk in pd.read_csv(folder / "ratings.csv", dtype=columns, chunksize=chunk_rows):
        first_seen.append(chunk.groupby("userId")["timestamp"].min())
        chunk = chunk[(chunk["rating"] >= LIKED) & chunk["movieId"].isin(position.index)]
        likes.append(
            pd.DataFrame(
                {
                    "user": chunk["userId"],
                    "position": chunk["movieId"].map(position).astype("int32"),
                    "timestamp": chunk["timestamp"],
                }
            )
        )
    return pd.concat(likes, ignore_index=True), pd.concat(first_seen).groupby(level=0).min()


def count_likes(likes, n_movies):
    """Return (shared, totals, users): co-like counts, likes per movie, user count."""
    users, rows = np.unique(likes["user"], return_inverse=True)
    liked = csr_matrix(
        (np.ones(len(likes), dtype="float32"), (rows, likes["position"])), shape=(len(users), n_movies)
    )
    liked.data[:] = 1  # a movie listed twice in links.csv still counts once
    shared = (liked.T @ liked).toarray()
    np.fill_diagonal(shared, 0)
    return shared, np.asarray(liked.sum(axis=0)).ravel(), len(users)


def build_similarity(shared, totals, popularity_power=0.85, shrink=200, neighbours=100):
    """Score each pair by shared likes, corrected for the candidate's popularity.

    `shrink` lowers scores that rest on few ratings. Only the strongest
    neighbours of each movie are kept, so the file stays small.
    """
    size = (totals + shrink).astype("float32")
    scores = shared / (size[None, :] ** popularity_power * size[:, None] ** (1 - popularity_power))
    if neighbours < scores.shape[1]:
        weakest = np.argpartition(-scores, neighbours, axis=1)[:, neighbours:]
        np.put_along_axis(scores, weakest, 0, axis=1)
    return csr_matrix(scores.astype("float32"))
