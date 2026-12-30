import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from collaborative import build_similarity, count_likes, load_likes
from evaluate import evaluate_taste, split_by_time
from recommender import Recommender

N = 12


@pytest.fixture
def movies():
    return pd.DataFrame(
        {"movie_id": range(100, 100 + N), "title": list("ABCDEFGHIJKL"), "year": [2000] * N,
         "vote_count": [100] * N, "vote_average": [6.0] * N}
    )


@pytest.fixture
def folder(tmp_path):
    # Users 1-10 like movies 0-5 and dislike 6. Users 11-20 like movies 6-10. Nobody rates 11.
    rows = [(u, i, 5.0, u) for u in range(1, 11) for i in range(6)]
    rows += [(u, 6, 1.0, 0) for u in range(1, 11)]
    rows += [(u, i, 4.0, u) for u in range(11, 21) for i in range(6, 11)]
    pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"]).to_csv(
        tmp_path / "ratings.csv", index=False)
    pd.DataFrame({"movieId": range(N + 1), "tmdbId": [*range(100, 100 + N), None]}).to_csv(
        tmp_path / "links.csv", index=False)
    return tmp_path


@pytest.mark.parametrize("chunk_rows", [7, 10_000])
def test_likes_are_counted_and_low_ratings_ignored(folder, movies, chunk_rows):
    likes, first_seen = load_likes(folder, movies["movie_id"], chunk_rows)
    shared, totals, users = count_likes(likes, N)
    assert totals.tolist() == [10] * 11 + [0] and users == 20
    assert shared[0, 5] == 10 and shared[0, 6] == 0 and shared[0, 0] == 0
    assert first_seen[1] == 0 and first_seen[11] == 11  # includes the disliked movie


def test_ratings_change_the_ranking_and_unrated_movies_fall_back(folder, movies):
    # By content, everything is equally similar to everything.
    content = csr_matrix(np.ones((N, 1)))
    likes, _ = load_likes(folder, movies["movie_id"])
    shared, totals, users = count_likes(likes, N)
    ratings = build_similarity(shared, totals, shrink=1, neighbours=5)
    model = Recommender(movies, content, ratings)
    assert set(model.recommend(6, k=4)["title"]) == set("HIJK")
    assert set(model.recommend(3, k=5)["title"]) == set("ABCEF")
    assert model.recommend(11).equals(Recommender(movies, content).recommend(11))
    # Movies 0-5 have 5 relevant results out of 10; movies 6-10 have only 4, so are skipped.
    result = evaluate_taste(model, shared, totals, users, min_likes=10, min_shared=4)
    assert result["seeds"] == 6 and result["taste precision@10"] == pytest.approx(0.5)


def test_time_split_keeps_test_users_out_of_training():
    likes = pd.DataFrame({"user": range(1, 101), "position": 0, "timestamp": range(1, 101)})
    train, test = split_by_time(likes, likes.set_index("user")["timestamp"])
    assert len(train) and len(test)
    assert not set(train["user"]) & set(test["user"])
    assert train["timestamp"].max() < test["timestamp"].min()


def test_ratings_for_a_different_movie_list_are_rejected(tmp_path, movies):
    model = Recommender(movies, csr_matrix(np.ones((N, 1))), csr_matrix(np.eye(N)))
    model.save(tmp_path)
    model.save_ratings(tmp_path)
    assert Recommender.load(tmp_path).ratings is not None
    movies.iloc[::-1].to_parquet(tmp_path / "movies.parquet", index=False)
    with pytest.raises(ValueError, match="run it again"):
        Recommender.load(tmp_path)
