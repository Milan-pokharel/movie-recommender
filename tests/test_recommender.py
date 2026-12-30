import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from evaluate import evaluate, evaluate_taste, franchise_key
from recommender import Recommender, clean_text


def make_movies(titles, index=None, votes=None, ratings=None):
    n = len(titles)
    return pd.DataFrame(
        {
            "movie_id": range(100, 100 + n),
            "title": titles,
            "year": [2000] * n,
            "vote_count": votes or [100] * n,
            "vote_average": ratings or [6.0] * n,
        },
        index=index,
    )


@pytest.fixture(scope="module")
def model():
    return Recommender.load()


def position(model, label):
    return [model.label(i) for i in range(len(model.movies))].index(label)


def test_gaps_in_the_index_do_not_shift_results():
    # Labels 0, 2, 3: what is left after a dropped row. This was the original bug.
    movies = make_movies(["A", "B", "B2"], index=[0, 2, 3])
    model = Recommender(movies, csr_matrix([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]))
    assert model.recommend(1, k=1)["title"].tolist() == ["B2"]
    assert model.recommend(2, k=1)["title"].tolist() == ["B"]


def test_mismatched_files_are_rejected():
    with pytest.raises(ValueError):
        Recommender(make_movies(["A"]), csr_matrix([[1.0], [1.0]]))


@pytest.mark.parametrize("bad", [-1, 10**6])
def test_unknown_position_is_rejected(model, bad):
    with pytest.raises(IndexError):
        model.recommend(bad)


def test_stopwords_removed_before_stemming():
    assert clean_text("This was because of the running dogs.") == "run dog"


@pytest.mark.parametrize(
    "movie, expected",
    [
        ("The Godfather (1972)", "The Godfather: Part II"),
        ("Rocky (1976)", "Rocky Balboa"),
        ("Mad Max (1979)", "Mad Max 2: The Road Warrior"),
    ],
)
def test_sequels_are_recommended(model, movie, expected):
    assert expected in model.recommend(position(model, movie))["title"].tolist()


def test_every_movie_gets_five_others(model):
    for i in range(len(model.movies)):
        result = model.recommend(i)
        assert len(result) == 5 and i not in result.index


def test_quality_breaks_ties_but_does_not_beat_content():
    movies = make_movies(
        ["Seed", "Obscure", "Loved", "Famous but unrelated"],
        votes=[100, 2, 5000, 90000],
        ratings=[6.0, 6.0, 8.0, 9.0],
    )
    model = Recommender(movies, csr_matrix([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))
    assert model.recommend(0, k=3)["title"].tolist() == ["Loved", "Obscure", "Famous but unrelated"]


def test_taste_benchmark_on_known_answer(tmp_path):
    # Movies 0-5 are all liked by users 1-10; movies 6-11 by users 11-20.
    rows = [(u, g * 6 + i, 5.0) for g in (0, 1) for u in range(1 + 10 * g, 11 + 10 * g) for i in range(6)]
    pd.DataFrame(rows, columns=["userId", "movieId", "rating"]).to_csv(tmp_path / "ratings.csv", index=False)
    pd.DataFrame({"movieId": range(12), "tmdbId": range(100, 112)}).to_csv(tmp_path / "links.csv", index=False)
    matrix = csr_matrix([[1.0, 0.0]] * 6 + [[0.0, 1.0]] * 6)
    result = evaluate_taste(Recommender(make_movies(list("ABCDEFGHIJKL")), matrix), tmp_path)
    # Ten results, of which exactly the five others in the group are relevant.
    assert result["seeds"] == 12
    assert result["taste precision@10"] == pytest.approx(0.5)


def test_movies_and_labels_are_unique(model):
    assert model.movies["movie_id"].is_unique
    labels = [model.label(i) for i in range(len(model.movies))]
    assert len(set(labels)) == len(labels)


def test_franchise_key():
    assert franchise_key("Iron Man 3") == franchise_key("Iron Man")


def test_benchmark_does_not_regress(model):
    assert evaluate(model)["hit@5"] >= 0.90
