import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from evaluate import evaluate, franchise_key
from recommender import Recommender, clean_text


@pytest.fixture(scope="module")
def model():
    return Recommender.load()


def position(model, label):
    return [model.label(i) for i in range(len(model.movies))].index(label)


def test_gaps_in_the_index_do_not_shift_results():
    # Labels 0, 2, 3: what is left after a dropped row. This was the original bug.
    movies = pd.DataFrame({"title": ["A", "B", "B2"], "year": [2000] * 3}, index=[0, 2, 3])
    model = Recommender(movies, csr_matrix([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]))
    assert model.recommend(1, k=1)["title"].tolist() == ["B2"]
    assert model.recommend(2, k=1)["title"].tolist() == ["B"]


def test_mismatched_files_are_rejected():
    with pytest.raises(ValueError):
        Recommender(pd.DataFrame({"title": ["A"]}), csr_matrix([[1.0], [1.0]]))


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


def test_movies_and_labels_are_unique(model):
    assert model.movies["movie_id"].is_unique
    labels = [model.label(i) for i in range(len(model.movies))]
    assert len(set(labels)) == len(labels)


def test_franchise_key():
    assert franchise_key("Iron Man 3") == franchise_key("Iron Man")


def test_benchmark_does_not_regress(model):
    assert evaluate(model)["hit@5"] >= 0.90
