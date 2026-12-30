from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import requests
from streamlit.testing.v1 import AppTest

import posters
from recommender import Recommender

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture(autouse=True)
def clear_poster_cache():
    posters._lookup.cache_clear()


def run_app(index, key="test-key", **mock):
    with patch("posters.requests.get", **mock) as get:
        app = AppTest.from_file(APP, default_timeout=60)
        app.secrets["TMDB_API_KEY"] = key
        app.run()
        app.selectbox[0].set_value(index)
        app.button[0].click().run()
    assert not app.exception
    model = Recommender.load()
    expected = [model.label(i) for i in model.recommend(index).index]
    assert [t.value for t in app.text] == expected
    return app, get


def test_last_movie_works():
    run_app(len(Recommender.load().movies) - 1, return_value=Mock(json=lambda: {"poster_path": "/a.jpg"}))


def test_network_failure_keeps_the_page_up():
    app, _ = run_app(0, side_effect=requests.ConnectionError("offline"))
    assert [c.value for c in app.caption] == ["No poster available"] * 5 + [app.caption[-1].value]


def test_missing_key_makes_no_requests():
    app, get = run_app(0, key="")
    assert app.info and not get.called


def test_poster_url_and_timeout():
    with patch("posters.requests.get", return_value=Mock(json=lambda: {"poster_path": "/a.jpg"})) as get:
        assert posters.fetch_poster(1, "k") == "https://image.tmdb.org/t/p/w500/a.jpg"
        posters.fetch_poster(1, "k")
    assert get.call_count == 1 and get.call_args.kwargs["timeout"]


def test_failures_are_retried_and_do_not_log_the_key(caplog):
    with patch("posters.requests.get", side_effect=requests.ConnectionError("api_key=SECRET")) as get:
        assert posters.fetch_poster(1, "SECRET") is None
        assert posters.fetch_poster(1, "SECRET") is None
    assert get.call_count == 2 and "SECRET" not in caplog.text
