import os

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from posters import fetch_posters
from recommender import Recommender


@st.cache_resource
def load_model():
    return Recommender.load()


def tmdb_api_key():
    try:
        return st.secrets.get("TMDB_API_KEY") or os.environ.get("TMDB_API_KEY")
    except StreamlitSecretNotFoundError:
        return os.environ.get("TMDB_API_KEY")


st.header("Movie Recommender System")

model = load_model()
selected = st.selectbox("Select a movie", range(len(model.movies)), format_func=model.label)

if st.button("Show Recommendation"):
    api_key = tmdb_api_key()
    if not api_key:
        st.info("Posters are off: set TMDB_API_KEY to show them (see readme).")

    results = model.recommend(selected, k=5)
    posters = fetch_posters(results["movie_id"], api_key)
    for col, position, poster in zip(st.columns(5), results.index, posters):
        with col:
            st.text(model.label(position))
            if poster:
                st.image(poster)
            else:
                st.caption("No poster available")

st.caption("Uses TMDB movie data and posters, and MovieLens ratings. Not endorsed by TMDB or GroupLens.")
