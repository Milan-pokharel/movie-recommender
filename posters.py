"""TMDB poster lookup that never breaks the page."""
import logging
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import requests

log = logging.getLogger(__name__)


@lru_cache(maxsize=5000)
def _lookup(movie_id, api_key):
    # Failures raise, and lru_cache does not store exceptions, so they are retried.
    response = requests.get(
        f"https://api.themoviedb.org/3/movie/{movie_id}",
        params={"api_key": api_key, "language": "en-US"},
        timeout=5,
    )
    response.raise_for_status()
    path = response.json().get("poster_path")
    return f"https://image.tmdb.org/t/p/w500{path}" if path else None


def fetch_poster(movie_id, api_key):
    """Return a poster URL, or None if there is no key, no poster, or an error."""
    if not api_key:
        return None
    try:
        return _lookup(int(movie_id), api_key)
    except (requests.RequestException, ValueError) as error:
        # Log the type only: the message contains the URL, including the key.
        log.warning("Poster lookup failed for %s: %s", movie_id, type(error).__name__)
        return None


def fetch_posters(movie_ids, api_key):
    with ThreadPoolExecutor(max_workers=5) as pool:
        return list(pool.map(lambda movie_id: fetch_poster(movie_id, api_key), movie_ids))
