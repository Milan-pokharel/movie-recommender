"""Offline benchmark: python evaluate.py [--movielens FOLDER]

Franchise: checks whether films from the same franchise retrieve each other. Franchises
are guessed from titles, which the model never sees. This is a proxy: it
rewards finding sequels and does not measure overall user taste.

Taste (optional): uses MovieLens ratings. For each movie, the relevant ones are
the 20 most disproportionately liked by the same users. Download
ml-latest-small from https://grouplens.org/datasets/movielens/ and pass its folder.
"""
import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from recommender import Recommender


def franchise_key(title):
    title = re.split(r":| - ", title.lower())[0]
    title = re.sub(r"\b(part|vol\.?|chapter|episode)\b.*$", "", title).strip()
    title = re.sub(r"\s+([0-9]{1,2}|ii|iii|iv|v|vi|vii|viii)$", "", title)
    return re.sub(r"[^a-z0-9 ]", "", title).strip()


def franchise_queries(titles):
    groups = defaultdict(list)
    for position, title in enumerate(titles):
        groups[franchise_key(title)].append(position)
    return [
        (position, set(group) - {position})
        for key, group in groups.items()
        if len(group) > 1 and len(key) > 2
        for position in group
    ]


def evaluate(model):
    hits, recalls, ranks = [], [], []
    queries = franchise_queries(model.movies["title"])
    for position, relevant in queries:
        found = [i in relevant for i in model.recommend(position, k=10).index]
        hits.append(any(found[:5]))
        recalls.append(sum(found) / min(10, len(relevant)))
        ranks.append(1 / (found.index(True) + 1) if True in found else 0)
    return {
        "queries": len(queries),
        "hit@5": float(np.mean(hits)),
        "recall@10": float(np.mean(recalls)),
        "mrr@10": float(np.mean(ranks)),
    }


def evaluate_taste(model, folder, min_likes=10, min_shared=4):
    folder = Path(folder)
    ratings = pd.read_csv(folder / "ratings.csv").merge(pd.read_csv(folder / "links.csv"), on="movieId")
    position = {movie_id: i for i, movie_id in enumerate(model.movies["movie_id"])}
    ratings["position"] = ratings["tmdbId"].map(position)
    likes = ratings[(ratings["rating"] >= 4) & ratings["position"].notna()]

    liked = np.zeros((likes["userId"].max() + 1, len(model.movies)), dtype="float32")
    liked[likes["userId"], likes["position"].astype(int)] = 1
    totals = liked.sum(axis=0)
    users = liked.any(axis=1).sum()

    precision, co_liked = [], []
    for seed in np.flatnonzero(totals >= min_likes):
        shared = liked[:, seed] @ liked
        shared[seed] = 0
        # Lift: how much more often both are liked than chance would predict.
        lift = np.where(shared >= min_shared, shared * users / np.maximum(totals * totals[seed], 1), 0)
        relevant = {i for i in np.argsort(-lift)[:20] if lift[i] > 1}
        if len(relevant) < 5:
            continue
        found = model.recommend(seed, k=10).index
        precision.append(np.mean([i in relevant for i in found]))
        co_liked.append(shared[found].mean() / totals[seed])
    return {
        "seeds": len(precision),
        "taste precision@10": float(np.mean(precision)),
        "co-liked@10": float(np.mean(co_liked)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--movielens", help="folder containing ratings.csv and links.csv")
    args = parser.parse_args()

    model = Recommender.load()
    results = evaluate(model)
    if args.movielens:
        results |= evaluate_taste(model, args.movielens)
    for name, value in results.items():
        print(f"{name:20s} {value:.3f}" if isinstance(value, float) else f"{name:20s} {value}")
