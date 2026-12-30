"""Offline benchmark: python evaluate.py

Checks whether films from the same franchise retrieve each other. Franchises
are guessed from titles, which the model never sees. This is a proxy: it
rewards finding sequels and does not measure overall user taste.
"""
import re
from collections import defaultdict

import numpy as np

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


if __name__ == "__main__":
    for name, value in evaluate(Recommender.load()).items():
        print(f"{name:10s} {value:.3f}" if isinstance(value, float) else f"{name:10s} {value}")
