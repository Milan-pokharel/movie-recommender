"""Offline benchmark: python evaluate.py [--movielens FOLDER]

Franchise: checks whether films from the same franchise retrieve each other. Franchises
are guessed from titles, which the model never sees. This is a proxy: it
rewards finding sequels and does not measure overall user taste.

Taste (optional): uses MovieLens ratings, split by time. The ratings model is
retrained on ratings before a cutoff and tested on users who only appeared
after it. For each movie, the relevant ones are the 20 most disproportionately
liked by the same test users.
"""
import argparse
import re
from collections import defaultdict

import numpy as np

from collaborative import build_similarity, count_likes, load_likes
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


def evaluate_taste(model, shared, totals, users, min_likes=20, min_shared=5):
    """Score against co-like counts from users the model has not learned from."""
    precision, co_liked = [], []
    for seed in np.flatnonzero(totals >= min_likes):
        both = shared[seed]
        # Lift: how much more often both are liked than chance would predict.
        lift = np.where(both >= min_shared, both * users / np.maximum(totals * totals[seed], 1), 0)
        relevant = {i for i in np.argsort(-lift)[:20] if lift[i] > 1}
        if len(relevant) < 5:
            continue
        found = model.recommend(seed, k=10).index
        precision.append(np.mean([i in relevant for i in found]))
        co_liked.append(both[found].mean() / totals[seed])
    return {
        "seeds": len(precision),
        "taste precision@10": float(np.mean(precision)),
        "co-liked@10": float(np.mean(co_liked)),
    }


def split_by_time(likes, first_seen, train_share=0.85):
    """Return (train, test) likes; test users all joined after the cutoff.

    Half of the later users were used to tune the weights. They are left out.
    """
    cutoff = first_seen.quantile(train_share, interpolation="lower")
    joined_later = likes["user"].map(first_seen) > cutoff
    used_for_tuning = (likes["user"].astype("int64") * 2654435761 % 2**32) // 7 % 2 == 0
    return likes[likes["timestamp"] <= cutoff], likes[joined_later & ~used_for_tuning]


def report(name, results):
    print(name)
    for metric, value in results.items():
        print(f"  {metric:20s} {value:.3f}" if isinstance(value, float) else f"  {metric:20s} {value}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--movielens", help="ml-32m folder containing ratings.csv and links.csv")
    args = parser.parse_args()

    model = Recommender.load()
    content = Recommender.load(with_ratings=False)
    if not args.movielens:
        report("Content only", evaluate(content))
        report("Current model", evaluate(model))
    else:
        likes, first_seen = load_likes(args.movielens, model.movies["movie_id"])
        train, test = split_by_time(likes, first_seen)
        truth = count_likes(test, len(model.movies))
        shared, totals, _ = count_likes(train, len(model.movies))
        # Never score the shipped file here: it has learned from the test users.
        hybrid = Recommender(content.movies, content.matrix, build_similarity(shared, totals))
        report("Content only", evaluate(content) | evaluate_taste(content, *truth))
        report("Hybrid (trained before the cutoff)", evaluate(hybrid) | evaluate_taste(hybrid, *truth))
