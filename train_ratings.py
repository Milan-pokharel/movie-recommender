"""Build artifacts/ratings_similarity.npz: python train_ratings.py MOVIELENS_FOLDER

Run train.py first. Download ml-32m from https://grouplens.org/datasets/movielens/
"""
import argparse

from collaborative import build_similarity, count_likes, load_likes
from recommender import ARTIFACTS, Recommender


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("movielens", help="folder containing ratings.csv and links.csv")
    folder = parser.parse_args().movielens

    model = Recommender.load(with_ratings=False)
    likes, _ = load_likes(folder, model.movies["movie_id"])
    shared, totals, users = count_likes(likes, len(model.movies))
    model.ratings = build_similarity(shared, totals)
    model.save_ratings()
    print(f"Learned from {len(likes):,} likes by {users:,} users. Saved to {ARTIFACTS}")


if __name__ == "__main__":
    main()
