"""Build the model files from the raw CSVs: python train.py"""
from recommender import ARTIFACTS, ROOT, Recommender, build_matrix, load_movies


def main():
    movies = load_movies(ROOT / "tmdb_5000_movies.csv", ROOT / "tmdb_5000_credits.csv")
    model = Recommender(movies, build_matrix(movies["tags"]))
    model.save()
    print(f"Saved {len(movies)} movies, matrix {model.matrix.shape}, to {ARTIFACTS}")


if __name__ == "__main__":
    main()
