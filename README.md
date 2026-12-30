# Movie Recommender System

A Streamlit app that suggests five movies similar to one you pick. It combines what a movie is about (TMDB metadata) with what the same people tend to like (MovieLens ratings), and covers 4,800 movies.

![The app showing five recommendations for Inception](docs/screenshot.png)

## How it works

```mermaid
flowchart LR
    A[TMDB 5000 metadata] --> B[Content similarity]
    C[MovieLens 32M ratings] --> D[Ratings similarity]
    A --> E[Rating and vote count]
    B --> F[Combined score]
    D --> F
    E --> F
    F --> G[Top 5 movies]
```

| Signal | Method |
|---|---|
| **Content** | TF-IDF on the overview, genres, keywords, top three cast members and director, compared with cosine similarity |
| **Ratings** | How often the same people liked both movies (4 stars or more), corrected for popularity |
| **Quality** | A small bonus for well-rated, widely seen movies |

Movies with too few ratings rely on the content and quality signals.

## Results

| Model | Taste precision@10 | Co-liked@10 | Franchise hit@5 |
|---|---|---|---|
| Content only (with quality bonus) | 0.082 | 0.161 | **0.920** |
| Hybrid | **0.185** | **0.202** | 0.901 |

- **Taste precision@10:** the share of 10 recommendations that are among the 20 movies most distinctively liked by the same users (2,309 movies tested).
- **Co-liked@10:** the average share of a movie's fans who also liked each recommendation. This favours popular movies.
- **Franchise hit@5:** how often a film from the same franchise appears in the top five (425 queries). Franchises are guessed from titles, which the model does not use.

The hybrid matches user taste better, at the cost of finding slightly fewer sequels.

For this comparison, the ratings model was trained on ratings from before October 2018 and tested on about 15,000 users who joined later. Weights were tuned on a separate group of users. The model included in this repository is trained on all the ratings.

### Alternatives tested

| Approach | Outcome |
|---|---|
| Sentence embeddings (MiniLM, BGE-small) | Small gain that did not justify adding PyTorch |
| Ratings only | Best taste score (0.203), but franchise hit@5 fell to 0.734 |
| Separate cast weight, variety re-ranking | No consistent gain |

## Getting started

Requires Python 3.12. The trained model files are included, so no training is needed.

```bash
git clone https://github.com/Milan-pokharel/movie-recommendation-system-content-based-.git movie-recommender
cd movie-recommender
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

### Posters (optional)

Posters need a free [TMDB API key](https://www.themoviedb.org/settings/api). Without one, the app still works but shows no images.

```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```

Then add your key to `.streamlit/secrets.toml`, which git ignores. You can also set the `TMDB_API_KEY` environment variable instead.

## Development

Run the tests:

```bash
pip install -r requirements-dev.txt
pytest
```

Rebuild the models and reproduce the results, after downloading [MovieLens 32M](https://grouplens.org/datasets/movielens/32m/):

```bash
python train.py
python train_ratings.py path/to/ml-32m
python evaluate.py --movielens path/to/ml-32m
```

### Project structure

```
├── app.py                 Streamlit interface
├── recommender.py         Data preparation, scoring and ranking
├── collaborative.py       Ratings similarity from MovieLens
├── posters.py             TMDB poster lookup
├── train.py               Builds the content model
├── train_ratings.py       Builds the ratings model
├── evaluate.py            Benchmarks
├── artifacts/             Trained model files used by the app
├── tests/                 Automated tests
├── main.ipynb             Original exploration (Bag of Words vs TF-IDF)
└── tmdb_5000_*.csv        Source data
```

The notebook and the `.pkl` and `.npz` files in the main folder come from the first version of the project. The app no longer uses them.

## Limitations

- The catalogue is fixed and ends in 2017, so newer movies are missing.
- Recommendations are based on one selected movie, not on a user's history.
- The benchmarks are offline proxies. The app has not been tested with real users.

## Possible next steps

- Explain why each movie was recommended
- Search by description instead of title
- Personal recommendations from several liked movies

## Licence

The code is released under the [MIT License](LICENSE). The data, and model files built from it, are not covered by it and keep their own terms:

- **TMDB:** this product uses the TMDB API but is not endorsed or certified by TMDB. Movie metadata comes from the TMDB 5000 Movie Dataset.
- **MovieLens:** `artifacts/ratings_similarity.npz` is derived from MovieLens 32M and is for **research use only, not commercial use**. See [the licence notice](artifacts/LICENSE-MOVIELENS.md).

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. *ACM Transactions on Interactive Intelligent Systems* 5, 4: 19:1–19:19. https://doi.org/10.1145/2827872
