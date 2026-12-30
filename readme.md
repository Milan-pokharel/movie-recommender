1.Movie Recommendation System (Hybrid: content + user ratings)
-->This started as a content-based movie recommendation system and now also learns from user ratings (see section 11). It is built using the TMDB 5000 Movies Dataset.The goal of the project is to recommend movies similar to a selected movie based on their content (overview, genres, keywords, cast, etc.).



2.Project Overview:
This system recommends movies using text similarity.
I used two techniques:

(a). Bag of Words (CountVectorizer)
-First approach
-Creates a word count matrix
-Works but gives less accurate results
-Sometimes recommends unrelated movies because it focuses only on word frequency

(b).TF-IDF Vectorizer
-Improved approach
-Gives more meaningful similarity scores
-Focuses on important words instead of common words
-Produces much better recommendations
-Our Final system uses TF-IDF, combined with MovieLens ratings



3.Dataset
I used the TMDB 5000 Movies Dataset. I Cleaned and preprocessed data,Extracted important features,Combined them into a single "tags" column,Converted tags into numerical vectors and finally Calculated similarity scores using cosine similarity



4.Recommendation Logic
-User selects a movie
-System finds its index in the movie matrix
-Computes similarity scores with all other movies
-Sorts movies based on similarity
-Returns top recommendations
-For each recommended movie, poster images are fetched using the TMDB API



5.Frontend (Streamlit)
-I built a simple interface using Streamlit:
-User chooses a movie from a dropdown
-Presses “Show Recommendation”
-App displays 5 recommended movies
-Each movie is shown with its poster image
-Posters are fetched through TMDB API using the movie ID
-This makes the output visually appealing and user-friendly.



6.Technologies Used
-Python
-Pandas
-NumPy
-NLTK (for text cleaning)
-Scikit-learn (CountVectorizer, TfidfVectorizer, cosine_similarity)
-Streamlit (web interface)
-TMDB API (movie posters)
-Pickle (saving the model and data)



7.Features
Content-based filtering
TF-IDF similarity
Clean preprocessing
TMDB poster display
Interactive Streamlit UI
Accurate and visually appealing recommendations



8.Future Improvements
-Add movie embeddings for more accurate similarity
-Include genres, cast weightage, director score
-Add search option for movies not in dataset



9.How to Run
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Posters need a free TMDB API key. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and add your key, or set the `TMDB_API_KEY` environment variable. Without a key the app still works, but shows no posters.



10.Project Structure
-app.py: Streamlit interface
-recommender.py: data preparation and recommendation logic
-collaborative.py: learns which movies are liked by the same people
-posters.py: TMDB poster lookup
-train.py: rebuilds the files in artifacts/ from the CSVs
-train_ratings.py: rebuilds the ratings model from MovieLens (run after train.py)
-evaluate.py: offline benchmark
-tests/: run with `pip install -r requirements-dev.txt` and then `pytest`
-main.ipynb: original exploration (the app no longer uses its output files)



11.Hybrid Model and Evaluation
Each candidate movie is scored on three things:
-Content: TF-IDF similarity of overview, genres, keywords, cast and director
-Ratings: how often the same people liked both movies, corrected for popularity (11 million likes from MovieLens 32M)
-Quality: a small bonus for rating and vote count

Movies without enough ratings fall back to content.

| Version | Franchise hit@5 | Taste precision@10 | Co-liked@10 |
|---|---|---|---|
| Content only | 0.920 | 0.082 | 0.161 |
| Hybrid | 0.901 | 0.185 | 0.202 |

-Franchise (425 queries): do films from the same franchise recommend each other? Groups are guessed from titles, which the model does not see. It favours sequels.
-Taste (2,309 movies): of 10 recommendations, how many are among the 20 movies most disproportionately liked by the same users?
-Co-liked: the average share of a movie's fans who also liked each recommendation. It favours popular movies.

For this table, the ratings model was trained only on ratings before October 2018 and tested on about 15,000 users who joined later. Weights were tuned on a separate group of later users. The model in artifacts/ is trained on all ratings and scores 0.904 on the franchise test.

To reproduce, download ml-32m from https://grouplens.org/datasets/movielens/ and run:
```
python train_ratings.py path/to/ml-32m
python evaluate.py --movielens path/to/ml-32m
```

Tried and not used: sentence embeddings (all-MiniLM-L6-v2 and bge-small-en-v1.5, small gain for a heavy dependency), a separate cast weight, a variety step (no consistent gain), and ratings alone (best taste score, but franchise hit@5 fell to 0.73).



12.Data Licence
artifacts/ratings_similarity.npz is derived from MovieLens and is for research use only, not commercial use. See artifacts/LICENSE-MOVIELENS.md. This product uses the TMDB API but is not endorsed or certified by TMDB.
