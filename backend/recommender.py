"""
recommender.py
Mood-Based Movie Recommendation System with Social Context
Uses: TF-IDF, Naive Bayes (sentiment), Cosine Similarity, Social Scoring
"""

import pandas as pd
import numpy as np
import ast, re, warnings
warnings.filterwarnings("ignore")

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler


# ─── Mood → Genre Mapping ─────────────────────────────────────────────────────
MOOD_GENRE_MAP = {
    "happy":     ["Comedy", "Animation", "Family", "Music", "Romance"],
    "sad":       ["Drama", "Romance", "Music"],
    "excited":   ["Action", "Adventure", "Science Fiction", "Thriller"],
    "scared":    ["Horror", "Thriller", "Mystery"],
    "romantic":  ["Romance", "Drama"],
    "bored":     ["Adventure", "Action", "Science Fiction", "Fantasy"],
    "relaxed":   ["Documentary", "Family", "Animation", "Comedy"],
    "thoughtful":["Drama", "Science Fiction", "Mystery", "History"],
    "angry":     ["Action", "Thriller", "Crime"],
    "anxious":   ["Comedy", "Animation", "Family"],
}

# Social context multipliers for group size / occasion
SOCIAL_CONTEXT = {
    "alone":         {"min_rating": 0.0, "popularity_weight": 0.1},
    "date":          {"min_rating": 7.0, "popularity_weight": 0.2},
    "friends":       {"min_rating": 6.5, "popularity_weight": 0.4},
    "family":        {"min_rating": 6.0, "popularity_weight": 0.3},
    "colleagues":    {"min_rating": 7.0, "popularity_weight": 0.2},
}


# ─── Helpers ──────────────────────────────────────────────────────────────────
def _safe_parse(val):
    """Parse a JSON-like list field to a plain string of names."""
    try:
        items = ast.literal_eval(val)
        if isinstance(items, list):
            return " ".join(
                d.get("name", "") if isinstance(d, dict) else str(d)
                for d in items
            )
    except Exception:
        pass
    return str(val) if pd.notna(val) else ""


def _clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# ─── Main Class ───────────────────────────────────────────────────────────────
class MoodMovieRecommender:
    """
    Mood-Based Movie Recommendation System with Social Context Awareness.

    Pipeline:
    1. Sentiment Classifier (Naive Bayes on TF-IDF) trained on 5k reviews
       → labels each movie's review as positive/negative
    2. Content features (genre + keywords + cast + director) → TF-IDF + Cosine Sim
    3. Mood → genre filter
    4. Social context → popularity boost + rating threshold
    5. Final hybrid score = content_sim + sentiment_bonus + social_score
    """

    def __init__(self, movies_path: str, sentiment_path: str):
        print("[1/4] Loading datasets …")
        self.raw_movies = pd.read_csv(movies_path)
        self.sentiment_df = pd.read_csv(sentiment_path)

        print("[2/4] Training sentiment classifier …")
        self._train_sentiment_model()

        print("[3/4] Preprocessing movies …")
        self._preprocess_movies()

        print("[4/4] Building content model …")
        self._build_content_model()
        print("      Ready!\n")

    # ── Sentiment Model ────────────────────────────────────────────────────────
    def _train_sentiment_model(self):
        df = self.sentiment_df.dropna()
        X, y = df["review"], df["label"]
        self.sentiment_pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=10000,
                                      stop_words="english")),
            ("nb",    MultinomialNB(alpha=0.5)),
        ])
        self.sentiment_pipeline.fit(X, y)

    def _predict_sentiment(self, text: str) -> float:
        """Return probability of positive sentiment [0,1]."""
        if not text or str(text).strip() == "":
            return 0.5
        prob = self.sentiment_pipeline.predict_proba([str(text)])[0]
        return float(prob[1])  # P(positive)

    # ── Movie Preprocessing ────────────────────────────────────────────────────
    def _preprocess_movies(self):
        df = self.raw_movies.copy()

        # Parse JSON fields
        df["genres_str"]   = df["genres"].apply(_safe_parse)
        df["keywords_str"] = df["keywords"].apply(_safe_parse)
        df["cast_str"]     = df["cast"].apply(
            lambda v: " ".join(_safe_parse(v).split()[:6])  # top 6 cast
        )
        df["director_str"] = df["director"].fillna("").astype(str)

        # Combined content feature
        df["content"] = (
            df["genres_str"]   + " " +
            df["keywords_str"] + " " +
            df["cast_str"]     + " " +
            df["director_str"] + " " +
            df["overview"].fillna("").astype(str)
        ).apply(_clean_text)

        # Numeric fields
        df["vote_average"] = pd.to_numeric(df["vote_average"], errors="coerce").fillna(0)
        df["vote_count"]   = pd.to_numeric(df["vote_count"],   errors="coerce").fillna(0)
        df["popularity"]   = pd.to_numeric(df["popularity"],   errors="coerce").fillna(0)

        # Sentiment score per movie
        # NOTE: the 'review' column in this dataset only contains 3 generic
        # placeholder phrases repeated across all movies ("Good movie overall.",
        # "Decent but could be better.", "A must-watch!"), so it carries almost
        # no signal for the classifier. The 'overview' (synopsis) field has
        # ~4,800 unique, richly-worded texts per movie, so we run the sentiment
        # classifier on that instead to get meaningfully varying scores.
        df["sentiment_score"] = df["overview"].fillna("").apply(self._predict_sentiment)

        # Normalised social score = weighted (popularity + vote_count)
        scaler = MinMaxScaler()
        df[["pop_norm", "vc_norm"]] = scaler.fit_transform(
            df[["popularity", "vote_count"]]
        )
        df["social_raw"] = 0.6 * df["pop_norm"] + 0.4 * df["vc_norm"]

        # Drop duplicates & empty content
        df = df.dropna(subset=["title"]).drop_duplicates(subset=["title"])
        df = df[df["content"].str.len() > 10].reset_index(drop=True)
        self.movies = df

    # ── Content Model ──────────────────────────────────────────────────────────
    def _build_content_model(self):
        self.tfidf = TfidfVectorizer(max_features=15000, stop_words="english",
                                     ngram_range=(1, 2))
        self.tfidf_matrix = self.tfidf.fit_transform(self.movies["content"])

    def _get_content_sim(self, mood: str) -> np.ndarray:
        """Build a pseudo-query vector from the mood's genres and return cosine sims."""
        genres = MOOD_GENRE_MAP.get(mood.lower(), [])
        query  = _clean_text(" ".join(genres) + " " + " ".join(genres))  # repeat for weight
        q_vec  = self.tfidf.transform([query])
        return cosine_similarity(q_vec, self.tfidf_matrix).flatten()

    # ── Public API ─────────────────────────────────────────────────────────────
    def recommend(self,
                  mood: str,
                  social_context: str = "alone",
                  top_n: int = 10,
                  min_votes: int = 100) -> pd.DataFrame:
        """
        Recommend movies based on mood and social context.

        Parameters
        ----------
        mood           : one of MOOD_GENRE_MAP keys
        social_context : one of SOCIAL_CONTEXT keys
        top_n          : number of results
        min_votes      : minimum vote_count filter
        """
        mood   = mood.lower().strip()
        social = social_context.lower().strip()

        if mood not in MOOD_GENRE_MAP:
            raise ValueError(f"Unknown mood '{mood}'. Choose from: {list(MOOD_GENRE_MAP)}")
        if social not in SOCIAL_CONTEXT:
            raise ValueError(f"Unknown social context '{social}'. Choose from: {list(SOCIAL_CONTEXT)}")

        ctx = SOCIAL_CONTEXT[social]
        df  = self.movies.copy()

        # ── Step 1: Hard filters ──
        df = df[df["vote_count"]   >= min_votes]
        df = df[df["vote_average"] >= ctx["min_rating"]]

        # ── Step 2: Mood → genre soft filter ──
        target_genres = [g.lower() for g in MOOD_GENRE_MAP[mood]]
        df["genre_match"] = df["genres_str"].str.lower().apply(
            lambda g: sum(1 for tg in target_genres if tg in g)
        )
        # Keep movies that match at least 1 genre (soft, not hard exclusion)
        genre_filtered = df[df["genre_match"] > 0].copy()
        if len(genre_filtered) < top_n:
            genre_filtered = df.copy()  # fallback: relax genre filter

        # ── Step 3: Content similarity ──
        indices = genre_filtered.index.tolist()
        content_sims = self._get_content_sim(mood)
        genre_filtered["content_sim"] = content_sims[indices]

        # ── Step 4: Sentiment bonus ──
        genre_filtered["sentiment_bonus"] = genre_filtered["sentiment_score"]

        # ── Step 5: Social score ──
        pw = ctx["popularity_weight"]
        genre_filtered["social_score"] = genre_filtered["social_raw"] * pw

        # ── Step 6: Hybrid final score ──
        # Normalise content_sim and sentiment_bonus
        scaler = MinMaxScaler()
        cols = ["content_sim", "sentiment_bonus", "social_score"]
        normed = scaler.fit_transform(genre_filtered[cols].values)
        # Weights: content 40%, sentiment 30%, social 30%
        genre_filtered["final_score"] = (
            0.40 * normed[:, 0] +
            0.30 * normed[:, 1] +
            0.30 * normed[:, 2]
        )

        result = genre_filtered.nlargest(top_n, "final_score")[
            ["title", "genres_str", "director_str",
             "vote_average", "sentiment_score", "final_score"]
        ].copy()
        result.columns = ["Title", "Genres", "Director",
                          "Rating", "Sentiment(+ve)", "Score"]
        result["Sentiment(+ve)"] = result["Sentiment(+ve)"].round(3)
        result["Score"]          = result["Score"].round(4)
        result["Rating"]         = result["Rating"].round(1)
        return result.reset_index(drop=True)

    def list_moods(self):
        return list(MOOD_GENRE_MAP.keys())

    def list_social_contexts(self):
        return list(SOCIAL_CONTEXT.keys())
