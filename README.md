# Cinéhumeur — Mood-Based Movie Recommendation System with Social Context
### AI Mini Project — Python (AI backend) + HTML/CSS/JS (UI)

Recommends movies based on the **user's current mood** and **who they're watching with**, backed by a real 4,803-movie TMDB dataset and a Naive Bayes sentiment model, with a polished UI inspired by editorial film journals.

---

## Project Structure

```
mood_movie_recommender/
├── backend/                    # AI recommendation engine (Python)
│   ├── recommender.py          # Core AI pipeline (sentiment + content + social scoring)
│   ├── main.py                 # CLI entry point (demo + interactive mode)
│   ├── requirements.txt        # Dependencies
│   └── output_screenshot.txt   # Sample CLI output
├── frontend/                   # UI (HTML/CSS/JS, no frameworks)
│   └── index.html              # Cinéhumeur interface — self-contained, just open in browser
└── README.md                   # This file
```

---

## Datasets Used

| File | Description |
|------|-------------|
| `movies_updated.csv` | 4,803 TMDB movies — genres, cast, director, keywords, ratings, reviews |
| `sentiment_reviews_5k.csv` | 5,000 labeled movie reviews (0=negative, 1=positive) for sentiment training |

---

## Running the Backend (AI Engine)

```bash
cd backend
pip install -r requirements.txt
python main.py                  # Demo mode — 5 mood/context combinations
python main.py --interactive    # Type your own mood and social context
```

## Running the Frontend (UI)

The frontend is a **self-contained HTML file** — no build step, no npm, no server needed.

```bash
# Just open it directly in any browser
open frontend/index.html          # macOS
start frontend/index.html         # Windows
xdg-open frontend/index.html      # Linux
```

Or double-click `index.html` in your file explorer.

**How to use it:**
1. Pick a mood (Joyful, Melancholy, Romantic, Tense, Whimsical, Reflective)
2. Pick who you're watching with (Solo, Date, Friends, Family)
3. Curated movie recommendations appear instantly
4. Switch to the **Friends** tab to see what your circle is watching and a mood map of your friend group

Built with **vanilla HTML, CSS, and JavaScript** — no React, no build tools, no external frameworks. Pure client-side logic with a small in-memory movie dataset per mood, demonstrating the same mood → recommendation flow as the Python backend in a polished, presentable interface.

---

## Supported Moods & Social Contexts

**Moods:** Joyful, Melancholy, Romantic, Tense, Whimsical, Reflective (backend also supports: sad, excited, scared, bored, angry, anxious)

**Social Contexts:** Solo night in, Date night, With friends, Family evening

---

## How the AI Pipeline Works (Backend)

```
User Input (Mood + Social Context)
        │
        ▼
[1] Mood → Genre Mapping
        │
        ▼
[2] Genre + Social Rating Filter
        │
        ▼
[3] TF-IDF Content Similarity (Cosine Similarity)
        │
        ▼
[4] Sentiment Classifier (Naive Bayes, trained on 5k reviews)
        │
        ▼
[5] Social Popularity Score (normalized popularity × vote_count)
        │
        ▼
[6] Hybrid Score = 40% content + 30% sentiment + 30% social
        │
        ▼
    Top-N Recommendations
```

---

## AI Concepts Used

| Concept | Where Used |
|---------|-----------|
| TF-IDF Vectorization | Movie content features + sentiment features |
| Cosine Similarity | Mood-to-movie content matching |
| Naive Bayes Classifier | Sentiment analysis on movie reviews |
| Hybrid Scoring | Combining content, sentiment, social signals |
| MinMaxScaler | Normalizing scores before combining |
| NLP Preprocessing | Text cleaning, stop-word removal, n-grams |
| Social Context Modeling | Rating thresholds + popularity weighting by audience |
| Client-side rule engine | Frontend mood → movie mapping mirrors backend logic for live demo |

---

## A Data Quality Fix Worth Knowing (good viva talking point!)

The `movies_updated.csv` dataset's `review` column turned out to contain only **3 generic placeholder phrases** repeated across all 4,803 movies ("Good movie overall.", "Decent but could be better.", "A must-watch!") — not real per-movie reviews. Running the sentiment classifier on that column produced nearly identical scores for every movie (~0.508), which would defeat the purpose of a sentiment feature.

**Fix applied:** the sentiment classifier is instead run on the `overview` (plot synopsis) column, which has ~4,800 unique, richly-worded texts — one real, distinct piece of text per movie. This makes the sentiment scores actually vary meaningfully across movies, as you can see in `output_screenshot.txt`.

This is a great thing to mention if your teacher asks about your process — it shows you inspected your data rather than blindly trusting it, which is exactly the kind of judgment a real ML pipeline needs.

## Screenshots

See the `screenshots/` folder for working output:
- `Screenshot_1_Joyful_Mood_With_Friends.jpeg` — Discover page, Joyful mood + With Friends context
- `Screenshot_2_Melancholy_Mood_Solo.jpeg` — Discover page, Melancholy mood + Solo night in context
- `backend/output_screenshot.txt` — CLI output of the Python AI backend running on the real datasets

## Notes for the Demo / Viva

- Run `python main.py` first to show the backend AI pipeline working on the real datasets (screenshot already saved in `backend/output_screenshot.txt`).
- Then open `frontend/index.html` to show the polished interface — this is what you present visually; mention that it mirrors the same mood → social context → recommendation logic implemented in the Python backend.
