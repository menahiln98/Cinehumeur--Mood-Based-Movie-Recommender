"""
main.py  —  Mood-Based Movie Recommender with Social Context
Run: python main.py           (demo mode)
     python main.py --interactive
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from recommender import MoodMovieRecommender

MOVIES_PATH    = os.path.join(os.path.dirname(__file__), "movies_updated.csv")
SENTIMENT_PATH = os.path.join(os.path.dirname(__file__), "sentiment_reviews_5k.csv")


def banner(title):
    print("\n" + "═" * 65)
    print(f"  {title}")
    print("═" * 65)


def show(df):
    if df.empty:
        print("  [No results]")
        return
    # Pretty print
    pd_opts = {"display.max_colwidth": 30, "display.width": 120}
    import pandas as pd
    with pd.option_context(*[x for pair in pd_opts.items() for x in pair]):
        print(df.to_string(index=True))


def demo(rec):
    import pandas as pd
    banner("MOOD-BASED MOVIE RECOMMENDATION SYSTEM — DEMO")
    print(f"\n  Available moods   : {rec.list_moods()}")
    print(f"  Social contexts   : {rec.list_social_contexts()}")

    cases = [
        ("happy",      "friends",    "Happy mood, watching with friends"),
        ("excited",    "alone",      "Excited mood, watching alone"),
        ("romantic",   "date",       "Romantic mood, on a date"),
        ("thoughtful", "colleagues", "Thoughtful mood, with colleagues"),
        ("scared",     "friends",    "Scared mood, watching with friends"),
    ]

    for mood, context, label in cases:
        banner(f"TEST: {label}")
        print(f"  Mood: {mood}  |  Social context: {context}\n")
        df = rec.recommend(mood=mood, social_context=context, top_n=5)
        show(df)

    banner("DEMO COMPLETE")


def interactive(rec):
    import pandas as pd
    banner("MOOD-BASED MOVIE RECOMMENDER — INTERACTIVE")

    while True:
        print(f"\n  Moods   : {rec.list_moods()}")
        print(f"  Context : {rec.list_social_contexts()}")
        print("  (type 'quit' to exit)\n")

        mood = input("  Enter your mood      : ").strip().lower()
        if mood == "quit":
            break
        if mood not in rec.list_moods():
            print("  ✗ Invalid mood, try again.")
            continue

        ctx = input("  Watching with whom?  : ").strip().lower()
        if ctx not in rec.list_social_contexts():
            print("  ✗ Invalid context, try again.")
            continue

        n = input("  How many movies? [5] : ").strip()
        n = int(n) if n.isdigit() else 5

        print()
        df = rec.recommend(mood=mood, social_context=ctx, top_n=n)
        show(df)


if __name__ == "__main__":
    rec = MoodMovieRecommender(MOVIES_PATH, SENTIMENT_PATH)

    if len(sys.argv) > 1 and sys.argv[1] == "--interactive":
        interactive(rec)
    else:
        demo(rec)
