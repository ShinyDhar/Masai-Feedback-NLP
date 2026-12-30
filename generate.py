"""Regenerate all example data locally. No source records are required."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
COURSES = ("TC001", "TC005", "DS201", "CS")
TOPICS = ("pace", "practice", "support", "assessment")
TEXT = "Feedback for the semester"
COLUMNS = ["UserID", "Gender", "Years_of_Experience", "AP Test marks",
           *[f"{x} marks" for x in COURSES], TEXT,
           *[f"Rating {x}" for x in COURSES],
           *[f"Rating Trainer {x}" for x in COURSES]]
SPLITS = [("train", 1440, 0, 4), ("dev", 480, 4, 6), ("test", 480, 6, 8)]


def library():
    phrases = {}
    for line in (ROOT / "clauses.txt").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            topic, sign, *clauses = line.split("|")
            assert len(clauses) == 8
            phrases[topic, sign] = clauses
    assert len(set(sum(phrases.values(), []))) == 64
    return phrases


def generate(seed=816):
    rng = np.random.default_rng(seed)
    phrases = library()
    rows, labels = [], []

    def score(x):
        return int(np.clip(round(x), 0, 100))

    def rating(x):
        return int(np.clip(round(x + rng.normal(0, 0.85)), 1, 5))

    for split, size, left, right in SPLITS:
        for _ in range(size):
            uid = f"SIM-{len(rows) + 1:05d}"
            gender = rng.choice(["Woman", "Man", "Nonbinary", "Undisclosed"])
            experience = round(float(min(15, rng.gamma(1.4, 1.7))), 1)
            skill = rng.normal(65, 12)
            ap = score(skill + rng.normal(0, 8))
            marks = [score(skill + rng.normal(3, 11)) for _ in COURSES]
            focus = rng.choice(COURSES)
            topics = rng.choice(TOPICS, size=rng.choice([1, 2, 3], p=[.44, .46, .10]),
                                p=[.31, .30, .24, .15], replace=False)
            signs = rng.choice(["+", "-"], len(topics), p=[.62, .38])
            parts = [rng.choice(phrases[t, s][left:right]) for t, s in zip(topics, signs)]
            sep = rng.choice([". ", " / ", ". Also, "])
            message = f"{focus} — " + sep.join(parts) + "."
            if rng.random() < .23:
                message = message.lower()
            if rng.random() < .16:
                k = int(rng.integers(8, len(message) - 1))
                message = message[:k] + message[k + 1:]
            sentiment = ("mixed" if len(set(signs)) == 2 else
                         "positive" if signs[0] == "+" else "negative")
            shift = np.mean([1 if s == "+" else -1 for s in signs])
            common = rng.normal(3.5, .45)
            ratings = [rating(common + (shift if c == focus else 0))
                       for c in COURSES]
            trainers = [rating(common + (.6 * shift if c == focus else 0))
                        for c in COURSES]
            rows.append([uid, gender, experience, ap, *marks, message, *ratings, *trainers])
            negative = {t for t, sign in zip(topics, signs) if sign == "-"}
            labels.append([uid, split, sentiment, *[int(t in topics) for t in TOPICS],
                           *[int(t in negative) for t in TOPICS]])
    frame = pd.DataFrame(rows, columns=COLUMNS)
    gold = pd.DataFrame(labels, columns=["UserID", "split", "tone", *TOPICS,
                                        *[f"negative_{t}" for t in TOPICS]])
    return frame, gold


if __name__ == "__main__":
    (ROOT / "data").mkdir(exist_ok=True)
    for df, name in zip(generate(), ("semester", "labels")):
        df.to_csv(ROOT / f"data/{name}.csv", encoding="utf-8", index=False, lineterminator="\n")
