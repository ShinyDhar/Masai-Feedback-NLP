"""Text-only routing and review capacity estimates."""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline

from generate import TOPICS, TEXT


def inputs(frame):
    """Remove fixed course prefix. No grades, ratings, identifiers or demographics."""
    return frame[TEXT].str.replace(r"^\w+\s*—\s*", "", regex=True).str.lower()


def fit(train, analyzer, task):
    vect = TfidfVectorizer(analyzer=analyzer,
                           ngram_range=(1, 2) if analyzer == "word" else (3, 5),
                           min_df=3, sublinear_tf=True)
    estimator = LogisticRegression(C=2, class_weight="balanced", max_iter=500)
    if task == "topics":
        estimator = OneVsRestClassifier(estimator)
        target = train[list(TOPICS)]
    else:
        target = train.tone
    return make_pipeline(vect, estimator).fit(inputs(train), target)


def choose(train, dev, task):
    """Choose one representation on development macro F1. Ties favour words."""
    scores, models = {}, {}
    truth = dev[list(TOPICS)] if task == "topics" else dev.tone
    for kind in ("word", "char_wb"):
        model = fit(train, kind, task)
        scores[kind] = f1_score(truth, model.predict(inputs(dev)), average="macro")
        models[kind] = model
    winner = max(scores, key=scores.get)
    return models[winner], scores, winner


def review_plan(probs, classes, cutoff=.85, audit_rate=.1, seed=79):
    """Review unless clearly positive. Sample a fixed share of the remaining pool."""
    positive = probs[:, list(classes).index("positive")]
    review = positive < cutoff
    pool = np.flatnonzero(~review)
    audit = np.random.default_rng(seed).choice(
        pool, size=int(np.ceil(audit_rate * len(pool))), replace=False)
    route = np.where(review, "review", "defer")
    route[audit] = "audit"
    return route


def diagnostics(test, route):
    concern = (test.tone != "positive").to_numpy()
    flagged = route != "defer"
    return pd.Series({
        "share reviewed": flagged.mean(),
        "concern recall": recall_score(concern, flagged, zero_division=0),
        "concern precision": precision_score(concern, flagged, zero_division=0),
        "missed concerns": int((concern & ~flagged).sum()),
    })


def capacity(volume, share_reviewed, manual_seconds=45, review_seconds=60,
             overhead_hours=2, target_hours=19):
    """Hypothetical labour budget. No observed Masai timing data."""
    if not (volume > 0 and 0 <= share_reviewed <= 1):
        raise ValueError("Check volume and review share")
    assisted = overhead_hours + volume * share_reviewed * review_seconds / 3600
    return pd.Series({
        "manual hours": volume * manual_seconds / 3600,
        "assisted hours": assisted,
        "net hours saved": volume * manual_seconds / 3600 - assisted,
        "manual seconds needed for target": (target_hours + assisted) * 3600 / volume,
    })
