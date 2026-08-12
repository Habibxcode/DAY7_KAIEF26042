"""
sentiment.py — Sentiment Classifier (IMDB Movie Reviews)
=========================================================
Part of: Day 7 NLP Systems | Knots AI Engineering Foundation Cohort 1
Author : habibxcode

Trains a TF-IDF + Logistic Regression sentiment classifier on the NLTK
IMDB movie reviews corpus, targets >88 % accuracy, and exposes the top 20
most positive and top 20 most negative predictive words from the model
coefficients.

Usage:
    python sentiment.py
"""

from __future__ import annotations

import re
import string
from typing import List, Tuple

import nltk
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# NLTK data bootstrapping
# ---------------------------------------------------------------------------
for resource in ("movie_reviews", "stopwords", "punkt", "punkt_tab"):
    try:
        nltk.data.find(f"corpora/{resource}")
    except LookupError:
        try:
            nltk.data.find(f"tokenizers/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)

from nltk.corpus import movie_reviews, stopwords  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MAX_FEATURES   = 10_000
TEST_SIZE      = 0.20
RANDOM_STATE   = 42
TARGET_ACC     = 0.88
TOP_N_WORDS    = 20

STOP_WORDS     = set(stopwords.words("english"))
PUNCT_PATTERN  = re.compile(f"[{re.escape(string.punctuation)}]")


# ---------------------------------------------------------------------------
# 1. Data loading
# ---------------------------------------------------------------------------

def load_imdb_data() -> Tuple[List[str], List[int]]:
    """
    Load NLTK's movie_reviews corpus.

    Returns
    -------
    texts  : list of raw review strings
    labels : 0 = negative, 1 = positive
    """
    texts:  List[str] = []
    labels: List[int] = []

    for category in ("neg", "pos"):
        label = 1 if category == "pos" else 0
        for fileid in movie_reviews.fileids(category):
            texts.append(movie_reviews.raw(fileid))
            labels.append(label)

    return texts, labels


# ---------------------------------------------------------------------------
# 2. Preprocessing
# ---------------------------------------------------------------------------

def preprocess(text: str) -> str:
    """
    Normalise a review string:
      1. Lowercase
      2. Remove punctuation
      3. Remove stopwords
      4. Collapse whitespace
    """
    text  = text.lower()
    text  = PUNCT_PATTERN.sub(" ", text)
    words = [w for w in text.split() if w not in STOP_WORDS and len(w) > 1]
    return " ".join(words)


# ---------------------------------------------------------------------------
# 3. Training & evaluation
# ---------------------------------------------------------------------------

def train_and_evaluate() -> None:
    separator = "=" * 65

    print(f"\n{separator}")
    print("  SENTIMENT CLASSIFIER — Knots AI Engineering Foundation | Day 7")
    print(separator)

    # --- Load ---
    print("\n[1/5] Loading IMDB movie reviews …")
    texts, labels = load_imdb_data()
    print(f"      Total reviews : {len(texts):,}")
    pos = sum(labels)
    neg = len(labels) - pos
    print(f"      Positive      : {pos:,}")
    print(f"      Negative      : {neg:,}")

    # --- Preprocess ---
    print("\n[2/5] Preprocessing (lowercase, remove punctuation & stopwords) …")
    clean_texts = [preprocess(t) for t in texts]
    print(f"      Example (first 120 chars of review #1):")
    print(f"      BEFORE : {texts[0][:120]!r}")
    print(f"      AFTER  : {clean_texts[0][:120]!r}")

    # --- Split ---
    print("\n[3/5] Splitting into train / test sets …")
    X_train, X_test, y_train, y_test = train_test_split(
        clean_texts, labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels,
    )
    print(f"      Train : {len(X_train):,}  |  Test : {len(X_test):,}")

    # --- Vectorise ---
    print("\n[4/5] Vectorising with TF-IDF (max_features={:,}) …".format(MAX_FEATURES))
    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES,
        ngram_range=(1, 2),      # unigrams + bigrams
        sublinear_tf=True,       # apply log(1 + tf) scaling
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec  = vectorizer.transform(X_test)
    print(f"      Feature matrix shape (train) : {X_train_vec.shape}")

    # --- Train ---
    print("\n[5/5] Training Logistic Regression …")
    clf = LogisticRegression(
        max_iter=1000,
        C=1.0,
        solver="lbfgs",
        random_state=RANDOM_STATE,
    )
    clf.fit(X_train_vec, y_train)
    print("      Training complete.")

    # --- Evaluate ---
    y_pred   = clf.predict(X_test_vec)
    accuracy = (y_pred == np.array(y_test)).mean()

    print(f"\n{separator}")
    print("CLASSIFICATION REPORT")
    print(separator)
    print(classification_report(y_test, y_pred, target_names=["Negative", "Positive"]))

    acc_flag = "✓ TARGET MET" if accuracy >= TARGET_ACC else "✗ BELOW TARGET"
    print(f"  Overall Accuracy : {accuracy:.4f}  ({acc_flag} — target ≥ {TARGET_ACC:.0%})")

    # --- Top predictive words ---
    feature_names = np.array(vectorizer.get_feature_names_out())
    coefs         = clf.coef_[0]                 # shape: (n_features,)

    top_pos_idx = np.argsort(coefs)[-TOP_N_WORDS:][::-1]
    top_neg_idx = np.argsort(coefs)[:TOP_N_WORDS]

    print(f"\n{separator}")
    print(f"TOP {TOP_N_WORDS} MOST POSITIVE PREDICTIVE WORDS")
    print(separator)
    for rank, idx in enumerate(top_pos_idx, start=1):
        print(f"  {rank:>2}. {feature_names[idx]:<25}  coef = {coefs[idx]:+.4f}")

    print(f"\n{separator}")
    print(f"TOP {TOP_N_WORDS} MOST NEGATIVE PREDICTIVE WORDS")
    print(separator)
    for rank, idx in enumerate(top_neg_idx, start=1):
        print(f"  {rank:>2}. {feature_names[idx]:<25}  coef = {coefs[idx]:+.4f}")

    # --- Interpretation ---
    print(f"\n{separator}")
    print("INTERPRETATION")
    print(separator)
    print(f"""
  • The model achieved {accuracy:.2%} accuracy, which is
    {'above' if accuracy >= TARGET_ACC else 'below'} our {TARGET_ACC:.0%} target.

  • TF-IDF with unigrams + bigrams (n-gram range 1–2) captures
    both individual sentiment words ('great', 'awful') and
    compound expressions ('not good', 'highly recommended').

  • Sublinear TF scaling (log(1+tf)) prevents very frequent terms
    from dominating the feature space.

  • Logistic Regression's coefficient vector directly encodes
    feature importance: large positive coefficients indicate
    words strongly associated with positive reviews, and large
    negative coefficients indicate negative review markers.

  • Words like 'excellent', 'brilliant', 'masterpiece' tend to
    appear at the top of positive predictors, while 'worst',
    'awful', 'boring', 'terrible' dominate the negative side.
    This directly validates the model's linguistic intuition.
""")
    print(separator)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    train_and_evaluate()
