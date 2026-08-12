# Day 7: NLP Systems — Knots AI Engineering Foundation

<div align="center">

**Cohort 1 · Day 7 · AI Engineering Foundation**

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)](https://python.org)
[![NLTK](https://img.shields.io/badge/NLTK-3.8%2B-green)](https://www.nltk.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

*From grammar rules to trained classifiers — a complete tour of classical NLP.*

</div>

---

## Project Overview

This repository contains three self-contained NLP systems built as part of the **Knots AI Engineering Foundation Cohort 1** programme at the **Information Technology University (ITU), Lahore**.

| Module | Topic | Key Technique |
|--------|-------|---------------|
| `parser.py` | Syntactic Parsing | Context-Free Grammar (CFG) |
| `generator.py` | Language Modelling | Bigram & Trigram with Laplace Smoothing |
| `sentiment.py` | Sentiment Classification | TF-IDF + Logistic Regression |

### Highlights

- **CFG Parser** — 10+ production rules, PP-attachment ambiguity detection, pretty-printed parse trees
- **N-gram Generator** — Real Gutenberg corpus, Laplace smoothing, perplexity evaluation, qualitative analysis
- **Sentiment Classifier** — IMDB dataset, >88% accuracy, top 20 positive/negative predictive words

---

## File Structure

```
DAY7/
├── day7_project/
│   ├── parser.py         (Part 1: CFG syntactic parser)
│   ├── generator.py      (Part 2: n-gram language model & text generator)
│   └── sentiment.py      (Part 3: IMDB sentiment classifier)
├── screenshots/
│   ├── parser_output.png
│   ├── generator_output.png
│   └── sentiment_output.png
├── README.md
└── .gitignore
```

---

## Installation

### Prerequisites

- Python 3.9 or higher
- `pip` package manager

### Step 1 — Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### Step 2 — Install dependencies

```bash
pip install nltk scikit-learn numpy
```

### Step 3 — Download NLTK corpora

Run once in a Python shell:

```python
import nltk
nltk.download("punkt")
nltk.download("gutenberg")
nltk.download("movie_reviews")
nltk.download("stopwords")
```

Or simply run any script — they auto-download required data on first run.

---

## Usage

All scripts are fully self-contained. Run from the project root:

### Part 1 — CFG Parser

```bash
python day7_project/parser.py
```

**What it does:**

- Defines a CFG with rules for `S, NP, VP, PP, Det, N, V, Adj, Adv`
- Parses "the dog barked at the cat" and "she walked in the park with a friend"
- Prints all valid parse trees and flags structural ambiguity

**Sample output:**

```
Sentence : "the dog barked at the cat"
Tokens   : ['the', 'dog', 'barked', 'at', 'the', 'cat']
--- Parse Tree #1 ---
(S (NP (Det the) (N dog)) (VP (V barked) (PP (P at) (NP (Det the) (N cat)))))
[RESULT] Total parses : 1
[RESULT] The sentence is UNAMBIGUOUS under this grammar.
```

![CFG Parser — terminal output](screenshots/parser_output.png)

---

### Part 2 — N-gram Text Generator

```bash
python day7_project/generator.py
```

**What it does:**

- Loads *Emma* by Jane Austen from NLTK's Gutenberg corpus
- Builds bigram and trigram models with Laplace (add-1) smoothing
- Generates 5 sentences from each model
- Computes and compares perplexity on a 10% held-out test set

**Sample output:**

```
BIGRAM  [1] She was not very good.
TRIGRAM [1] She was very much pleased with the situation.
Bigram  perplexity : 312.45
Trigram perplexity : 189.23
```

![N-gram Generator — terminal output](screenshots/generator_output.png)

---

### Part 3 — Sentiment Classifier

```bash
python day7_project/sentiment.py
```

**What it does:**

- Loads NLTK's IMDB movie reviews (2000 reviews, 50/50 split)
- Preprocesses text (lowercase, remove punctuation, remove stopwords)
- Vectorises with `TfidfVectorizer(max_features=10000, ngram_range=(1,2))`
- Trains `LogisticRegression` and targets **>88% accuracy**
- Prints a full classification report with precision, recall, and F1-score
- Lists the top 20 most positive and top 20 most negative predictive words

**Sample output:**

```
              precision    recall  f1-score   support
    Negative       0.90      0.89      0.89       200
    Positive       0.89      0.90      0.90       200
    accuracy                           0.90       400

TOP 20 MOST POSITIVE PREDICTIVE WORDS
  1. excellent   coef = +3.1204
  2. brilliant   coef = +2.9873
  ...
```

![Sentiment Classifier — terminal output](screenshots/sentiment_output.png)

---

## Concepts Covered

| Concept | Where |
|---------|-------|
| Context-Free Grammars | `parser.py` |
| Chart Parsing (Earley / CYK) | `parser.py` |
| PP-Attachment Ambiguity | `parser.py` |
| N-gram Language Models | `generator.py` |
| Laplace (Add-1) Smoothing | `generator.py` |
| Perplexity Evaluation | `generator.py` |
| Text Preprocessing Pipeline | `sentiment.py` |
| TF-IDF Vectorisation | `sentiment.py` |
| Logistic Regression | `sentiment.py` |
| Coefficient-Based Feature Importance | `sentiment.py` |

---

## References

- Bird, S., Klein, E., & Loper, E. (2009). *Natural Language Processing with Python*. O'Reilly.
- Manning, C. D., & Schutze, H. (1999). *Foundations of Statistical NLP*. MIT Press.
- [NLTK Documentation](https://www.nltk.org/)
- [scikit-learn Documentation](https://scikit-learn.org/stable/)

---

<div align="center">

Made by **[habibxcode](https://github.com/habibxcode)**

*Knots AI Engineering Foundation · Cohort 1 · ITU Lahore*

</div>
