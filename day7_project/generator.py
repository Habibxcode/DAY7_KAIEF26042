"""
generator.py — N-gram Text Generator with Laplace Smoothing
===========================================================
Part of: Day 7 NLP Systems | Knots AI Engineering Foundation Cohort 1
Author : habibxcode

Builds bigram and trigram language models from the NLTK Gutenberg corpus
(Emma by Jane Austen), generates random sentences from each model, and
computes perplexity on a held-out test set to quantitatively compare them.

Usage:
    python generator.py
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from typing import Dict, List, Sequence, Tuple

import nltk

# ---------------------------------------------------------------------------
# NLTK data bootstrapping
# ---------------------------------------------------------------------------
for resource in ("gutenberg", "punkt", "punkt_tab", "stopwords"):
    try:
        nltk.data.find(f"corpora/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)

for resource in ("punkt", "punkt_tab"):
    try:
        nltk.data.find(f"tokenizers/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)

from nltk.corpus import gutenberg  # noqa: E402 (after download guard)
from nltk.tokenize import sent_tokenize, word_tokenize  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CORPUS_ID        = "austen-emma.txt"
TRAIN_RATIO      = 0.90          # 90 % train, 10 % test
SENTENCE_COUNT   = 5             # sentences to generate from each model
MAX_GEN_TOKENS   = 25            # max tokens per generated sentence
RANDOM_SEED      = 42
START_TOKEN      = "<s>"
END_TOKEN        = "</s>"

random.seed(RANDOM_SEED)

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------
NGramModel  = Dict[Tuple[str, ...], Dict[str, float]]
Vocabulary  = List[str]


# ---------------------------------------------------------------------------
# 1. Load & pre-process corpus
# ---------------------------------------------------------------------------

def load_and_tokenise(corpus_id: str) -> Tuple[List[List[str]], List[List[str]]]:
    """Return (train_sentences, test_sentences) as lists of token lists."""
    raw_text  = gutenberg.raw(corpus_id)
    sentences = sent_tokenize(raw_text)

    tokenised: List[List[str]] = []
    for sent in sentences:
        tokens = word_tokenize(sent.lower())
        # Wrap with start/end tokens
        tokenised.append([START_TOKEN] + tokens + [END_TOKEN])

    split = int(len(tokenised) * TRAIN_RATIO)
    return tokenised[:split], tokenised[split:]


# ---------------------------------------------------------------------------
# 2. Build n-gram model with Laplace (add-1) smoothing
# ---------------------------------------------------------------------------

def build_ngram_model(sentences: List[List[str]], n: int) -> Tuple[NGramModel, Vocabulary]:
    """
    Build an n-gram language model with Laplace smoothing.

    Parameters
    ----------
    sentences : tokenised sentences (each a list of strings)
    n         : order of the n-gram (2 = bigram, 3 = trigram)

    Returns
    -------
    model : {context_tuple: {next_word: smoothed_probability}}
    vocab : sorted list of unique tokens in the training corpus
    """
    # Count raw (n-1)-gram contexts and full n-gram occurrences
    context_counts: Counter = Counter()
    ngram_counts:   Counter = Counter()

    for sent in sentences:
        for i in range(len(sent) - n + 1):
            ngram   = tuple(sent[i : i + n])
            context = ngram[:-1]
            ngram_counts[ngram]     += 1
            context_counts[context] += 1

    vocab = sorted({tok for sent in sentences for tok in sent})
    V     = len(vocab)

    # Compute smoothed probabilities
    model: NGramModel = defaultdict(dict)
    for ngram, count in ngram_counts.items():
        context   = ngram[:-1]
        next_word = ngram[-1]
        # Laplace: (count + 1) / (context_count + |V|)
        prob = (count + 1) / (context_counts[context] + V)
        model[context][next_word] = prob

    return dict(model), vocab


# ---------------------------------------------------------------------------
# 3. Generate text
# ---------------------------------------------------------------------------

def generate_sentence(
    model: NGramModel,
    vocab: Vocabulary,
    n: int,
    max_tokens: int = MAX_GEN_TOKENS,
) -> str:
    """
    Generate a sentence by sampling from the n-gram model.

    Starts with (n-1) START_TOKEN context tokens and samples until
    END_TOKEN is produced or *max_tokens* is reached.
    """
    context = tuple([START_TOKEN] * (n - 1))
    tokens:  List[str] = []

    for _ in range(max_tokens):
        next_word_dist = model.get(context)

        if next_word_dist:
            words  = list(next_word_dist.keys())
            probs  = list(next_word_dist.values())
            # Re-normalise (smoothing may have shifted mass slightly)
            total  = sum(probs)
            probs  = [p / total for p in probs]
            chosen = random.choices(words, weights=probs, k=1)[0]
        else:
            # Back-off: pick randomly from vocabulary
            chosen = random.choice(vocab)

        if chosen == END_TOKEN:
            break

        tokens.append(chosen)
        context = tuple(list(context[1:]) + [chosen])

    # Capitalise first word, join with spaces
    if tokens:
        tokens[0] = tokens[0].capitalize()
    return " ".join(tokens) + "."


# ---------------------------------------------------------------------------
# 4. Perplexity
# ---------------------------------------------------------------------------

def compute_perplexity(
    model: NGramModel,
    vocab: Vocabulary,
    test_sentences: List[List[str]],
    n: int,
) -> float:
    """
    Compute perplexity of the model on held-out test sentences.

    PP(W) = exp( -1/N * Σ log P(w_i | context) )
    """
    V            = len(vocab)
    log_prob_sum = 0.0
    token_count  = 0

    for sent in test_sentences:
        for i in range(n - 1, len(sent)):
            context   = tuple(sent[i - (n - 1) : i])
            next_word = sent[i]

            if context in model and next_word in model[context]:
                prob = model[context][next_word]
            else:
                # Laplace fallback for unseen n-grams
                ctx_count = sum(model.get(context, {}).values()) if context in model else 0
                prob = 1.0 / (ctx_count + V) if ctx_count + V > 0 else 1e-10

            log_prob_sum += math.log(max(prob, 1e-10))
            token_count  += 1

    if token_count == 0:
        return float("inf")

    perplexity = math.exp(-log_prob_sum / token_count)
    return perplexity


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    separator = "=" * 65

    print(f"\n{separator}")
    print("  N-GRAM TEXT GENERATOR — Knots AI Engineering Foundation | Day 7")
    print(separator)

    # --- Load data ---
    print(f"\n[1/4] Loading corpus: '{CORPUS_ID}' …")
    train_sents, test_sents = load_and_tokenise(CORPUS_ID)
    total = len(train_sents) + len(test_sents)
    print(f"      Total sentences : {total:,}")
    print(f"      Train sentences : {len(train_sents):,}")
    print(f"      Test  sentences : {len(test_sents):,}")

    # --- Build models ---
    print("\n[2/4] Building bigram and trigram models with Laplace smoothing …")
    bigram_model,  bigram_vocab  = build_ngram_model(train_sents, n=2)
    trigram_model, trigram_vocab = build_ngram_model(train_sents, n=3)
    print(f"      Bigram  model : {len(bigram_model):,} unique contexts")
    print(f"      Trigram model : {len(trigram_model):,} unique contexts")
    print(f"      Vocabulary    : {len(bigram_vocab):,} tokens")

    # --- Generate sentences ---
    print(f"\n[3/4] Generating {SENTENCE_COUNT} sentences from each model …")

    print(f"\n{'-' * 65}")
    print("BIGRAM MODEL — Generated Sentences")
    print(f"{'-' * 65}")
    for i in range(1, SENTENCE_COUNT + 1):
        sent = generate_sentence(bigram_model, bigram_vocab, n=2)
        print(f"  [{i}] {sent}")

    print(f"\n{'-' * 65}")
    print("TRIGRAM MODEL — Generated Sentences")
    print(f"{'-' * 65}")
    for i in range(1, SENTENCE_COUNT + 1):
        sent = generate_sentence(trigram_model, trigram_vocab, n=3)
        print(f"  [{i}] {sent}")

    # --- Perplexity ---
    print(f"\n[4/4] Computing perplexity on held-out test set …")
    bigram_pp  = compute_perplexity(bigram_model,  bigram_vocab,  test_sents, n=2)
    trigram_pp = compute_perplexity(trigram_model, trigram_vocab, test_sents, n=3)

    print(f"\n{separator}")
    print("PERPLEXITY RESULTS")
    print(separator)
    print(f"  Bigram  perplexity : {bigram_pp:,.2f}")
    print(f"  Trigram perplexity : {trigram_pp:,.2f}")

    # --- Analysis ---
    print(f"\n{separator}")
    print("QUALITATIVE ANALYSIS")
    print(separator)
    print("""
Bigram Model:
  • Conditions each word on only the immediately preceding word.
  • Generated sentences tend to be grammatically fragmented and
    semantically incoherent — they capture very local word-pair
    statistics but miss longer-range dependencies.
  • Higher perplexity → the model is more "surprised" by unseen
    test sequences.

Trigram Model:
  • Conditions each word on the two preceding words, capturing
    richer local context (subject + verb, verb + object, etc.).
  • Generated sentences are noticeably more grammatical:
    noun phrases and verb phrases more often cohere.
  • Lower perplexity (typically) → the model assigns higher
    probability to held-out text, meaning it generalises better.

Why does the trigram produce more coherent text?
  A larger n means each generated token is conditioned on more
  context, so the distribution over next words is sharper and
  more semantically constrained. The trade-off is data sparsity:
  with a finite corpus, many trigram contexts are unseen, which is
  why Laplace smoothing is critical for handling zero-count n-grams.

Key takeaway:
  For small corpora, bigrams are surprisingly competitive.
  For large corpora (billions of tokens), 5-gram+ models (or neural
  language models) dramatically outperform.
""")
    print(separator)


if __name__ == "__main__":
    main()
