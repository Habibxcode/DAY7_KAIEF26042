"""
parser.py — Context-Free Grammar (CFG) Parser
==============================================
Part of: Day 7 NLP Systems | Knots AI Engineering Foundation Cohort 1
Author : habibxcode

Demonstrates how a Context-Free Grammar can be used to parse natural language
sentences into hierarchical parse trees, and reveals structural ambiguity when
a sentence has more than one valid parse.

Usage:
    python parser.py
"""

import nltk

# ---------------------------------------------------------------------------
# NLTK data bootstrapping
# ---------------------------------------------------------------------------
for resource in ("punkt", "punkt_tab"):
    try:
        nltk.data.find(f"tokenizers/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)


# ---------------------------------------------------------------------------
# Grammar definition (≥ 10 production rules)
# ---------------------------------------------------------------------------
GRAMMAR_RULES = """
    S   -> NP VP
    S   -> NP VP PP

    NP  -> Det N
    NP  -> Det Adj N
    NP  -> Det N PP
    NP  -> Pro

    VP  -> V NP
    VP  -> V PP
    VP  -> V NP PP
    VP  -> V

    PP  -> P NP

    Det -> 'the' | 'a' | 'an'
    Pro -> 'she' | 'he' | 'it' | 'they'
    N   -> 'dog' | 'cat' | 'park' | 'friend' | 'man' | 'woman' | 'tree'
    V   -> 'barked' | 'walked' | 'saw' | 'chased' | 'ran'
    P   -> 'at' | 'in' | 'with' | 'on' | 'by'
    Adj -> 'big' | 'small' | 'happy' | 'old' | 'quick'
    Adv -> 'quickly' | 'slowly' | 'quietly' | 'loudly'
"""

grammar = nltk.CFG.fromstring(GRAMMAR_RULES)
parser  = nltk.ChartParser(grammar)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------
def parse_sentence(sentence: str) -> None:
    """Tokenise *sentence*, parse it with the CFG, print all parse trees,
    and report the total number of parses (ambiguity indicator)."""

    tokens = sentence.lower().split()

    print("=" * 65)
    print(f"Sentence : \"{sentence}\"")
    print(f"Tokens   : {tokens}")
    print("-" * 65)

    try:
        trees = list(parser.parse(tokens))
    except ValueError as exc:
        print(f"[ERROR] Could not parse — {exc}")
        print("=" * 65)
        return

    if not trees:
        print("[INFO] No valid parse trees found for this sentence.")
        print("=" * 65)
        return

    for idx, tree in enumerate(trees, start=1):
        print(f"\n--- Parse Tree #{idx} ---")
        tree.pretty_print()

    n = len(trees)
    print(f"\n[RESULT] Total parses : {n}")

    if n == 1:
        print("[RESULT] The sentence is UNAMBIGUOUS under this grammar.")
    else:
        print(f"[RESULT] The sentence is AMBIGUOUS — {n} different parse trees found.")
        print("         Ambiguity typically arises from PP-attachment:")
        print("         e.g. does the PP modify the VP or the NP?")

    print("=" * 65)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print("\n" + "=" * 65)
    print("  CFG PARSER — Knots AI Engineering Foundation | Day 7")
    print("=" * 65)

    sentences = [
        "the dog barked at the cat",
        "she walked in the park with a friend",
    ]

    for sent in sentences:
        parse_sentence(sent)

    # ------------------------------------------------------------------
    # Summary observations
    # ------------------------------------------------------------------
    print("\n" + "=" * 65)
    print("SUMMARY OF OBSERVATIONS")
    print("=" * 65)
    print(
        """
1. 'the dog barked at the cat'
   ─ The PP 'at the cat' can attach to the VP ('barked at the cat')
     OR to the NP ('dog at the cat'), producing multiple parses.

2. 'she walked in the park with a friend'
   ─ 'in the park' can attach to the VP or to the NP 'the park'.
   ─ 'with a friend' introduces further attachment options.
   ─ Ambiguity here mirrors real-world PP-attachment ambiguity that
     challenges even state-of-the-art NLP parsers.

Key insight: Structural ambiguity in CFGs is a fundamental problem
in NLP. Real systems resolve it using probabilistic or neural parsers
that incorporate world knowledge and corpus statistics.
"""
    )


if __name__ == "__main__":
    main()
