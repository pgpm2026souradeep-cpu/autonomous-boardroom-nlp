# -*- coding: utf-8 -*-
"""Step 3 (v2): Sentiment, stance, AND clause-level sentiment volatility.

Reuses the original domain-calibrated stance lexicon unchanged (it already
worked well). Adds one new layer: splitting each turn on strong contrastive
connectives (but/however/although/though/yet) and scoring each resulting
clause separately with VADER. A turn like Finance's "I agree ... but we
cannot replace thresholds ..." gets ONE compound score today, which blends
an agreeing clause and a pushback clause into a number that represents
neither. Intra-turn volatility = spread between clause scores -- turns with
high volatility are exactly the "I appreciate X, but Y" pattern that a
single whole-turn score flattens away.
"""
import re
import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

IN_PATH = r"C:\Users\soura\AppData\Local\Temp\claude\D--Documents-Souradeep-Ghosh-STUDIES-PGPM-IM-SPECIALISATION-Mult-AI-sys-Projects-Individual\77e596c4-6a0f-484e-a47b-50aad7983de3\scratchpad\phase4\Phase4_preprocessed_v2.csv"
OUT_PATH = IN_PATH

df = pd.read_csv(IN_PATH, encoding="utf-8-sig")
analyzer = SentimentIntensityAnalyzer()


def vader_compound(text: str) -> float:
    return analyzer.polarity_scores(text)["compound"]


# Whole-turn sentiment on the lightly-normalized natural text (punctuation/
# casing intact -- VADER uses both as real intensity signal).
df["sentiment_compound"] = df["text_natural"].apply(vader_compound)

# --------------------------- Stance (unchanged) ---------------------------
CONTEST_MARKERS = [
    r"\bi will not\b", r"\bi reject\b", r"\bopposed\b", r"\bwill not support\b",
    r"\bcannot support\b", r"\bblock(ing)?\b", r"\bveto\b", r"\bcatastrophic\b",
    r"\bstrategically compromised\b",
]
CONDITIONAL_MARKERS = [
    r"\bprovided\b", r"\bunless\b", r"\bas long as\b", r"\bonly if\b",
    r"\bsubject to\b", r"\bif\b", r"\bconditional(ly)?\b", r"\bcannot\b(?! support)",
    r"\bmust\b", r"\bneed\b", r"\brequire\b", r"\bwithout\b.*\bwe\b",
]
ALIGNED_MARKERS = [
    r"\baligned\b", r"\bi support\b", r"\bapprove\b", r"\bagree\b",
    r"\bi accept\b", r"\bconfirm(ed)?\b",
]


def count_hits(text, patterns):
    t = text.lower()
    return sum(len(re.findall(p, t)) for p in patterns)


df["contest_markers"] = df["text_natural"].apply(lambda t: count_hits(t, CONTEST_MARKERS))
df["conditional_markers"] = df["text_natural"].apply(lambda t: count_hits(t, CONDITIONAL_MARKERS))
df["aligned_markers"] = df["text_natural"].apply(lambda t: count_hits(t, ALIGNED_MARKERS))


def classify_stance(row):
    if row["contest_markers"] > 0:
        return "Contesting"
    if row["conditional_markers"] >= 2:
        return "Conditional"
    if row["aligned_markers"] > 0:
        return "Aligned"
    return "Neutral/Informational"


df["stance"] = df.apply(classify_stance, axis=1)
df["conditionality_density"] = (df["conditional_markers"] / df["word_count"] * 100).round(2)

# --------------- Keyword-theme tagger (shared with the topic-modeling crosscheck) ---------------
# Reused here, unchanged, to attribute EACH clause to a business theme --
# this is what turns "this turn swings from neutral to negative" into
# "the negative clause is about Finance/Governance, the positive clauses
# are about Sales/Distribution" -- genuine aspect attribution, riding on
# code that's already built and validated for the topic crosscheck.
KEYWORD_THEMES = {
    "Sales/Distribution": ["distributor", "territory", "wave", "counterfeit", "sell-through",
                            "sell through", "penetration", "margin", "incentive"],
    "Brand/Marketing": ["safety", "trust", "brand", "recall", "communication", "campaign",
                         "narrative", "message", "repeat purchase", "repeat-purchase"],
    "Supply/Operations": ["capacity", "inventory", "stockout", "stock out", "contingency",
                           "replenishment", "forecast", "supply", "allocation", "transfer"],
    "Finance/Governance": ["payback", "stop-loss", "stop loss", "threshold", "contribution",
                            "refill cycle", "refill-cycle", "escalation", "evidence pack"],
    "Compliance/Regulatory": ["cibrc", "registration", "regulatory", "approval", "clearance",
                               "authentication", "compliance"],
}


def keyword_theme(text_lower):
    scores = {theme: sum(text_lower.count(kw) for kw in kws) for theme, kws in KEYWORD_THEMES.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "None/unclear"


# --------------------- NEW: clause-level sentiment volatility ---------------------
# Splits ONLY at genuine contrast/conditional-agreement connectives -- NOT at
# every sentence boundary. A sentence with no connective stays merged into
# whatever clause it's part of. "provided"/"unless" are included because
# this corpus's dominant pattern is conditional agreement ("I am aligned,
# PROVIDED the planning assumptions are frozen"), which is semantically the
# same appreciation+catch structure as "but", just phrased as a condition.
CONTRAST_SPLIT = re.compile(r"\b(but|however|although|though|yet|provided|unless)\b", flags=re.IGNORECASE)


def split_clauses(text):
    parts = CONTRAST_SPLIT.split(text.strip())
    if len(parts) == 1:
        return []  # no contrast/conditional connective found at all
    clauses = []
    buf = parts[0].strip()
    if buf:
        clauses.append(buf)
    i = 1
    while i < len(parts):
        connective = parts[i]
        following = parts[i + 1] if i + 1 < len(parts) else ""
        clause = (connective + " " + following).strip()
        if clause:
            clauses.append(clause)
        i += 2
    return [c for c in clauses if len(c.split()) >= 3]  # drop stray fragments


def clause_volatility(text):
    clauses = split_clauses(text)
    if len(clauses) < 2:
        return pd.Series({"n_clauses": len(clauses), "clause_scores": "", "sentiment_volatility": 0.0,
                           "high_clause_theme": "", "low_clause_theme": ""})
    scores = [vader_compound(c) for c in clauses]
    themes = [keyword_theme(c.lower()) for c in clauses]
    max_i = int(np.argmax(scores))
    min_i = int(np.argmin(scores))
    return pd.Series({
        "n_clauses": len(clauses),
        "clause_scores": "|".join(f"{s:.3f}" for s in scores),
        "sentiment_volatility": round(max(scores) - min(scores), 3),
        "high_clause_theme": themes[max_i],
        "low_clause_theme": themes[min_i],
    })


vol = df["text_natural"].apply(clause_volatility)
df = pd.concat([df, vol], axis=1)

df.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")

pd.set_option("display.width", 200)
print(df[["turn_id", "debate", "round", "speaker_role", "sentiment_compound", "stance",
          "conditionality_density", "n_clauses", "sentiment_volatility"]].to_string())
print()
print("=== Top 5 highest-volatility turns, with aspect attribution ===")
top = df[df["row_type"] == "turn"].nlargest(5, "sentiment_volatility")
for _, r in top.iterrows():
    print(f"[{r['debate']} R{r['round']} {r['speaker_role']}] volatility={r['sentiment_volatility']}")
    print(f"  clauses: {r['clause_scores']}")
    print(f"  highest-scoring clause is about: {r['high_clause_theme']}  |  lowest-scoring clause is about: {r['low_clause_theme']}")
    print("  text:", r["text_natural"][:220])
    print()
