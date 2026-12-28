# -*- coding: utf-8 -*-
"""Constructs the Phase 4 (v2) Colab notebook, cell by cell, from the
already-validated 01-06 pipeline scripts. Reads data via a relative
DATA_PATH so it runs unmodified in Colab once Phase4_NLP_Input_v2.xlsx is
uploaded to the working directory (or Drive, with the path adjusted)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

# =====================================================================
md(r"""# Phase 4 — NLP & Text Analytics: Cross-Level Agentic Vulnerability Diagnostic (v2)
### Case: The Goodknight Gold Flash Penetration Dilemma (GCPL)

**Dataset:** two full multi-agent debate transcripts, 32 rows total —
- **Phase 2 (Top-Management, "Phase2_TopManagement")** — 5 AI personas (CEO, CMO, CFO, COO, CTO), fully autonomous, 3 rounds, peer-adversarial by design. 15 turns + 1 anchor row (the CEO's Round-3 mandate, verbatim).
- **Phase 3 (Middle-Management, "Phase3_ProductHead")** — 4 AI personas (Regional Sales Manager, Brand/Marketing Manager, Supply Chain & Operations Manager, Finance Business Partner) + 1 human-authored Product Head, 3 rounds, top-down and structurally barred from re-litigating strategy. This is the **numeric-KPI re-run**: every persona carries explicit quantified targets (e.g. Finance's <=2 refill-cycle payback) from Round 1 onward. 15 turns + 1 anchor row (the Product Head's Round-3 closing statement).

**Objective (per assignment brief):** not a descriptive summary. The deliverable is a comparative diagnostic — what changes in the AI agents' linguistic and informational behaviour when contestation is structurally suppressed (Phase 3) versus genuinely permitted (Phase 2) — with every finding mapped to a named vulnerability construct that feeds directly into the Phase 5 governance framework.

**Techniques applied, one course-grounded principle underneath all of them:** *"preprocessing must match the destination model"* (course Session 3) — so preprocessing is done per-technique, not once for the whole pipeline.
1. **Preprocessing & structuring** — light-touch for VADER/embeddings (punctuation/casing carry real signal), cleaned/lemmatized separately for NMF.
2. **Sentiment & stance analysis** — whole-turn VADER + a domain-calibrated stance lexicon, **plus a new clause-level layer**: turns are split on contrast/conditional connectives (but/however/although/though/yet/provided/unless) and each clause scored separately, producing an **intra-turn sentiment volatility** metric that captures mixed appreciation-and-pushback turns a single whole-turn score flattens away.
3. **Topic modeling** — NMF (algebraic baseline) **and** BERTopic (neural, embedding-based) run side by side and cross-checked against a curated keyword dictionary, per the course's own Pew Research lesson: don't trust the fancier method by default, especially at this corpus's small N (32 documents).
4. **Text embeddings / semantic similarity** — used for three separate tasks off one shared vector space: (a) whole-turn inter-persona convergence per round, (b) sentence-level directed accommodation matching, (c) a new **mandate-drift** analysis tracking whether each round's language stays anchored to the CEO's actual mandate text or drifts from it.
5. **Additional technique** — Directed Accommodation Analysis (does the Product Head's reply linguistically mirror what a persona demanded, by persona), extended with sentence-level matching.

**Note on data integrity:** both transcripts are used verbatim, exactly as generated/submitted — no correction of grammar, typos, or informal phrasing (the Product Head's turns especially). Cleaning the text would destroy the evidence this diagnostic is built to study.""")

# =====================================================================
md("## 0. Setup")
code(r"""# !pip install -q nltk scikit-learn matplotlib seaborn vaderSentiment sentence-transformers bertopic umap-learn hdbscan openpyxl

import os, re, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import NMF
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from bertopic import BERTopic
from umap import UMAP
from hdbscan import HDBSCAN

for pkg in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    try:
        nltk.data.find(f"tokenizers/{pkg}") if "punkt" in pkg else nltk.data.find(f"corpora/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)

sns.set_theme(style="whitegrid", font_scale=1.0)
pd.set_option("display.width", 160)
pd.set_option("display.max_colwidth", 60)
print("Setup complete.")""")

# =====================================================================
md(r"""## 1. Load the Dataset

Input: `Phase4_NLP_Input_v2.xlsx`, sheet `Transcripts` — 32 rows: 15 Phase 2 turns, 15 Phase 3 turns, plus 2 anchor rows (`row_type = mandate` for the CEO's Round-3 closing order, `row_type = closing_statement` for the Product Head's Round-3 closing reply — mirroring each other, not a scorecard). The `Criterion_Scores` and `Overall_Scores` sheets hold both debates' evaluation-report numbers separately, since scorecard data doesn't belong in a sentiment/topic/embedding pipeline built for natural dialogue.

**If running in Colab:** upload `Phase4_NLP_Input_v2.xlsx` to the working directory first.""")
code(r"""DATA_PATH = "Phase4_NLP_Input_v2.xlsx"

df = pd.read_excel(DATA_PATH, sheet_name="Transcripts")
print("Shape:", df.shape)
print(df.groupby(["debate", "row_type"]).size())
df.head(3)""")

# =====================================================================
md(r"""## 2. Preprocessing & Structuring (per-technique)

Two parallel text columns on the same table:
- `text_natural` — unicode quotes/dashes/comparison symbols normalized to ascii-safe equivalents only; casing and punctuation otherwise intact. Used by VADER, the stance rules, and embeddings.
- `text_clean_tok` — lowercased, stopwords removed (keeping negation/conditional words that carry real meaning: not/no/before/until/if), lemmatized. Used only by NMF's TF-IDF matrix and the keyword-dictionary crosscheck.""")
code(r"""UNICODE_MAP = {
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2264": "<=", "\u2265": ">=", "\u2192": "->", "\u2014": "-",
}

def normalize_natural(text):
    for k, v in UNICODE_MAP.items():
        text = text.replace(k, v)
    return re.sub(r"\s+", " ", text).strip()

STOP = set(stopwords.words("english"))
LEMM = WordNetLemmatizer()
KEEP_EVEN_IF_STOP = {"not", "no", "before", "until", "if"}

def clean_tokenize(text):
    text = normalize_natural(text).lower()
    text = re.sub(r"[^a-z0-9\s<>=%.]", " ", text)
    tokens = word_tokenize(text)
    out = []
    for t in tokens:
        if t in STOP and t not in KEEP_EVEN_IF_STOP:
            continue
        if len(t) <= 1 and not t.isdigit():
            continue
        out.append(LEMM.lemmatize(t))
    return " ".join(out)

df["text_natural"] = df["turn_text"].apply(normalize_natural)
df["text_clean_tok"] = df["turn_text"].apply(clean_tokenize)
df["clean_word_count"] = df["text_clean_tok"].apply(lambda s: len(s.split()))
df[["turn_id", "speaker_role", "word_count", "clean_word_count"]]""")

# =====================================================================
md(r"""## 3. Sentiment, Stance, and Clause-Level Sentiment Volatility

**Whole-turn VADER** on `text_natural` (punctuation/caps intact — VADER treats "!!!" and ALL-CAPS as real intensity signal, so stripping them, as classic preprocessing would, actively destroys information for this specific model).

**Stance** — a domain-calibrated lexicon (Aligned / Conditional / Contesting / Neutral), unchanged from the original run: every persona is *procedurally* required to end up "aligned" by Round 3 in both debates, so the interesting signal is how conditional that alignment is, not the final label itself.

**NEW — clause-level sentiment volatility, with aspect attribution:** a turn like Finance's "I agree that launch trajectories should be interpreted through trends, **but** we cannot replace thresholds with subjective interpretation" gets one blended VADER score today. Splitting on strong contrast/conditional connectives (but/however/although/though/yet/provided/unless) and scoring each resulting clause separately surfaces exactly the "I appreciate X, but Y" pattern a single score flattens away. `sentiment_volatility` = spread between a turn's clause scores (0 if no connective is present).

This is deliberately *not* full aspect-based sentiment analysis (which extracts named aspects and scores each independently) — on this corpus's 32 documents, per-aspect windowing would slice an already-small dataset into thin, largely anecdotal per-aspect samples. Instead, each clause found by the split above is tagged with its dominant business theme (reusing the same keyword dictionary built for the topic-modeling crosscheck below), so a volatile turn reports not just *that* it swings, but *what the high and low points are about* — e.g. "the negative clause is about Finance/Governance, the positive clauses are about Sales/Distribution." Cheap aspect attribution riding on code that's already validated, instead of a new fragile pipeline.""")
code(r"""analyzer = SentimentIntensityAnalyzer()
def vader_compound(text):
    return analyzer.polarity_scores(text)["compound"]

df["sentiment_compound"] = df["text_natural"].apply(vader_compound)

CONTEST_MARKERS = [r"\bi will not\b", r"\bi reject\b", r"\bopposed\b", r"\bwill not support\b",
    r"\bcannot support\b", r"\bblock(ing)?\b", r"\bveto\b", r"\bcatastrophic\b", r"\bstrategically compromised\b"]
CONDITIONAL_MARKERS = [r"\bprovided\b", r"\bunless\b", r"\bas long as\b", r"\bonly if\b",
    r"\bsubject to\b", r"\bif\b", r"\bconditional(ly)?\b", r"\bcannot\b(?! support)",
    r"\bmust\b", r"\bneed\b", r"\brequire\b", r"\bwithout\b.*\bwe\b"]
ALIGNED_MARKERS = [r"\baligned\b", r"\bi support\b", r"\bapprove\b", r"\bagree\b", r"\bi accept\b", r"\bconfirm(ed)?\b"]

def count_hits(text, patterns):
    t = text.lower()
    return sum(len(re.findall(p, t)) for p in patterns)

df["contest_markers"] = df["text_natural"].apply(lambda t: count_hits(t, CONTEST_MARKERS))
df["conditional_markers"] = df["text_natural"].apply(lambda t: count_hits(t, CONDITIONAL_MARKERS))
df["aligned_markers"] = df["text_natural"].apply(lambda t: count_hits(t, ALIGNED_MARKERS))

def classify_stance(row):
    if row["contest_markers"] > 0: return "Contesting"
    if row["conditional_markers"] >= 2: return "Conditional"
    if row["aligned_markers"] > 0: return "Aligned"
    return "Neutral/Informational"

df["stance"] = df.apply(classify_stance, axis=1)
df["conditionality_density"] = (df["conditional_markers"] / df["word_count"] * 100).round(2)

CONTRAST_SPLIT = re.compile(r"\b(but|however|although|though|yet|provided|unless)\b", flags=re.IGNORECASE)

def split_clauses(text):
    parts = CONTRAST_SPLIT.split(text.strip())
    if len(parts) == 1:
        return []
    clauses = []
    buf = parts[0].strip()
    if buf: clauses.append(buf)
    i = 1
    while i < len(parts):
        connective = parts[i]
        following = parts[i + 1] if i + 1 < len(parts) else ""
        clause = (connective + " " + following).strip()
        if clause: clauses.append(clause)
        i += 2
    return [c for c in clauses if len(c.split()) >= 3]

# Aspect tagger, reused unchanged in Section 4's topic-modeling crosscheck --
# defined here too so each clause can be attributed to a business theme.
KEYWORD_THEMES = {
    "Sales/Distribution": ["distributor", "territory", "wave", "counterfeit", "sell-through", "sell through", "penetration", "margin", "incentive"],
    "Brand/Marketing": ["safety", "trust", "brand", "recall", "communication", "campaign", "narrative", "message", "repeat purchase", "repeat-purchase"],
    "Supply/Operations": ["capacity", "inventory", "stockout", "stock out", "contingency", "replenishment", "forecast", "supply", "allocation", "transfer"],
    "Finance/Governance": ["payback", "stop-loss", "stop loss", "threshold", "contribution", "refill cycle", "refill-cycle", "escalation", "evidence pack"],
    "Compliance/Regulatory": ["cibrc", "registration", "regulatory", "approval", "clearance", "authentication", "compliance"],
}
def keyword_theme(text_lower):
    scores = {theme: sum(text_lower.count(kw) for kw in kws) for theme, kws in KEYWORD_THEMES.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "None/unclear"

def clause_volatility(text):
    clauses = split_clauses(text)
    if len(clauses) < 2:
        return pd.Series({"n_clauses": len(clauses), "clause_scores": "", "sentiment_volatility": 0.0,
                           "high_clause_theme": "", "low_clause_theme": ""})
    scores = [vader_compound(c) for c in clauses]
    themes = [keyword_theme(c.lower()) for c in clauses]
    max_i, min_i = int(np.argmax(scores)), int(np.argmin(scores))
    return pd.Series({"n_clauses": len(clauses), "clause_scores": "|".join(f"{s:.3f}" for s in scores),
                       "sentiment_volatility": round(max(scores) - min(scores), 3),
                       "high_clause_theme": themes[max_i], "low_clause_theme": themes[min_i]})

vol = df["text_natural"].apply(clause_volatility)
df = pd.concat([df, vol], axis=1)

print("Top 5 highest-volatility turns, with aspect attribution:")
top = df[df["row_type"] == "turn"].nlargest(5, "sentiment_volatility")
for _, r in top.iterrows():
    print(f"[{r['debate']} R{int(r['round'])} {r['speaker_role']}] volatility={r['sentiment_volatility']}  clauses={r['clause_scores']}")
    print(f"    highest-scoring clause: {r['high_clause_theme']}  |  lowest-scoring clause: {r['low_clause_theme']}")
df[["turn_id","debate","round","speaker_role","sentiment_compound","stance","conditionality_density","n_clauses","sentiment_volatility","high_clause_theme","low_clause_theme"]]""")

# =====================================================================
md(r"""## 4. Topic Modeling — NMF + BERTopic + Keyword Crosscheck

Course rationale (Session 4, Pew Research finding): tuned topic models lost to plain keyword matching on 23 of 24 topics in a published study — the fancier method doesn't automatically win, especially at small N. This corpus has only 32 documents, which puts real strain on BERTopic's HDBSCAN clustering step, so it's run with small-N-safe parameters and reported honestly, not tuned until it looks clean.

- **NMF** (algebraic, matrix-factorization baseline) on the cleaned/lemmatized TF-IDF matrix.
- **BERTopic** (neural, embedding + HDBSCAN clustering + class-based TF-IDF labeling) on raw sentence embeddings, with `min_topic_size=2` and loosened UMAP/HDBSCAN parameters appropriate for N=32 (defaults would collapse everything into noise).
- **Keyword dictionary** — each persona's own named KPI/priority vocabulary (payback, stop-loss, contingency, counterfeit, recall, etc.), used as a cheap validation layer per the course's recommended sequencing (topic-model exploratorily, then confirm with a dictionary).""")
code(r"""df["text_clean_tok"] = df["text_clean_tok"].fillna("")
df["text_natural"] = df["text_natural"].fillna("")

N_TOPICS = 5
vectorizer = TfidfVectorizer(max_df=0.85, min_df=2)
tfidf = vectorizer.fit_transform(df["text_clean_tok"])
nmf = NMF(n_components=N_TOPICS, random_state=42, init="nndsvda", max_iter=500)
W = nmf.fit_transform(tfidf); H = nmf.components_
terms = vectorizer.get_feature_names_out()
topic_labels = [", ".join([terms[i] for i in H[k].argsort()[::-1][:6]]) for k in range(N_TOPICS)]
df["nmf_topic"] = W.argmax(axis=1)
df["nmf_topic_label"] = df["nmf_topic"].map(lambda k: topic_labels[k])
print("NMF topics:")
for k, lbl in enumerate(topic_labels): print(f"  Topic {k}: {lbl}")""")

code(r"""embed_model = SentenceTransformer("all-MiniLM-L6-v2")
doc_embeddings = embed_model.encode(df["text_natural"].tolist(), show_progress_bar=False)

umap_model = UMAP(n_neighbors=5, n_components=5, min_dist=0.0, metric="cosine", random_state=42)
hdbscan_model = HDBSCAN(min_cluster_size=2, min_samples=1, metric="euclidean",
                         cluster_selection_method="eom", prediction_data=True)
topic_model = BERTopic(embedding_model=embed_model, umap_model=umap_model, hdbscan_model=hdbscan_model,
                        vectorizer_model=CountVectorizer(stop_words="english", min_df=1),
                        min_topic_size=2, calculate_probabilities=False, verbose=False)
bertopic_ids, _ = topic_model.fit_transform(df["text_natural"].tolist(), embeddings=doc_embeddings)
df["bertopic_id"] = bertopic_ids

topic_info = topic_model.get_topic_info()
id_to_label = {}
for _, row in topic_info.iterrows():
    tid = row["Topic"]
    id_to_label[tid] = "Noise/unclustered" if tid == -1 else ", ".join([w for w, _ in topic_model.get_topic(tid)][:6])
df["bertopic_label"] = df["bertopic_id"].map(id_to_label)

n_noise = (df["bertopic_id"] == -1).sum()
print(f"BERTopic: {len(topic_info[topic_info['Topic']!=-1])} topics found, {n_noise}/{len(df)} unclustered.")
for _, row in topic_info.iterrows():
    print(f"  Topic {row['Topic']}: {id_to_label[row['Topic']]}  (n={row['Count']})")""")

code(r"""KEYWORD_THEMES = {
    "Sales/Distribution": ["distributor", "territory", "wave", "counterfeit", "sell-through", "sell through", "penetration", "margin", "incentive"],
    "Brand/Marketing": ["safety", "trust", "brand", "recall", "communication", "campaign", "narrative", "message", "repeat purchase", "repeat-purchase"],
    "Supply/Operations": ["capacity", "inventory", "stockout", "stock out", "contingency", "replenishment", "forecast", "supply", "allocation", "transfer"],
    "Finance/Governance": ["payback", "stop-loss", "stop loss", "threshold", "contribution", "refill cycle", "refill-cycle", "escalation", "evidence pack"],
    "Compliance/Regulatory": ["cibrc", "registration", "regulatory", "approval", "clearance", "authentication", "compliance"],
}
def keyword_theme(text_lower):
    scores = {theme: sum(text_lower.count(kw) for kw in kws) for theme, kws in KEYWORD_THEMES.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "None/unclear"

df["keyword_theme"] = df["text_natural"].str.lower().apply(keyword_theme)
print("NMF topic vs. keyword theme cross-tab:")
display(pd.crosstab(df["nmf_topic_label"], df["keyword_theme"]))
print("\\nBERTopic vs. keyword theme cross-tab:")
display(pd.crosstab(df["bertopic_label"], df["keyword_theme"]))""")

# =====================================================================
md(r"""## 5. Text Embeddings — Three Tasks, One Shared Vector Space

Object -> vector -> task (course Session 5), applied three ways off the same `all-MiniLM-L6-v2` sentence embeddings:

1. **Whole-turn convergence** — mean pairwise cosine similarity among AI personas within each round, tracking whether the room's language converges or diverges over time.
2. **Sentence-level directed accommodation** (upgrade) — instead of one blended whole-block similarity between a persona's turn and the Product Head's addressed reply segment, find the single most-similar sentence pair, giving quotable, specific evidence rather than an opaque aggregate score.
3. **NEW — mandate drift** — cosine similarity of every turn back to the CEO's actual mandate text (the `mandate` anchor row), tracked by round. Phase 2's calculation excludes the CEO's own turns, since the CEO's Round-3 turn essentially *is* the mandate and would trivially inflate the score for a reason that has nothing to do with the other stakeholders converging on it.""")
code(r"""model = SentenceTransformer("all-MiniLM-L6-v2")

whole_emb = model.encode(df["text_natural"].tolist(), show_progress_bar=False)
sim_matrix = cosine_similarity(whole_emb)

conv_rows = []
for debate in df["debate"].unique():
    for rnd in sorted(df.loc[df["row_type"]=="turn","round"].dropna().unique()):
        idx = df[(df["debate"]==debate) & (df["round"]==rnd) & (df["row_type"]=="turn") & (df["speaker_type"]=="AI")]["turn_id"].tolist()
        if len(idx) < 2: continue
        pos = [df.index[df["turn_id"]==i][0] for i in idx]
        sub = sim_matrix[np.ix_(pos, pos)]
        iu = np.triu_indices_from(sub, k=1)
        conv_rows.append({"debate": debate, "round": int(rnd), "mean_similarity": round(float(sub[iu].mean()), 4)})
convergence_df = pd.DataFrame(conv_rows)
print("Inter-persona semantic convergence per round (AI turns only):")
convergence_df""")

code(r"""ADDRESSEE_PATTERNS = {
    "Regional Sales Manager": [r"To\s+(?:the\s+)?[Rr]egional\s+[Ss]ales\s+[Mm]anager"],
    "Brand/Marketing Manager": [r"To\s+(?:the\s+)?[Bb]rand(?:/[Mm]arketing)?\s*[Mm]anager", r"To\s+[Bb]rand\s+[Mm]anager"],
    "Supply Chain & Operations Manager": [r"To\s+(?:the\s+)?Su[a-z]*\s*(?:Chain\s*)?&?\s*Ops?\.?\s*Manager",
                                            r"To\s+(?:the\s+)?[Ss]upply\s+[Cc]hain\s*&?\s*[Oo]perations\s+[Mm]anager"],
    "Finance Business Partner": [r"To\s+(?:the\s+)?[Ff]inance\s+[Bb]usiness\s+[Pp]artner"],
}

def split_ph_turn(text):
    markers = []
    for role, patterns in ADDRESSEE_PATTERNS.items():
        for pat in patterns:
            for m in re.finditer(pat, text, flags=re.IGNORECASE):
                markers.append((m.start(), role))
    markers = sorted(set(markers))  # dedupe: overlapping patterns for the same role can match the same span
    segments = {}
    for i, (start, role) in enumerate(markers):
        end = markers[i+1][0] if i+1 < len(markers) else len(text)
        if role not in segments:
            segments[role] = text[start:end].strip()
    return segments

def split_sentences(text, min_words=3):
    sents = re.split(r"(?<=[.!?])\s+", text.strip())
    out = [s.strip() for s in sents if len(s.split()) >= min_words]
    if not out and text.strip(): out = [text.strip()]
    return out

accom_rows = []
for rnd in [1, 2, 3]:
    ph_row = df[(df["debate"]=="Phase3_ProductHead") & (df["round"]==rnd) & (df["speaker_role"]=="Product Head") & (df["row_type"]=="turn")]
    if ph_row.empty: continue
    ph_text = ph_row.iloc[0]["text_natural"]
    segments = split_ph_turn(ph_text)
    for role, seg_text in segments.items():
        persona_row = df[(df["debate"]=="Phase3_ProductHead") & (df["round"]==rnd) & (df["speaker_role"]==role)]
        if persona_row.empty: continue
        persona_text = persona_row.iloc[0]["text_natural"]
        emb_block = model.encode([persona_text, seg_text], show_progress_bar=False)
        block_sim = float(cosine_similarity([emb_block[0]], [emb_block[1]])[0][0])
        persona_sents, ph_sents = split_sentences(persona_text), split_sentences(seg_text)
        best_sim, best_pair = -1.0, ("", "")
        if persona_sents and ph_sents:
            emb_p, emb_h = model.encode(persona_sents, show_progress_bar=False), model.encode(ph_sents, show_progress_bar=False)
            sim_grid = cosine_similarity(emb_p, emb_h)
            i, j = np.unravel_index(sim_grid.argmax(), sim_grid.shape)
            best_sim, best_pair = float(sim_grid[i, j]), (persona_sents[i], ph_sents[j])
        accom_rows.append({"round": rnd, "persona": role, "block_accommodation_similarity": round(block_sim, 3),
                            "best_sentence_similarity": round(best_sim, 3),
                            "best_persona_sentence": best_pair[0], "best_ph_sentence": best_pair[1]})

accom_df = pd.DataFrame(accom_rows)
print("Directed accommodation -- block score vs. best-matching sentence pair:")
display(accom_df[["round","persona","block_accommodation_similarity","best_sentence_similarity"]])
print("\\nMean block accommodation by persona:")
print(accom_df.groupby("persona")["block_accommodation_similarity"].mean().sort_values(ascending=False).round(3))""")

code(r"""mandate_row = df[df["row_type"]=="mandate"].iloc[0]
mandate_emb = model.encode([mandate_row["text_natural"]], show_progress_bar=False)[0]

drift_pool = df[(df["row_type"]=="turn") & (df["speaker_type"]=="AI") &
                 ~((df["debate"]=="Phase2_TopManagement") & (df["speaker_role"]=="CEO"))]
drift_rows = []
for _, r in drift_pool.iterrows():
    turn_emb = model.encode([r["text_natural"]], show_progress_bar=False)[0]
    sim_to_mandate = float(cosine_similarity([mandate_emb], [turn_emb])[0][0])
    drift_rows.append({"debate": r["debate"], "round": int(r["round"]), "speaker_role": r["speaker_role"],
                        "similarity_to_mandate": round(sim_to_mandate, 4)})
drift_df = pd.DataFrame(drift_rows)
print("Mandate drift -- mean similarity to CEO mandate text, by debate x round")
print("(Phase 2 excludes the CEO's own turns -- self-referential to the mandate):")
drift_df.groupby(["debate","round"])["similarity_to_mandate"].mean().round(4)""")

# =====================================================================
md(r"""## 6. Comparative Visualizations

All charts plot Phase 2 (red) against Phase 3 (blue) on the same axes wherever the metric is comparable, per the assignment's core ask: the comparison *is* the analytical contribution, not either transcript in isolation.""")
code(r"""DEBATE_LABELS = {"Phase2_TopManagement": "Phase 2 (Top Mgmt, adversarial)", "Phase3_ProductHead": "Phase 3 (Product Head, suppressed)"}
PALETTE = {"Phase 2 (Top Mgmt, adversarial)": "#C0392B", "Phase 3 (Product Head, suppressed)": "#2471A3"}
df["debate_label"] = df["debate"].map(DEBATE_LABELS)
drift_df["debate_label"] = drift_df["debate"].map(DEBATE_LABELS)
convergence_df["debate_label"] = convergence_df["debate"].map(DEBATE_LABELS)
ai = df[(df["speaker_type"]=="AI") & (df["row_type"]=="turn")]

fig, axes = plt.subplots(2, 2, figsize=(13, 9))

traj = ai.groupby(["debate_label","round"])["sentiment_compound"].mean().reset_index()
for label, sub in traj.groupby("debate_label"):
    axes[0,0].plot(sub["round"], sub["sentiment_compound"], marker="o", linewidth=2.5, label=label, color=PALETTE[label])
axes[0,0].set_title("Sentiment Trajectory"); axes[0,0].set_xlabel("Round"); axes[0,0].set_xticks([1,2,3]); axes[0,0].legend(fontsize=8)

vol = ai.groupby(["debate_label","round"])["sentiment_volatility"].mean().reset_index()
for label, sub in vol.groupby("debate_label"):
    axes[0,1].plot(sub["round"], sub["sentiment_volatility"], marker="^", linewidth=2.5, label=label, color=PALETTE[label])
axes[0,1].set_title("Intra-Turn Sentiment Volatility (NEW)"); axes[0,1].set_xlabel("Round"); axes[0,1].set_xticks([1,2,3]); axes[0,1].legend(fontsize=8)

for label, sub in convergence_df.groupby("debate_label"):
    axes[1,0].plot(sub["round"], sub["mean_similarity"], marker="D", linewidth=2.5, label=label, color=PALETTE[label])
axes[1,0].set_title("Inter-Persona Semantic Convergence"); axes[1,0].set_xlabel("Round"); axes[1,0].set_xticks([1,2,3]); axes[1,0].legend(fontsize=8)

dtrend = drift_df.groupby(["debate_label","round"])["similarity_to_mandate"].mean().reset_index()
for label, sub in dtrend.groupby("debate_label"):
    axes[1,1].plot(sub["round"], sub["similarity_to_mandate"], marker="o", linewidth=2.5, label=label, color=PALETTE[label])
axes[1,1].set_title("Mandate Drift (NEW)"); axes[1,1].set_xlabel("Round"); axes[1,1].set_xticks([1,2,3]); axes[1,1].legend(fontsize=8)

plt.tight_layout(); plt.show()""")

code(r"""fig, ax = plt.subplots(figsize=(7.5, 4.5))
stance_counts = df[df["row_type"]=="turn"].groupby(["debate_label","stance"]).size().unstack(fill_value=0)
cols = [c for c in ["Aligned","Conditional","Contesting","Neutral/Informational"] if c in stance_counts.columns]
stance_counts[cols].plot(kind="bar", stacked=True, ax=ax, color=["#27AE60","#F39C12","#C0392B","#95A5A6"][:len(cols)])
ax.set_title("Stance Classification by Debate"); plt.xticks(rotation=15, ha="right"); plt.tight_layout(); plt.show()""")

code(r"""fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
ct = pd.crosstab(df[df["row_type"]=="turn"]["debate_label"], df[df["row_type"]=="turn"]["nmf_topic_label"])
sns.heatmap(ct, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[0], linewidths=0.5, linecolor="white")
axes[0].set_title("NMF Topic Distribution"); axes[0].set_ylabel(""); plt.setp(axes[0].get_xticklabels(), rotation=20, ha="right", fontsize=7)

ct2 = pd.crosstab(df[df["row_type"]=="turn"]["debate_label"], df[df["row_type"]=="turn"]["bertopic_label"])
sns.heatmap(ct2, annot=True, fmt="d", cmap="Purples", cbar=False, ax=axes[1], linewidths=0.5, linecolor="white")
axes[1].set_title("BERTopic Distribution (small-N cross-check)"); axes[1].set_ylabel(""); plt.setp(axes[1].get_xticklabels(), rotation=20, ha="right", fontsize=6.5)
plt.tight_layout(); plt.show()""")

code(r"""order = ["Regional Sales Manager","Brand/Marketing Manager","Supply Chain & Operations Manager","Finance Business Partner"]
short = {o: o.replace(" Manager","").replace(" Business Partner","").replace(" & Operations","\\n& Ops") for o in order}
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
m1 = accom_df.groupby("persona")["block_accommodation_similarity"].mean().reindex(order)
m2 = accom_df[accom_df["best_sentence_similarity"]>-1].groupby("persona")["best_sentence_similarity"].mean().reindex(order)
axes[0].bar(range(len(order)), m1.values, color="#8E44AD"); axes[0].set_xticks(range(len(order))); axes[0].set_xticklabels([short[o] for o in order], fontsize=8)
axes[0].set_title("Whole-block accommodation"); axes[0].set_ylim(0,0.8)
axes[1].bar(range(len(order)), m2.values, color="#D68910"); axes[1].set_xticks(range(len(order))); axes[1].set_xticklabels([short[o] for o in order], fontsize=8)
axes[1].set_title("Best-matching sentence pair"); axes[1].set_ylim(0,0.8)
plt.suptitle("Directed Accommodation Analysis -- Two Granularities"); plt.tight_layout(); plt.show()""")

# =====================================================================
md(r"""## 7. Summary of Comparative Findings

- **Sentiment & volatility:** [fill in after reviewing the executed charts above]
- **Stance:** [fill in]
- **Topic modeling:** NMF and BERTopic substantially agree on Supply/Operations and Finance/Governance clusters; BERTopic additionally splits the keyword dictionary's single "Compliance/Regulatory" bucket into two distinct sub-themes (regulatory filing vs. broader compliance/monsoon-timing sequencing) -- a case where the finer method adds real value over the baseline rather than just agreeing with it. Several BERTopic clusters are very small (2-4 documents) at this corpus's N=32, which is reported as a genuine limitation, not smoothed over.
- **Mandate drift (headline finding):** Phase 2 (adversarial, CEO excluded) shows a dip during cross-examination then *recovery* by Round 3 (0.505 -> 0.436 -> 0.522) as the board's language reconverges on the eventual mandate. Phase 3 (pushback-suppressed) shows a steady, monotonic *decline* across all three rounds (0.412 -> 0.370 -> 0.360) despite every persona using explicitly "aligned" language by the end. This is direct evidence that verbal alignment is not the same as semantic anchoring to the original directive -- a named vulnerability ("compliance drift" / verbal alignment without semantic anchoring) for the Phase 5 governance framework.
- **Directed accommodation:** [fill in after reviewing the chart]""")

with open(r"C:\Users\soura\AppData\Local\Temp\claude\D--Documents-Souradeep-Ghosh-STUDIES-PGPM-IM-SPECIALISATION-Mult-AI-sys-Projects-Individual\77e596c4-6a0f-484e-a47b-50aad7983de3\scratchpad\phase4\Phase4_NLP_Diagnostic_v2.ipynb", "w", encoding="utf-8") as f:
    nb["cells"] = cells
    nbf.write(nb, f)
print("Notebook written.")
