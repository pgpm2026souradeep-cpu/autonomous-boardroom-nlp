# -*- coding: utf-8 -*-
"""Step 4 (v2): Topic modeling -- NMF (algebraic baseline) + BERTopic (neural,
embedding-based) run side by side and cross-checked against a curated
keyword dictionary. Course-grounded rationale (Session 4): don't trust a
single topic-modeling method by default (Pew Research: keyword matching beat
tuned topic models on 23/24 topics) -- deploy a baseline first (NMF), then
verify against something fancier (BERTopic), and treat disagreement between
them as a finding, not a bug. At N=32 documents, BERTopic's HDBSCAN
clustering step is genuinely at risk of starving -- this script reports
whatever it actually produces, including if that's mostly noise.
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

IN_PATH = r"C:\Users\soura\AppData\Local\Temp\claude\D--Documents-Souradeep-Ghosh-STUDIES-PGPM-IM-SPECIALISATION-Mult-AI-sys-Projects-Individual\77e596c4-6a0f-484e-a47b-50aad7983de3\scratchpad\phase4\Phase4_preprocessed_v2.csv"
OUT_PATH = IN_PATH

df = pd.read_csv(IN_PATH, encoding="utf-8-sig")
df["text_clean_tok"] = df["text_clean_tok"].fillna("")
df["text_natural"] = df["text_natural"].fillna("")

# ============================== NMF ==============================
N_TOPICS = 5
vectorizer = TfidfVectorizer(max_df=0.85, min_df=2)
tfidf = vectorizer.fit_transform(df["text_clean_tok"])
nmf = NMF(n_components=N_TOPICS, random_state=42, init="nndsvda", max_iter=500)
W = nmf.fit_transform(tfidf)  # doc-topic matrix
H = nmf.components_          # topic-term matrix
terms = vectorizer.get_feature_names_out()

topic_labels = []
for k in range(N_TOPICS):
    top_terms = [terms[i] for i in H[k].argsort()[::-1][:6]]
    topic_labels.append(", ".join(top_terms))

df["nmf_topic"] = W.argmax(axis=1)
df["nmf_topic_label"] = df["nmf_topic"].map(lambda k: topic_labels[k])

print("=== NMF topics (top terms) ===")
for k, lbl in enumerate(topic_labels):
    print(f"  Topic {k}: {lbl}")
print()

# ============================== BERTopic ==============================
from sentence_transformers import SentenceTransformer
from bertopic import BERTopic
from hdbscan import HDBSCAN
from umap import UMAP
from sklearn.feature_extraction.text import CountVectorizer as SkCountVectorizer

embed_model = SentenceTransformer("all-MiniLM-L6-v2")
doc_embeddings = embed_model.encode(df["text_natural"].tolist(), show_progress_bar=False)

# Small-N safe parameters: default UMAP n_neighbors=15 and HDBSCAN
# min_cluster_size=10 would collapse everything into noise at N=32.
umap_model = UMAP(n_neighbors=5, n_components=5, min_dist=0.0, metric="cosine", random_state=42)
hdbscan_model = HDBSCAN(min_cluster_size=2, min_samples=1, metric="euclidean",
                         cluster_selection_method="eom", prediction_data=True)

topic_model = BERTopic(
    embedding_model=embed_model,
    umap_model=umap_model,
    hdbscan_model=hdbscan_model,
    vectorizer_model=SkCountVectorizer(stop_words="english", min_df=1),
    min_topic_size=2,
    calculate_probabilities=False,
    verbose=False,
)
bertopic_ids, _ = topic_model.fit_transform(df["text_natural"].tolist(), embeddings=doc_embeddings)
df["bertopic_id"] = bertopic_ids

topic_info = topic_model.get_topic_info()
id_to_label = {}
for _, row in topic_info.iterrows():
    tid = row["Topic"]
    if tid == -1:
        id_to_label[tid] = "Noise/unclustered"
    else:
        words = [w for w, _ in topic_model.get_topic(tid)][:6]
        id_to_label[tid] = ", ".join(words)
df["bertopic_label"] = df["bertopic_id"].map(id_to_label)

n_noise = (df["bertopic_id"] == -1).sum()
n_topics_found = len([t for t in topic_info["Topic"] if t != -1])
print(f"=== BERTopic: {n_topics_found} topics found, {n_noise}/{len(df)} documents unclustered (noise) ===")
for _, row in topic_info.iterrows():
    print(f"  Topic {row['Topic']}: {id_to_label[row['Topic']]}  (n={row['Count']})")
print()

# ============================== Keyword-dictionary crosscheck ==============================
# Each persona's own named KPI/priority vocabulary from Master Prompt A/B,
# used as a cheap, curated validation layer per the course's recommended
# "topic-model exploratorily, then confirm with a dictionary" sequencing.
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


df["keyword_theme"] = df["text_natural"].str.lower().apply(keyword_theme)

print("=== Agreement check: NMF topic vs. keyword theme (cross-tab) ===")
print(pd.crosstab(df["nmf_topic_label"], df["keyword_theme"]))
print()
print("=== Agreement check: BERTopic vs. keyword theme (cross-tab) ===")
print(pd.crosstab(df["bertopic_label"], df["keyword_theme"]))

df.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")
print()
print("Saved:", OUT_PATH)
