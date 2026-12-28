# -*- coding: utf-8 -*-
"""Step 2 (v2): Per-technique preprocessing.

Course rule being applied: "preprocessing must match the destination model"
(Session 3). One blanket cleaning pass for the whole pipeline is wrong --
VADER and sentence embeddings want natural text (punctuation/casing carry
real signal); NMF wants a cleaned, lemmatized bag-of-words matrix.

So this step produces TWO parallel text columns on the same 32-row table:
  - text_natural   : lightly normalized only (unicode quotes/dashes ->
                      ascii-safe equivalents so downstream regex/string
                      matching is reliable), casing and punctuation intact.
                      Used by: VADER, stance rules, embeddings.
  - text_clean_tok : lowercased, stopwords removed, lemmatized, joined
                      back to a string. Used by: NMF (TF-IDF), the
                      keyword-dictionary crosscheck.
"""
import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

for pkg in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    try:
        nltk.data.find(f"tokenizers/{pkg}") if "punkt" in pkg else nltk.data.find(f"corpora/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)

IN_XLSX = r"C:\Users\soura\AppData\Local\Temp\claude\D--Documents-Souradeep-Ghosh-STUDIES-PGPM-IM-SPECIALISATION-Mult-AI-sys-Projects-Individual\77e596c4-6a0f-484e-a47b-50aad7983de3\scratchpad\phase4\Phase4_NLP_Input_v2.xlsx"
OUT_CSV = r"C:\Users\soura\AppData\Local\Temp\claude\D--Documents-Souradeep-Ghosh-STUDIES-PGPM-IM-SPECIALISATION-Mult-AI-sys-Projects-Individual\77e596c4-6a0f-484e-a47b-50aad7983de3\scratchpad\phase4\Phase4_preprocessed_v2.csv"

df = pd.read_excel(IN_XLSX, sheet_name="Transcripts")

UNICODE_MAP = {
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2014": " - ", "\u2013": "-", "\u2264": "<=", "\u2265": ">=",
    "\u2192": "->", "\u2014": "-",
}

def normalize_natural(text):
    for k, v in UNICODE_MAP.items():
        text = text.replace(k, v)
    text = re.sub(r"\s+", " ", text).strip()
    return text

STOP = set(stopwords.words("english"))
LEMM = WordNetLemmatizer()
# Domain terms that are meaningful signal, not noise -- keep them even if
# short/common, since NMF needs them to separate topics like "finance"
# from "sales" from "operations".
KEEP_EVEN_IF_STOP = {"not", "no", "before", "until", "if"}

def clean_tokenize(text):
    text = normalize_natural(text).lower()
    text = re.sub(r"[^a-z0-9\s<>=%.]", " ", text)  # keep <=, >=, %, . for numeric KPI mentions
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

df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

print("Saved:", OUT_CSV)
print(df[["turn_id", "speaker_role", "row_type", "word_count", "clean_word_count"]].to_string())
print()
print("=== Sample natural vs clean (row 24, Finance R2) ===")
sample = df[df["turn_id"] == 24].iloc[0]
print("NATURAL:", sample["text_natural"][:200])
print("CLEAN  :", sample["text_clean_tok"][:200])
