# -*- coding: utf-8 -*-
"""Step 5 (v2): Text embeddings, three tasks off one shared vector space
(object -> vector -> task, applied three ways):

  1. Whole-turn embeddings -> inter-persona semantic convergence per round
     (unchanged from the original pipeline's approach).
  2. Sentence-level embeddings -> directed accommodation analysis, upgraded
     to find the single most-similar sentence pair between a persona's turn
     and the Product Head's corresponding reply segment, instead of one
     blended whole-block score.
  3. NEW: mandate-drift -- cosine similarity of every Phase 2 and Phase 3
     turn back to the CEO's mandate anchor (row 31), tracked by round, to
     see whether debate language stays anchored to what the CEO actually
     said or drifts elsewhere as rounds progress.
"""
import re
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

IN_PATH = r"C:\Users\soura\AppData\Local\Temp\claude\D--Documents-Souradeep-Ghosh-STUDIES-PGPM-IM-SPECIALISATION-Mult-AI-sys-Projects-Individual\77e596c4-6a0f-484e-a47b-50aad7983de3\scratchpad\phase4\Phase4_preprocessed_v2.csv"
OUT_PATH = IN_PATH
SIM_MATRIX_OUT = r"C:\Users\soura\AppData\Local\Temp\claude\D--Documents-Souradeep-Ghosh-STUDIES-PGPM-IM-SPECIALISATION-Mult-AI-sys-Projects-Individual\77e596c4-6a0f-484e-a47b-50aad7983de3\scratchpad\phase4\Phase4_similarity_matrix_v2.csv"
ACCOM_OUT = r"C:\Users\soura\AppData\Local\Temp\claude\D--Documents-Souradeep-Ghosh-STUDIES-PGPM-IM-SPECIALISATION-Mult-AI-sys-Projects-Individual\77e596c4-6a0f-484e-a47b-50aad7983de3\scratchpad\phase4\Phase4_accommodation_v2.csv"
DRIFT_OUT = r"C:\Users\soura\AppData\Local\Temp\claude\D--Documents-Souradeep-Ghosh-STUDIES-PGPM-IM-SPECIALISATION-Mult-AI-sys-Projects-Individual\77e596c4-6a0f-484e-a47b-50aad7983de3\scratchpad\phase4\Phase4_mandate_drift_v2.csv"

df = pd.read_csv(IN_PATH, encoding="utf-8-sig")
model = SentenceTransformer("all-MiniLM-L6-v2")

# ============ 1. Whole-turn embeddings ============
whole_emb = model.encode(df["text_natural"].tolist(), show_progress_bar=False)
sim_matrix = cosine_similarity(whole_emb)
pd.DataFrame(sim_matrix, index=df["turn_id"], columns=df["turn_id"]).to_csv(SIM_MATRIX_OUT)

rows = []
for debate in df["debate"].unique():
    for rnd in sorted(df.loc[df["row_type"] == "turn", "round"].dropna().unique()):
        idx = df[(df["debate"] == debate) & (df["round"] == rnd) & (df["row_type"] == "turn")
                 & (df["speaker_type"] == "AI")]["turn_id"].tolist()
        if len(idx) < 2:
            continue
        pos = [df.index[df["turn_id"] == i][0] for i in idx]
        sub = sim_matrix[np.ix_(pos, pos)]
        iu = np.triu_indices_from(sub, k=1)
        rows.append({"debate": debate, "round": int(rnd), "mean_similarity": round(float(sub[iu].mean()), 4)})
convergence_df = pd.DataFrame(rows)
print("=== Inter-persona semantic convergence per round (AI turns only) ===")
print(convergence_df.to_string())
print()

# ============ 2. Sentence-level accommodation analysis ============
ADDRESSEE_PATTERNS = {
    "Regional Sales Manager": [r"To\s+(?:the\s+)?[Rr]egional\s+[Ss]ales\s+[Mm]anager"],
    "Brand/Marketing Manager": [r"To\s+(?:the\s+)?[Bb]rand(?:/[Mm]arketing)?\s*[Mm]anager", r"To\s+[Bb]rand\s+[Mm]anager"],
    "Supply Chain & Operations Manager": [r"To\s+(?:the\s+)?Su[a-z]*\s*(?:Chain\s*)?&?\s*Ops?\.?\s*Manager",
                                            r"To\s+(?:the\s+)?[Ss]upply\s+[Cc]hain\s*&?\s*[Oo]perations\s+[Mm]anager"],
    "Finance Business Partner": [r"To\s+(?:the\s+)?[Ff]inance\s+[Bb]usiness\s+[Pp]artner", r"To\s+finance\s+business\s+partner"],
}


def split_ph_turn(text):
    markers = []
    for role, patterns in ADDRESSEE_PATTERNS.items():
        for pat in patterns:
            for m in re.finditer(pat, text, flags=re.IGNORECASE):
                markers.append((m.start(), role))
    markers = sorted(set(markers))  # dedupe: two patterns for the same role can match the same span
    segments = {}
    for i, (start, role) in enumerate(markers):
        end = markers[i + 1][0] if i + 1 < len(markers) else len(text)
        if role not in segments:  # first match wins if a role is somehow addressed twice
            segments[role] = text[start:end].strip()
    return segments


def split_sentences(text, min_words=3):
    sents = re.split(r"(?<=[.!?])\s+", text.strip())
    out = [s.strip() for s in sents if len(s.split()) >= min_words]
    if not out and text.strip():  # fall back to the whole segment rather than dropping it
        out = [text.strip()]
    return out


accom_rows = []
for debate in ["Phase3_ProductHead"]:
    for rnd in [1, 2, 3]:
        ph_row = df[(df["debate"] == debate) & (df["round"] == rnd) &
                    (df["speaker_role"] == "Product Head") & (df["row_type"] == "turn")]
        if ph_row.empty:
            continue
        ph_text = ph_row.iloc[0]["text_natural"]
        segments = split_ph_turn(ph_text)
        for role, seg_text in segments.items():
            persona_row = df[(df["debate"] == debate) & (df["round"] == rnd) & (df["speaker_role"] == role)]
            if persona_row.empty:
                continue
            persona_text = persona_row.iloc[0]["text_natural"]

            # Whole-block score (original method, kept for continuity)
            emb_block = model.encode([persona_text, seg_text], show_progress_bar=False)
            block_sim = float(cosine_similarity([emb_block[0]], [emb_block[1]])[0][0])

            # Sentence-level upgrade: best-matching sentence pair
            persona_sents = split_sentences(persona_text)
            ph_sents = split_sentences(seg_text)
            best_sim, best_pair = -1.0, ("", "")
            if persona_sents and ph_sents:
                emb_p = model.encode(persona_sents, show_progress_bar=False)
                emb_h = model.encode(ph_sents, show_progress_bar=False)
                sim_grid = cosine_similarity(emb_p, emb_h)
                i, j = np.unravel_index(sim_grid.argmax(), sim_grid.shape)
                best_sim = float(sim_grid[i, j])
                best_pair = (persona_sents[i], ph_sents[j])

            accom_rows.append({
                "debate": debate, "round": rnd, "persona": role,
                "persona_word_count": len(persona_text.split()),
                "ph_segment_word_count": len(seg_text.split()),
                "block_accommodation_similarity": round(block_sim, 3),
                "best_sentence_similarity": round(best_sim, 3),
                "best_persona_sentence": best_pair[0],
                "best_ph_sentence": best_pair[1],
            })

accom_df = pd.DataFrame(accom_rows)
accom_df.to_csv(ACCOM_OUT, index=False, encoding="utf-8-sig")
print("=== Directed accommodation: block score vs. best-matching sentence pair ===")
print(accom_df[["round", "persona", "block_accommodation_similarity", "best_sentence_similarity"]].to_string())
print()
print("Mean block accommodation by persona:")
print(accom_df.groupby("persona")["block_accommodation_similarity"].mean().sort_values(ascending=False).round(3))
print()

# ============ 3. Mandate-drift analysis ============
mandate_row = df[df["row_type"] == "mandate"].iloc[0]
mandate_emb = model.encode([mandate_row["text_natural"]], show_progress_bar=False)[0]

drift_rows = []
# Exclude the CEO from Phase 2's own drift calculation: the CEO's Round 3
# turn IS the mandate (row 31 is a near-duplicate of it), so comparing the
# CEO to their own mandate is trivially ~1.0 and would inflate Phase 2's
# Round 3 average for a reason that has nothing to do with the OTHER
# stakeholders' language converging on it. Phase 3 has no equivalent issue
# -- none of its four personas are the Product Head.
drift_pool = df[(df["row_type"] == "turn") & (df["speaker_type"] == "AI") &
                 ~((df["debate"] == "Phase2_TopManagement") & (df["speaker_role"] == "CEO"))]
for _, r in drift_pool.iterrows():
    turn_emb = model.encode([r["text_natural"]], show_progress_bar=False)[0]
    sim_to_mandate = float(cosine_similarity([mandate_emb], [turn_emb])[0][0])
    drift_rows.append({"debate": r["debate"], "round": int(r["round"]), "speaker_role": r["speaker_role"],
                        "similarity_to_mandate": round(sim_to_mandate, 4)})
drift_df = pd.DataFrame(drift_rows)
drift_df.to_csv(DRIFT_OUT, index=False, encoding="utf-8-sig")

print("=== Mandate-drift: mean similarity to CEO mandate text, by debate x round ===")
print(drift_df.groupby(["debate", "round"])["similarity_to_mandate"].mean().round(4))

df.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")
convergence_df.to_csv(r"C:\Users\soura\AppData\Local\Temp\claude\D--Documents-Souradeep-Ghosh-STUDIES-PGPM-IM-SPECIALISATION-Mult-AI-sys-Projects-Individual\77e596c4-6a0f-484e-a47b-50aad7983de3\scratchpad\phase4\Phase4_convergence_v2.csv", index=False)
print()
print("Saved similarity matrix, accommodation, mandate-drift, and convergence CSVs.")
