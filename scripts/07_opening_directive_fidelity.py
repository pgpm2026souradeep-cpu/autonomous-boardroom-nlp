# -*- coding: utf-8 -*-
"""Step 8: opening-directive fidelity (cross-level, genuinely new).

The existing mandate-drift metric (05_embeddings_v2.py) already checks BOTH
debates against the CEO's Round 3 FINAL Executive Order -- that anchor text
comes out of Phase 2, so Phase 3's similarity to it is already a cross-level
check, not a within-debate one. What's missing is the other half: does
either debate's language also stay anchored to the CEO's ROUND 1 OPENING
directive, the strategic framing stated BEFORE any negotiation happened?
Comparing "fidelity to where the mandate ended up" against "fidelity to
where the CEO started" is a genuinely different question, not a restatement
of mandate drift, and it reuses the exact same embedding methodology and
exclusion logic already defended in the report (same model, same
CEO-self-comparison exclusion for Phase 2).
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

BASE = r"C:\Users\soura\AppData\Local\Temp\claude\D--Documents-Souradeep-Ghosh-STUDIES-PGPM-IM-SPECIALISATION-Mult-AI-sys-Projects-Individual\77e596c4-6a0f-484e-a47b-50aad7983de3\scratchpad\phase4"
IN_PATH = f"{BASE}\\Phase4_preprocessed_v2.csv"
DRIFT_PATH = f"{BASE}\\Phase4_mandate_drift_v2.csv"
OUT_PATH = f"{BASE}\\Phase4_opening_fidelity_v2.csv"

df = pd.read_csv(IN_PATH, encoding="utf-8-sig")
model = SentenceTransformer("all-MiniLM-L6-v2")

opening_row = df[(df["debate"] == "Phase2_TopManagement") & (df["round"] == 1)
                  & (df["speaker_role"] == "CEO") & (df["row_type"] == "turn")].iloc[0]
opening_emb = model.encode([opening_row["text_natural"]], show_progress_bar=False)[0]

# Same pool and same exclusion as the existing mandate-drift metric: every AI
# turn in both debates, excluding Phase 2's own CEO (comparing the CEO's
# opening turn to itself, or to the CEO's own later turns, would trivially
# inflate the number for reasons unrelated to whether OTHER stakeholders'
# language tracks it).
pool = df[(df["row_type"] == "turn") & (df["speaker_type"] == "AI") &
          ~((df["debate"] == "Phase2_TopManagement") & (df["speaker_role"] == "CEO"))].copy()

rows = []
for _, r in pool.iterrows():
    turn_emb = model.encode([r["text_natural"]], show_progress_bar=False)[0]
    sim = float(cosine_similarity([opening_emb], [turn_emb])[0][0])
    rows.append({"debate": r["debate"], "round": int(r["round"]), "speaker_role": r["speaker_role"],
                 "similarity_to_opening_directive": round(sim, 4)})
open_df = pd.DataFrame(rows)
open_df.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")

by_round_open = open_df.groupby(["debate", "round"])["similarity_to_opening_directive"].mean().round(4)
print("=== Similarity to CEO's ROUND 1 OPENING directive, by debate x round ===")
print(by_round_open)
print()

mandate_df = pd.read_csv(DRIFT_PATH, encoding="utf-8-sig")
by_round_mandate = mandate_df.groupby(["debate", "round"])["similarity_to_mandate"].mean().round(4)
print("=== (existing) Similarity to CEO's ROUND 3 FINAL mandate, by debate x round ===")
print(by_round_mandate)

# ---- chart: opening-directive fidelity vs mandate fidelity, side by side ----
DEBATE_LABELS = {"Phase2_TopManagement": "Phase 2 (Top Mgmt, adversarial)",
                  "Phase3_ProductHead": "Phase 3 (Product Head, suppressed)"}
PALETTE = {"Phase 2 (Top Mgmt, adversarial)": "#C0392B", "Phase 3 (Product Head, suppressed)": "#2471A3"}

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)

for debate, label in DEBATE_LABELS.items():
    sub = open_df[open_df["debate"] == debate].groupby("round")["similarity_to_opening_directive"].mean().reset_index()
    axes[0].plot(sub["round"], sub["similarity_to_opening_directive"], marker="o", linewidth=2.5, label=label, color=PALETTE[label])
axes[0].set_title("Fidelity to CEO's Round 1\nOPENING directive")
axes[0].set_xlabel("Round"); axes[0].set_ylabel("Mean cosine similarity")
axes[0].set_xticks([1, 2, 3]); axes[0].grid(alpha=0.3)

for debate, label in DEBATE_LABELS.items():
    sub = mandate_df[mandate_df["debate"] == debate].groupby("round")["similarity_to_mandate"].mean().reset_index()
    axes[1].plot(sub["round"], sub["similarity_to_mandate"], marker="o", linewidth=2.5, label=label, color=PALETTE[label])
axes[1].set_title("Fidelity to CEO's Round 3\nFINAL mandate (existing metric)")
axes[1].set_xlabel("Round"); axes[1].set_xticks([1, 2, 3]); axes[1].grid(alpha=0.3)

handles, labels_ = axes[0].get_legend_handles_labels()
fig.legend(handles, labels_, loc="upper center", bbox_to_anchor=(0.5, 1.1), ncol=2, fontsize=9, frameon=False)
fig.suptitle("Fig 12. Cross-Level Fidelity: Opening Directive vs. Final Mandate", y=1.18, fontsize=12)
fig.tight_layout()
out_fig = f"{BASE}\\figures_v2\\fig12_opening_directive_fidelity.png"
fig.savefig(out_fig, dpi=200, bbox_inches="tight")
print("\nSaved chart:", out_fig)
