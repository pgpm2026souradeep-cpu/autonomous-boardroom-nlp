# -*- coding: utf-8 -*-
"""Step 6 (v2): Comparative visualizations, Phase 2 vs Phase 3, covering the
four required technique categories plus the three new metrics (sentiment
volatility, dual topic models, mandate-drift)."""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", font_scale=1.0)

BASE = r"C:\Users\soura\AppData\Local\Temp\claude\D--Documents-Souradeep-Ghosh-STUDIES-PGPM-IM-SPECIALISATION-Mult-AI-sys-Projects-Individual\77e596c4-6a0f-484e-a47b-50aad7983de3\scratchpad\phase4"
OUTDIR = os.path.join(BASE, "figures_v2")
os.makedirs(OUTDIR, exist_ok=True)

df = pd.read_csv(os.path.join(BASE, "Phase4_preprocessed_v2.csv"), encoding="utf-8-sig")
accom = pd.read_csv(os.path.join(BASE, "Phase4_accommodation_v2.csv"), encoding="utf-8-sig")
drift = pd.read_csv(os.path.join(BASE, "Phase4_mandate_drift_v2.csv"), encoding="utf-8-sig")
conv = pd.read_csv(os.path.join(BASE, "Phase4_convergence_v2.csv"), encoding="utf-8-sig")

DEBATE_LABELS = {"Phase2_TopManagement": "Phase 2 (Top Mgmt, adversarial)",
                  "Phase3_ProductHead": "Phase 3 (Product Head, suppressed)"}
PALETTE = {"Phase 2 (Top Mgmt, adversarial)": "#C0392B", "Phase 3 (Product Head, suppressed)": "#2471A3"}
df["debate_label"] = df["debate"].map(DEBATE_LABELS)
drift["debate_label"] = drift["debate"].map(DEBATE_LABELS)
conv["debate_label"] = conv["debate"].map(DEBATE_LABELS)
ai = df[(df["speaker_type"] == "AI") & (df["row_type"] == "turn")]

# ---- Fig 1: Sentiment trajectory ----
fig, ax = plt.subplots(figsize=(7, 4.5))
traj = ai.groupby(["debate_label", "round"])["sentiment_compound"].mean().reset_index()
for label, sub in traj.groupby("debate_label"):
    ax.plot(sub["round"], sub["sentiment_compound"], marker="o", linewidth=2.5, label=label, color=PALETTE[label])
ax.set_xticks([1, 2, 3]); ax.set_xlabel("Round"); ax.set_ylabel("Mean VADER sentiment (compound)")
ax.set_title("Fig 1. Sentiment Trajectory by Round \u2014 AI Turns Only")
ax.legend(loc="lower right", fontsize=8); ax.axhline(0, color="grey", linewidth=0.8, linestyle=":")
plt.tight_layout(); plt.savefig(f"{OUTDIR}/fig1_sentiment_trajectory.png", dpi=150); plt.close()

# ---- Fig 2: Stance distribution ----
fig, ax = plt.subplots(figsize=(7.5, 4.5))
stance_counts = df[df["row_type"] == "turn"].groupby(["debate_label", "stance"]).size().unstack(fill_value=0)
cols = [c for c in ["Aligned", "Conditional", "Contesting", "Neutral/Informational"] if c in stance_counts.columns]
stance_counts[cols].plot(kind="bar", stacked=True, ax=ax, color=["#27AE60", "#F39C12", "#C0392B", "#95A5A6"][:len(cols)])
ax.set_ylabel("Number of turns"); ax.set_xlabel(""); ax.set_title("Fig 2. Stance Classification by Debate")
plt.xticks(rotation=15, ha="right"); ax.legend(title="Stance", fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUTDIR}/fig2_stance_distribution.png", dpi=150); plt.close()

# ---- Fig 3: Conditionality density trend ----
fig, ax = plt.subplots(figsize=(7, 4.5))
cond = ai.groupby(["debate_label", "round"])["conditionality_density"].mean().reset_index()
for label, sub in cond.groupby("debate_label"):
    ax.plot(sub["round"], sub["conditionality_density"], marker="s", linewidth=2.5, label=label, color=PALETTE[label])
ax.set_xticks([1, 2, 3]); ax.set_xlabel("Round"); ax.set_ylabel("Conditional-marker density (per 100 words)")
ax.set_title("Fig 3. Conditionality Density by Round \u2014 AI Turns Only")
ax.legend(loc="upper right", fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUTDIR}/fig3_conditionality_trend.png", dpi=150); plt.close()

# ---- Fig 4: NEW -- Sentiment volatility trend (mixed appreciation+pushback) ----
fig, ax = plt.subplots(figsize=(7, 4.5))
vol = ai.groupby(["debate_label", "round"])["sentiment_volatility"].mean().reset_index()
for label, sub in vol.groupby("debate_label"):
    ax.plot(sub["round"], sub["sentiment_volatility"], marker="^", linewidth=2.5, label=label, color=PALETTE[label])
ax.set_xticks([1, 2, 3]); ax.set_xlabel("Round"); ax.set_ylabel("Intra-turn sentiment volatility\n(max clause score - min clause score)")
ax.set_title("Fig 4. Intra-Turn Sentiment Volatility \u2014 Mixed Appreciation + Pushback")
ax.legend(loc="best", fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUTDIR}/fig4_sentiment_volatility.png", dpi=150); plt.close()

# ---- Fig 5: NMF topic distribution heatmap ----
fig, ax = plt.subplots(figsize=(8, 4))
ct = pd.crosstab(df[df["row_type"] == "turn"]["debate_label"], df[df["row_type"] == "turn"]["nmf_topic_label"])
sns.heatmap(ct, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax, linewidths=0.5, linecolor="white")
ax.set_title("Fig 5. NMF Topic Distribution by Debate"); ax.set_ylabel(""); ax.set_xlabel("Topic (top terms)")
plt.xticks(rotation=20, ha="right", fontsize=7)
plt.tight_layout(); plt.savefig(f"{OUTDIR}/fig5_nmf_topic_heatmap.png", dpi=150); plt.close()

# ---- Fig 6: BERTopic distribution heatmap (cross-check) ----
fig, ax = plt.subplots(figsize=(9, 4))
ct2 = pd.crosstab(df[df["row_type"] == "turn"]["debate_label"], df[df["row_type"] == "turn"]["bertopic_label"])
sns.heatmap(ct2, annot=True, fmt="d", cmap="Purples", cbar=False, ax=ax, linewidths=0.5, linecolor="white")
ax.set_title("Fig 6. BERTopic Distribution by Debate (small-N cross-check)"); ax.set_ylabel(""); ax.set_xlabel("Topic (top terms)")
plt.xticks(rotation=20, ha="right", fontsize=6.5)
plt.tight_layout(); plt.savefig(f"{OUTDIR}/fig6_bertopic_heatmap.png", dpi=150); plt.close()

# ---- Fig 7: Inter-persona semantic convergence ----
fig, ax = plt.subplots(figsize=(7, 4.5))
for label, sub in conv.groupby("debate_label"):
    ax.plot(sub["round"], sub["mean_similarity"], marker="D", linewidth=2.5, label=label, color=PALETTE[label])
ax.set_xticks([1, 2, 3]); ax.set_xlabel("Round"); ax.set_ylabel("Mean pairwise cosine similarity")
ax.set_title("Fig 7. Inter-Persona Semantic Convergence by Round")
ax.legend(loc="best", fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUTDIR}/fig7_interpersona_similarity.png", dpi=150); plt.close()

# ---- Fig 8: NEW -- Mandate drift ----
fig, ax = plt.subplots(figsize=(7, 4.5))
dtrend = drift.groupby(["debate_label", "round"])["similarity_to_mandate"].mean().reset_index()
for label, sub in dtrend.groupby("debate_label"):
    ax.plot(sub["round"], sub["similarity_to_mandate"], marker="o", linewidth=2.5, label=label, color=PALETTE[label])
ax.set_xticks([1, 2, 3]); ax.set_xlabel("Round"); ax.set_ylabel("Mean cosine similarity to CEO's mandate text")
ax.set_title("Fig 8. Mandate Drift by Round\n(Phase 2 excludes the CEO's own turns -- self-referential)")
ax.legend(loc="best", fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUTDIR}/fig8_mandate_drift.png", dpi=150); plt.close()

# ---- Fig 9: Accommodation -- block vs. sentence-level (Phase 3) ----
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
order = ["Regional Sales Manager", "Brand/Marketing Manager", "Supply Chain & Operations Manager", "Finance Business Partner"]
short = {o: o.replace(" Manager", "").replace(" Business Partner", "").replace(" & Operations", "\n& Ops") for o in order}
m1 = accom.groupby("persona")["block_accommodation_similarity"].mean().reindex(order)
m2 = accom[accom["best_sentence_similarity"] > -1].groupby("persona")["best_sentence_similarity"].mean().reindex(order)
axes[0].bar(range(len(order)), m1.values, color="#8E44AD")
axes[0].set_xticks(range(len(order))); axes[0].set_xticklabels([short[o] for o in order], fontsize=8)
axes[0].set_ylabel("Mean similarity"); axes[0].set_title("Whole-block accommodation\n(original method)"); axes[0].set_ylim(0, 0.8)
axes[1].bar(range(len(order)), m2.values, color="#D68910")
axes[1].set_xticks(range(len(order))); axes[1].set_xticklabels([short[o] for o in order], fontsize=8)
axes[1].set_ylabel("Mean similarity"); axes[1].set_title("Best-matching sentence pair\n(sentence-level upgrade)"); axes[1].set_ylim(0, 0.8)
plt.suptitle("Fig 9. Directed Accommodation Analysis \u2014 Two Granularities")
plt.tight_layout(); plt.savefig(f"{OUTDIR}/fig9_accommodation.png", dpi=150); plt.close()

# ---- Fig 10: Turn length trajectory ----
fig, ax = plt.subplots(figsize=(7, 4.5))
wc = ai.groupby(["debate_label", "round"])["word_count"].mean().reset_index()
for label, sub in wc.groupby("debate_label"):
    ax.plot(sub["round"], sub["word_count"], marker="^", linewidth=2.5, label=f"{label} (AI turns)", color=PALETTE[label])
ph = df[(df["speaker_role"] == "Product Head") & (df["row_type"] == "turn")]
ax.plot(ph["round"], ph["word_count"], marker="*", markersize=14, linewidth=2, linestyle="--",
        label="Product Head (human turns)", color="#17A589")
ax.set_xticks([1, 2, 3]); ax.set_xlabel("Round"); ax.set_ylabel("Mean word count")
ax.set_title("Fig 10. Turn Length by Round")
ax.legend(loc="best", fontsize=7)
plt.tight_layout(); plt.savefig(f"{OUTDIR}/fig10_turn_length.png", dpi=150); plt.close()

print("Figures saved to:", OUTDIR)
print(sorted(os.listdir(OUTDIR)))
