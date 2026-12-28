# -*- coding: utf-8 -*-
"""Step 9: leave-one-out robustness check on the headline mandate-drift claim.

The claim as reported: Phase 2 dips then RECOVERS by Round 3 (0.505 -> 0.436
-> 0.522), while Phase 3 declines WITHOUT recovery across all three rounds
(0.412 -> 0.370 -> 0.360). Both trajectories are means over a handful of
turns per round (this corpus's whole point is that it's small), so before
leaning on this as the report's central piece of evidence, check whether the
qualitative SHAPE of each trajectory (recovers vs. does not recover) survives
if any single turn is dropped from the calculation -- not just whether the
point estimates look clean.

No new chart. This strengthens an existing claim rather than adding one.
"""
import itertools
import numpy as np
import pandas as pd

BASE = r"C:\Users\soura\AppData\Local\Temp\claude\D--Documents-Souradeep-Ghosh-STUDIES-PGPM-IM-SPECIALISATION-Mult-AI-sys-Projects-Individual\77e596c4-6a0f-484e-a47b-50aad7983de3\scratchpad\phase4"
drift = pd.read_csv(f"{BASE}\\Phase4_mandate_drift_v2.csv", encoding="utf-8-sig")


def recovers(r1, r2, r3):
    """Phase 2's claimed shape: dips into R2, then R3 ends higher than R2
    (a genuine recovery move), regardless of whether R3 clears R1."""
    return (r2 < r1) and (r3 > r2)


def declines_without_recovery(r1, r2, r3):
    """Phase 3's claimed shape: every round lower than the one before it,
    no round where the trend reverses."""
    return (r2 < r1) and (r3 < r2)


def leave_one_out(debate_df, pattern_fn):
    """For each round, drop one turn at a time (one combination per round,
    holding the other two rounds at their full mean) and check whether the
    3-round pattern still holds under every single-turn omission, checked
    round by round so a turn is never dropped from more than one round at
    once."""
    rounds = sorted(debate_df["round"].unique())
    by_round_vals = {r: debate_df.loc[debate_df["round"] == r, "similarity_to_mandate"].tolist() for r in rounds}
    full_means = {r: np.mean(by_round_vals[r]) for r in rounds}
    total, held = 0, 0
    for drop_round in rounds:
        vals = by_round_vals[drop_round]
        if len(vals) < 2:
            continue  # can't leave one out of a single-turn round
        for i in range(len(vals)):
            trial_means = dict(full_means)
            remaining = vals[:i] + vals[i + 1:]
            trial_means[drop_round] = np.mean(remaining)
            ordered = [trial_means[r] for r in rounds]
            total += 1
            held += int(pattern_fn(*ordered))
    return held, total


p2 = drift[drift["debate"] == "Phase2_TopManagement"]
p3 = drift[drift["debate"] == "Phase3_ProductHead"]

held2, total2 = leave_one_out(p2, recovers)
held3, total3 = leave_one_out(p3, declines_without_recovery)

full_p2 = p2.groupby("round")["similarity_to_mandate"].mean().round(4)
full_p3 = p3.groupby("round")["similarity_to_mandate"].mean().round(4)

print("Full-sample means:")
print("  Phase 2:", full_p2.to_dict(), "-> recovers:", recovers(*full_p2.tolist()))
print("  Phase 3:", full_p3.to_dict(), "-> declines without recovery:", declines_without_recovery(*full_p3.tolist()))
print()
print(f"Phase 2 'dip then recover' pattern: holds in {held2}/{total2} leave-one-turn-out trials "
      f"({held2/total2*100:.0f}%)")
print(f"Phase 3 'declines, never recovers' pattern: holds in {held3}/{total3} leave-one-turn-out trials "
      f"({held3/total3*100:.0f}%)")

out = pd.DataFrame([
    {"phase": "Phase 2 (Top Mgmt, adversarial)", "claimed_pattern": "dips into R2, recovers by R3",
     "leave_one_out_trials": total2, "trials_preserving_pattern": held2, "pct_preserved": round(held2/total2*100, 1)},
    {"phase": "Phase 3 (Product Head, suppressed)", "claimed_pattern": "declines every round, never recovers",
     "leave_one_out_trials": total3, "trials_preserving_pattern": held3, "pct_preserved": round(held3/total3*100, 1)},
])
out.to_csv(f"{BASE}\\Phase4_mandate_drift_robustness_v2.csv", index=False)
print("\nSaved:", f"{BASE}\\Phase4_mandate_drift_robustness_v2.csv")
