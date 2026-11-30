# Scorecard: combined level-2 design and clip-order controls (2026-11-30)

Spec v2.1, same split and injection list as `RESULTS_scorecard_baseline.md`. Code 3ff34a0 (`scripts/l2_variants.py`, `slurm/16_l2_variants.sh`). Jobs: 62808 built the designs, 62809–62813 scored sc_seqcat, 62814 scored the controls. No errors.

## sc_seqcat: [parent h, contextual h]

**Design.** sc_seqcat_s<n> concatenates the sc_base_s<n> window embedding with the sc_seq_s<n> contextual embedding. Each block is divided by its mean row norm over the training birds. No new training. The rows that change the input (G6, G9b, G7) re-run sc_seq_s<n> and concatenate in the same way.

| Row | Goal | sc_base | sc_seq | sc_seqcat | Rule (seqcat vs base) |
|---|---|---|---|---|---|
| G1 | Sex, AUC | 0.860 | 0.797 | 0.823 | tie (−0.037, under 2 × sd) |
| G2 | Daily rhythm, circular R² | 0.030 | 0.087 | 0.098 | **better** |
| G3 | Seasonal pattern, circular R² | 0.332 | 0.431 | 0.451 | **better** |
| G4 | Repeatability across years | 0.592 | 0.567 | 0.583 | tie |
| G6 | Behaviour from acceleration alone | 0.904 | 0.913 | 0.923 | tie (+0.019, under 0.03) |
| G7a | Odd bouts | 0.169 | 0.149 | 0.157 | tie |
| G7c | Odd days, AUC | 0.632 | 0.674 | 0.667 | **better** |
| G8 | Movement strategy (suspended) | 0.706 | 0.727 | 0.718 | tie |
| G9 | Identity, balanced accuracy (lower is better) | 0.310 | 0.582 | 0.604 | **worse** |
| G10 | Guard rails | – | all fail | +0.003 to +0.013 | **all pass** |

Descriptive rows for sc_seqcat:
- G1b sex, continuous / scheduled: 0.85 / 0.80.
- G7d odd order: 0.84. The values for sc_base and sc_seq are 0.87 and 0.75.
- G8b bird groups, min Jaccard: 0.82–0.89 at the best k.
- G8c largest stable K: 2–3.
- G9b recording mode: 1.00.

Overall rule verdict: "tie" (mixed). The design is better on three rows and passes every guard rail, but is worse on identity.

## Clip-order controls (sc_seq models, rows G2 and G3 only; mean of 5 seeds)

| Input to the level-2 model | G2 daily | G3 season |
|---|---|---|
| sc_base (no level 2) | 0.030 | 0.332 |
| Real order (sc_seq) | 0.087 | 0.431 |
| Shuffled within (day, window format) | 0.043 | 0.471 |
| Blank: every h set to the bird's mean h | −0.02 | 0.15 |

**Reading:**
- **Recording structure alone** (format and timing, no content: blank) predicts no time of day. The daily-rhythm gain is therefore not read from the recording pattern.
- **Clip order.** About 0.044 of the 0.057 daily gain disappears when the order within the day is shuffled. Most of the gain comes from where behaviour falls in the day's sequence, not from the day's mix of behaviours.
- **Season** comes from what the day contains, not from its order: shuffling slightly raises G3.
- **Remaining blocker: identity.** Day-scale context makes individual birds about twice as recognisable (G9 0.31 → 0.60).
