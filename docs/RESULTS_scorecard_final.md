# Scorecard: final, locked birds (2026-12-01)

Spec v2.2, `--final`: the 20 locked birds (never used in training, search scoring or design choice) are the test set; bird-level rows fit on the 72 non-locked birds and score once on the locked birds. Run once, never rerun. Designs: sc_base (current recipe) and sc_seqcat (winner of steps 1–3, untuned), 5 seeds each. Jobs 62961–62970, no errors. Outputs: `scorecard/<run>_final_v22`.

| Row | Goal | sc_base | sc_seqcat | Reference (handcrafted) | Floor (nuisance) | Rule |
|---|---|---|---|---|---|---|
| G1 | Sex, AUC | 0.840 | 0.822 | 0.606 | 0.475 | tie (−0.018) |
| G1b | Sex, continuous / scheduled (D) | 0.89 / 0.86 | 0.83 / 0.86 | – | – | – |
| G2 | Daily rhythm, circular R² | 0.059 | 0.142 | 0.006 | 0.004 | **better** (+0.083) |
| G3 | Seasonal pattern, circular R² | 0.299 | 0.444 | 0.047 | 0.279 | **better** (+0.146) |
| G4 | Repeatability across years (D in final) | 0.510 | 0.497 | 0.558 | – | – |
| G5 | Lifetime, young birds (D) | 1.000 | 1.000 | 1.000 | – | – |
| G6 | Behaviour from acceleration alone | 0.907 | 0.925 | 0.785 | – | tie (+0.018) |
| G7a | Odd bouts | 0.177 | 0.167 | 0.068 | – | tie |
| G7c | Odd days, AUC | 0.652 | 0.686 | 0.592 | – | tie (+0.034; bird CI touches 0) |
| G7d | Odd order (D) | 0.849 | 0.830 | 0.846 | – | – |
| G8 | Movement strategy (D: floor 1.0, explained by nuisance) | 0.733 | 0.733 | 0.548 | 1.000 | – |
| G9 | Tag identity, still windows (lower is better) | 0.113 | 0.113 | 0.119 | – | tie (identical by construction) |
| G9c | All-window identity (D) | 0.187 | 0.403 | 0.240 | – | – |
| G9b | Recording mode from acceleration (D) | 0.927 | 1.000 | 0.861 | – | – |
| G10 | Guard rails (speed, climb, VeDBA, tilt, wingbeat) | 0.961, 0.911, 0.976, 0.962, 0.361 | 0.972, 0.926, 0.979, 0.966, 0.364 | – | – | all pass (+0.003 to +0.015) |

**Verdict: sc_seqcat better than sc_base on the locked birds**, on daily rhythm and seasonal pattern, with every guard rail passing. Odd days, better in search (+0.035), is +0.034 here but its bird bootstrap reaches 0 with 20 birds, so it is a tie. Sex is lower by 0.018 (tie; in search −0.037). G8b and G8c are not scored in final mode. Still-window tag identity on the locked birds (0.113) is at the handcrafted level (0.119).
