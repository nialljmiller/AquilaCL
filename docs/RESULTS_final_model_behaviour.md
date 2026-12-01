# Behaviour outputs of the final model (2026-12-01)

Final model: sc_seqcat_s0 = [sc_base_s0 window embedding, sc_seq_s0 contextual embedding] (see `RESULTS_scorecard_final.md`). Twin: sc_base_s0 (same encoder without the level-2 context). Both went through the existing pipeline (states → sub-states → analysis, budgets, demography, flight, anomaly). All outputs are under `results_2026-11/v4/` on AI4WY; the per-bird table is `final_output_2026-12-01/birds.csv` (`scripts/final_pack.py`). Jobs 62985–62989 (sc_base_s0), 62998–63011 (sc_seqcat_s0 and joint jobs); failures and reruns are listed at the end.

## Behaviour states

| | sc_base_s0 | sc_seqcat_s0 |
|---|---|---|
| Rule-chosen K (search from K=2) | 2: ground, flight (min Jaccard 0.98) | **3**: flight, quiet ground, active ground (Jaccard 0.98, 0.77, 0.75) |
| Forced K=2, ground sub-states | ground not split (best k=2 Jaccard 0.65) | **ground splits in two** (Jaccard 0.86, 0.89); same split as the K=3 states |
| Flight sub-states | not split | split, but by recording mode (1.0: 100 % GPS, continuous; 1.1: 10 % GPS, scheduled) → **recording format, not behaviour** |
| Search from K=6 | no K meets the rule (fallback K=10) | no K meets the rule (fallback K=7) |
| Continuous-mode flight bout types | none stable (K=1) | none stable (K=1) |

**Quiet vs active ground** (sc_seqcat_s0):

| | quiet ground | active ground |
|---|---|---|
| Windows | 0.96 M | 1.34 M |
| Median VeDBA | 0.004 g | 0.017–0.019 g |
| Median body roll | about −5° | about −27° to −29° |
| GPS on the window | 0 % | about 10 % |
| Share of ground windows by solar hour | 60–70 % at 19–06 h, 20 % at 12–14 h | the rest |
| Scheduled short vs full windows | 0.43 vs 0.49 of ground | – |
| Per-bird share of ground | 3–59 % (all 92 birds have both) | – |

The diel cycle and the presence in every bird, together with equal shares in short and full scheduled windows, point to a behavioural split (resting or roosting posture vs daytime perched activity), not a recording artefact. Continuous-mode ground windows are never "quiet" (continuous mode starts on movement). Names are interpretation; the numbers above are what was measured.

## Time budgets (bird is the unit; month-balanced, 95 % CI over birds)

| | sc_base_s0 | sc_seqcat_s0 |
|---|---|---|
| Flight incl. bout time, h/day | 2.09 [1.97, 2.21] | 2.18 [2.06, 2.30] |
| Female − male flight, h/day (permutation within deployment year) | −0.20, p 0.05, Holm 0.10 | −0.20, p 0.07, Holm 0.14 |
| Quiet / active ground, h/day (bird means, final model) | – | 11.4 / 10.5 |

Night hours of most birds are filled from the population (tags rarely record 20–05 h), so quiet/active ground hours at night are not group-comparable. Flight hours barely depend on this. The migrant-vs-young contrast is one confounded comparison (deployment day AUC 1.0) and is not testable.

## Sex, age, groups

| Test (bird level, grouped CV, permutation nulls) | sc_base_s0 | sc_seqcat_s0 |
|---|---|---|
| Sex from mean h within states, AUC | 0.85 | 0.78 |
| Sex from deployment variables alone (floor) / handcrafted | 0.48 / 0.42 | same |
| Sex from state shares alone, bird-month AUC | 0.50 | 0.60 (p 0.025) |
| h adds to deployment variables for sex (dAUC) | +0.33, p 0.0005 | +0.29, p 0.0005 |
| Young-tagged vs not: h adds to deployment variables (dAUC) | −0.06 (nothing) | −0.09 (nothing) |
| Young birds, same months year 1 → year 2 (6 birds) | flight share 0.28 → 0.57 | active ground 0.47 → 0.24 (5 of 6 down, p 0.06); flight 0.29 → 0.58 |
| Female − male along flight axis 1 (turning + climbing vs straight) | +0.031, p 0.004 (Holm 0.11) | +0.030, p 0.023 (Holm 0.62) |

Sex is carried by the embedding, not by state shares: females and males spend the same share of windows in each state (p 0.28–0.96). Young-bird and migrant groups remain separated by deployment variables alone, so the embedding cannot test them. The year-1 → year-2 change is 6 birds and not significant.

## Odd behaviour (anomaly stage; injected odd units, AUC against clean units of the same hosts)

| Injection | sc_base_s0 | sc_seqcat_s0 |
|---|---|---|
| Bout with a novel behaviour mix (content) | recall 0.35, AUC 0.91 | **recall 0.53, AUC 0.95** |
| Bout from another bird, same mix (identity control) | 0.04, AUC 0.69 | 0.08, AUC 0.80 |
| Bout windows shuffled (sequence) | 0.48, AUC 0.85 | 0.57, AUC 0.86 |
| Bout reversed | 0.02, AUC 0.56 | 0.03, AUC 0.56 |
| Day from another season | 0.20, AUC 0.78 | **0.30, AUC 0.83** |
| Day from another bird | 0.05, AUC 0.66 | 0.07, AUC 0.72 |
| Clean false-positive rate (bouts, days) | 0.008–0.011 | 0.010–0.012 |

Bout- and day-level odd-unit detection improves with the final model; part of the bout gain is bird identity (the identity control also rises). **Window-level flags of the final model are not usable**: the top 1 % of windows is 51 times enriched in single-window recording segments (2.4 times for sc_base_s0), a recording-format effect.

## Recording format in the final model

The final model encodes recording mode almost perfectly (scorecard G9b 1.00 vs 0.93). In flight, its second principal axis is a recording-format axis (sensitivity_k ρ 0.82, acc_samples ρ 0.63, 33 % between birds). Any use of its embedding across recording modes must stratify by mode, as the budgets, flight and anomaly stages do.

## What did not change

Flight is a continuum (no stable bout or flight types); the female wingbeat-frequency control stays null in this tag data; the yearly-repeatability goal is data-limited (18 non-locked and 5 locked birds with enough multi-year data; final-model AUC 0.57 vs handcrafted 0.64 on the 18).

## Runs, failures and superseded outputs

- 62990/62991 failed: the concatenation run had no `orientation.json` (fix cbaf04c; file added to sc_seqcat_s0..4).
- 63001 failed: analysis needed `loss.csv` (fix 10f5f26: M1 skipped for derived runs).
- 63004/63005 failed: flight and anomaly need K=2 states; rerun on a forced K=2 fit (63006 → 63010, 63011).
- `budgets_sc_seqcat_s0` (63002) is INVALID (it read the K=3 states as K=2); use `budgets_sc_seqcat_s0_k2forced`.
- `budgets.py` names K=6 states after the r6 run: the K=6 sections of the new budgets are mislabelled; only K=2 and sub-state parts are used here.
- Partial directories of the failed runs (`analysis_sc_seqcat_s0_k2`, `flight_scbase_scseqcat`, `anomaly_scbase_scseqcat`) are kept and superseded.
