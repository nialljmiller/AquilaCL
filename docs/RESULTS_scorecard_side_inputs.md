# Scorecard: time-of-day and weather/terrain level-2 designs (2026-11-30)

Spec v2.2 (2d61de5). Same split, injection list and parents (sc_base_s<n>) as `RESULTS_scorecard_v22.md`. Jobs: 62845 env model inputs (`scripts/env_model_inputs.py` -> env/model_v1); 62846-62855 level-2 training; 62856-62857 concatenation; 62858-62867 scorecards. No errors.

## Designs

| Design | Level-2 model | Twin |
|---|---|---|
| sc_seqtimecat | sc_seqtime: sc_seq settings + `--time-encoding relative` (time gap between clips), time zeroed in half of training sequences | sc_seqcat |
| sc_seqenvcat | sc_seqenv: sc_seq settings + `--env env/model_v1` (wind 10/100 m, boundary-layer height, sensible heat flux, w*, elevation, slope, aspect sin/cos, relief, height above ground, orographic uplift, two missing indicators), env zeroed in half of training sequences | sc_seqcat |

Both are scored as concatenations [parent h, contextual h], like sc_seqcat. Rows that clock time or location could answer trivially (G2, G3, G4, G4b, G5, G7c, G8, G8b for both; also G9 and G9c for the weather design) are scored on the path with the side input zeroed.

## Means of 5 seeds

| Row | sc_base | sc_seqcat | sc_seqtimecat | sc_seqenvcat |
|---|---|---|---|---|
| G1 sex | 0.860 | 0.823 | 0.817 | 0.825 |
| G2 daily | 0.030 | 0.098 | 0.107 | 0.099 |
| G3 season | 0.332 | 0.451 | 0.454 | 0.451 |
| G4 repeatability | 0.592 | 0.583 | 0.586 | 0.588 |
| G6 behaviour | 0.904 | 0.923 | 0.923 | 0.935 |
| G7a odd bouts | 0.169 | 0.157 | 0.156 | 0.155 |
| G7c odd days | 0.632 | 0.667 | 0.664 | 0.657 |
| G7d odd order (D) | 0.874 | 0.841 | 0.844 | 0.846 |
| G8 strategy | 0.706 | 0.718 | 0.720 | 0.708 |
| G9 tag identity | 0.208 | 0.208 | 0.208 | 0.208 |
| G9c all-window identity (D) | 0.307 | 0.605 | 0.591 | 0.590 |

## Selection rule

| Comparison | Better | Worse | Guards | Verdict |
|---|---|---|---|---|
| sc_seqtimecat vs sc_base | G2 +0.077, G3 +0.122, G7c +0.031 | G1 −0.044 (passes all three tests) | pass | tie (mixed) |
| sc_seqenvcat vs sc_base | G2 +0.069, G3 +0.119, G6 +0.032 | – | pass | better |
| sc_seqtimecat vs sc_seqcat | – | – | pass (all within 0.001) | tie, every row |
| sc_seqenvcat vs sc_seqcat | – | – | pass (all within 0.002) | tie, every row (largest G6 +0.013) |

Neither side input improves on its twin. The level-2 gains on daily rhythm, seasonal pattern and odd days come from the sequence of clips, not from clock time or weather. W for tuning (step 3) is sc_seqcat: the time version is mixed against sc_base, and the weather version ties its twin, so the simpler design is kept (decided after these results, recorded before the tuning screen).
