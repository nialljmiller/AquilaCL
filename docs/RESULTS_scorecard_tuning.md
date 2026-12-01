# Scorecard: tuning the level-2 combined design (2026-11-30 to 2026-12-01)

Spec v2.2. W = sc_seqcat (see `RESULTS_scorecard_side_inputs.md`). Every variant changes one setting of the sc_seq level-2 model (parent sc_base_s<n>), is concatenated like sc_seqcat, and is scored into `scorecard/<run>_v22`.

## One-seed screen (seed 0; declared before results)

Screen score: +1 for each selection row better than sc_seqcat_s0 by at least the row's minimum effect, −1 for each worse by that much; a guard drop over 0.02 disqualifies (`scripts/screen_scorecards.py`). Noise check: the time and weather designs, which tie their twin over five seeds, screened −1 and 0.

| Variant | Setting | Jobs (train, concat, score) | Score | Rows past the minimum effect |
|---|---|---|---|---|
| long | `--steps 60000` | 62908, 62909, 62910 | +1 | G3 +0.025 |
| L1024 | `--max-len 1024` | 62902, 62903, 62904 | 0 | – |
| big | `--d-model 512 --layers 6` | 62905, 62906, 62907 | 0 | G2 −0.023, G3 +0.022 |
| mask | `--mask-min 0.3 --mask-max 0.5` | 62911, 62912, 62913 | 0 | – |
| L256 | `--max-len 256` | 62899, 62900, 62901 | −1 | G3 −0.029 |

No variant was disqualified. Second place was a three-way tie; the tie-break (sum over selection rows of difference / minimum effect) was added after the screen and before more seeds: L1024 +2.4, mask +1.9, big +0.8. Top two: long and L1024.

## Five seeds (seeds 1–4: jobs 62938–62955)

| Variant vs sc_seqcat | Rows | Guards | Verdict |
|---|---|---|---|
| sc_seqlongcat | all tie (largest: G1 −0.017, G3 +0.010) | all within 0.002 | tie |
| sc_seqL1024cat | all tie (largest: G3 +0.018, G1 −0.012) | all within 0.001 | tie |

No tuning is adopted. The design taken to the locked birds is the untuned sc_seqcat (512-clip context, 256 wide, 4 layers, 30 000 steps, mask 15–30 %). Within the range screened, the level-2 results are insensitive to context length, model size, training length and mask rate.
