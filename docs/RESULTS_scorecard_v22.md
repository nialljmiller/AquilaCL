# Scorecard v2.2 rescore: sc_base, sc_seq, sc_seqcat (2026-11-30)

Spec v2.2 (commit 2d61de5). Same split, injection list and models as `RESULTS_scorecard_seqcat.md`; only the identity rows changed. Jobs 62830–62844 rescored the 15 runs into `scorecard/<run>_v22`; job 62828 scored v2.1 G9 on the clip-order controls into `scorecard/sc_seq_controls_g9`. No errors.

## Identity rows (mean of 5 seeds)

| Design | G9 tag identity, still windows, context-free path (selection, lower is better) | G9c all-window identity on the design's h (descriptive) |
|---|---|---|
| Reference (handcrafted) | 0.157 | – |
| sc_base | 0.208 | 0.307 |
| sc_seq | 0.208 | 0.581 |
| sc_seqcat | 0.208 | 0.605 |

G9 is identical for the three designs by construction: for a level-2 design the context-free path is its parent window embedding, which is sc_base_s<n>. G9 can therefore only separate designs that change the level-1 encoder; it does not judge level-2 designs against their parent.

## Selection rule (v2.2 cards only, baseline sc_base)

| Row | sc_seq − sc_base | sc_seqcat − sc_base |
|---|---|---|
| G1 sex | −0.064 tie (bird CI excludes 0, under 2 × sd) | −0.037 tie (bird CI excludes 0, under 2 × sd) |
| G2 daily | +0.057 **better** | +0.068 **better** |
| G3 season | +0.099 **better** | +0.118 **better** |
| G4 repeatability | −0.025 tie | −0.009 tie |
| G6 behaviour | +0.010 tie | +0.019 tie |
| G7a odd bouts | −0.021 tie | −0.012 tie |
| G7c odd days | +0.042 **better** | +0.035 **better** |
| G8 strategy (suspended) | tie | tie |
| G9 tag identity | 0 tie | 0 tie |
| G10 guard rails | all five fail (−0.056 to −0.099) | all pass (+0.003 to +0.013) |
| **Verdict** | tie (guards fail) | **better** |

sc_seqcat is the first design to beat sc_base under the rule. The sex row is the one to watch: both level-2 designs are lower, and the bird bootstrap excludes zero, but the seed spread keeps it a tie.

## Where level-2 identity comes from (v2.1 G9, all windows, mean of 5 seeds)

| Input to the level-2 model | Identity |
|---|---|
| Real order (sc_seq) | 0.58 |
| Shuffled within (day, window format) | 0.62 |
| Blank (every h = the bird's mean h) | 0.99 (uninformative: the input itself is a per-bird constant) |

Shuffling the order inside a day does not lower identity. The extra identity of the level-2 embedding therefore comes from pooling the content of a bird's day, not from the order of its windows. Whether that day-level signature is behaviour or tag effects summed over a day cannot be decided from these numbers; this is why G9c is descriptive and tag identity is measured on still windows.
