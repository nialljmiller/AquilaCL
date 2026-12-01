# Paper handoff: what an agent finishing the paper needs (2026-12-01)

This brief is for an agent taking over the manuscript. It says where everything is, what the results support, what they do not support, and the rules that apply. Read it fully before editing the paper.

## 1. The paper

- **Working draft:** "Contrastive Eagles: a framework for unsupervised behavioural ecology from high-resolution GPS telemetry". Authors Niall J. Miller, Ellen Aikens, Bryan Bedrosian. LaTeX, Wiley template (`main.tex`, `sample.bib`, `figures/`).
- **Where the draft is:** a zip on Nill's Mac, `~/Downloads/Contrastive_Eagles.zip` (25 Nov 2026). It is not in this repository. Ask Nill for it if you cannot read that path.
- **State of the draft:** it describes the FIRST pipeline (called GoldenEAI). That pipeline used 1-hour GPS-only windows, 68 tabular features, a BiGRU SimCLR encoder, K-means with k = 8 and a "territorial score", and many of its sections are marked "REWORK COMPLETELY". The current work (this repository, AquilaCL) replaced that pipeline. Nill is happy for the methods and results to be rewritten from the current work.
- **What can be kept from the draft:** the study description, the collaborator and data-access text, and the framing questions (sequence context and time scale, diel and seasonal validation, sex differences).
- **Errors in the draft that must not survive:**
  - It says "34 young (tagged as nestlings or migrants)". The reference data give 19 young-tagged birds and 20 migrant-flagged birds, with no overlap, so migrant does not mean young.
  - Its male/female difference at day of year 100–150 coincides with the continuous-recording season and is likely a recording artefact.
  - The territorial score uses degrees.

## 2. Data and study (verified facts)

- **Data:** LifeTrack Golden Eagle, Bighorn Basin, Wyoming (Movebank). e-obs GPS–accelerometer tags. The data owners are Aikens and Bedrosian.
- **Birds:** 94 bird directories, 92 with usable windows, 5.5 million 10-second accelerometer windows (`windows_v4`). Sex is known for 89 birds (41 female, 48 male). 19 birds were tagged young (16 nestling, 1 fledgling, 1 hatch-year, 1 chick), and 20 carry a migrant flag.
- **Recording design:** this drives most of the caveats below.
  - Scheduled bursts arrive about every 5 minutes for most birds.
  - A continuous mode with 1 Hz GPS is triggered by movement: the bird is faster than 5 m/s at onset in 91% of bouts, and bouts are capped near 15 minutes.
  - Tags record almost nothing from about 20:00 to 05:00 local time.
  - Scheduled bursts are the unbiased time sample. Continuous mode over-samples flight.
- **Migrants:** migrant-flagged birds summer far north (15 of 20 go more than 1,000 km north) and winter in the basin.
- **Confounding:** deployment cohort, age, migrant flag and deployment month are entangled. Young-tagged and migrant groups are separated by deployment variables alone (AUC 0.97–1.0), so no behavioural model can test them in this design.
- **Details:** `docs/RESULTS_stage7.md`, `docs/RESULTS_stage6_demography.md`, and the vega room `golden-eagle` (`knowledge.md`).

## 3. Method (current)

1. **Level 1:** a SimCLR encoder on 10-second accelerometer windows (plus GPS channels where present), giving a 128-dimensional h. The recipe is ±60° yaw augmentation and 4 birds per batch (run `sc_base`, 5 seeds, trained on 62 training birds). Design and history: `docs/DESIGN.md`, `docs/RESULTS_stage4_r4-r6.md`, `docs/RESULTS_r7.md`.
2. **Level 2:** a masked-token transformer over each bird's time-ordered h stream (512-window crops, rotary position). The final design concatenates both, [window h, contextual h], each block scaled by its mean norm (`sc_seqcat`). Code: `src/aquilacl/seq.py`, `scripts/l2_variants.py`.
3. **Model selection** used a pre-registered goal scorecard: `docs/SCORECARD_spec.md` v2.2.
   - **Split:** 62 training birds, 12 search birds and 20 locked birds.
   - **Repeats:** 5 seeds per design.
   - **When a difference counts:** it exceeds 2 × the paired seed sd, it exceeds the row's minimum effect, and its bird-bootstrap CI excludes 0.
   - **Guard rails:** kinematic guard rails.
   - **Changes after results were seen:** these are recorded in the spec's change log and in the results documents. Report them as such.
4. **Behaviour stages** on the embedding: states (GMM with a fixed bird-bootstrap stability rule), sub-states, time budgets from the scheduled stream, demography, flight continuum and bouts, anomaly detection with injected faults and odd units. Code: `src/aquilacl/{states,substates,analysis,budgets,demography,flight,anomaly}.py`.

## 4. Results the paper can state (with their source)

| Claim | Numbers | Source |
|---|---|---|
| The level-2 context design beats the window encoder on daily rhythm and seasonal pattern, confirmed on the 20 locked birds | daily R² 0.059 → 0.142, seasonal 0.299 → 0.444; guards pass; other rows tie | `RESULTS_scorecard_final.md` |
| Sex is encoded at bird level | AUC 0.82–0.84 (locked); deployment variables alone 0.47; handcrafted 0.61 | `RESULTS_scorecard_final.md`, `RESULTS_final_model_behaviour.md` |
| Behaviour from acceleration alone | mean one-vs-rest AUC 0.93 vs handcrafted 0.78 | `RESULTS_scorecard_final.md` |
| Time of day and weather/terrain inputs add nothing over the sequence itself | tie with the twin on every row | `RESULTS_scorecard_side_inputs.md` |
| Results do not depend on level-2 size or context within the tested range | no tuning variant beats the untuned design | `RESULTS_scorecard_tuning.md` |
| Ground splits into quiet and active ground with the context model (not with the window model) | stable (Jaccard 0.86/0.89); quiet = 60–70% of ground at night vs 20% at midday; present in all 92 birds | `RESULTS_final_model_behaviour.md` |
| Daily time budget | flight about 2.1–2.2 h/day (month-balanced, CI ±0.12); quiet ground 11.4 h, active ground 10.5 h (night hours partly filled from the population) | `RESULTS_final_model_behaviour.md`, `RESULTS_stage7.md` |
| Flight is a continuum | no stable flight-bout types or flight states | same |
| Odd bouts and odd days are detected better with context | novel-mix bouts AUC 0.91 → 0.95; other-season days 0.78 → 0.83 | same |
| Female–male difference in flight hours | −0.2 h/day, not significant | same |

## 5. What the results do NOT support (keep out of the paper, or state as a limitation)

- **Age, migrant and resident comparisons:** not testable. Groups are separated by deployment variables alone. The young-bird year 1 → year 2 change involves 6 birds and is not significant.
- **Movement-strategy groups and "cultures":** the strategy labels are fully predicted by deployment (nuisance floor AUC 1.0).
- **Yearly repeatability:** only 18 non-locked and 5 locked birds have enough multi-year data. The model is below the handcrafted measures on it.
- **Individual identity:**
  - On still windows the embedding identifies birds no better than handcrafted measures do (0.11 vs 0.12 balanced accuracy, locked birds).
  - The context model identifies birds about twice as well over all windows, from day-level content. Whether that is behaviour or tag effect is undecided.
- **Recording mode:** the final model encodes recording mode almost perfectly. Its flight sub-split and its window-level anomaly flags are recording-format effects. Any comparison across recording modes must be stratified.
- **Female wingbeat frequency:** the positive control (females should flap slower) is null in this tag data.

## 6. Figures and tables available (AI4WY, `/project/ai4wy-eap/nmille39/aquilacl/results_2026-11/v4/`)

- Final per-bird table and README: `final_output_2026-12-01/`.
- State figures (profiles, diel, seasonal, transitions, age, sex): `analysis_sc_seqcat_s0_k3/` (`index.md` lists every figure).
- Budgets figures: `budgets_sc_seqcat_s0_k2forced/` (`monthly_budget.png`, `diel.png`, `monthly_substates.png`).
- Flight continuum: `flight_scbase_scseqcat_v2/`.
- Anomaly lists and blind inspection sheets: `anomaly_scbase_scseqcat_v2/`.
- Scorecards: `scorecard/<run>_v22`, and `scorecard/<run>_final_v22` (locked birds).
- The draft's old figures (`figures/` in the zip) come from the first pipeline and should be replaced.

## 7. Rules for any agent working on this

- **Never delete anything** on any machine, the cluster included. Add new files only.
- **No coordinates or nest locations** in the repository, the paper, figures or any outside service. Bird IDs stay on the cluster. Data are never committed.
- **Authorship:** commits as Niall Miller only, with no AI attribution or co-author lines.
- **Separate claims from caveats:** state limitations plainly. The pre-registered scorecard and its post-hoc changes must be reported honestly.
- **Questions for the data owners (Aikens, Bedrosian), not for guessing:**
  - the exact recording trigger;
  - the ages of migrant-flagged and unflagged birds;
  - any ground-truth behaviour labels.
- **AI4WY access:** via `ssh vega` then `ssh ai4wy`, with `module load slurm/ai4wy/25.05`. Write only under `/project/ai4wy-eap/nmille39/aquilacl`. Never write into `/project/ai4wy-eap/nmille39/GoldenEAI`.
- **Project status and history:** vega room `golden-eagle` (`~/agent-share/projects/golden-eagle/{knowledge,status}.md`).

## 8. Open items before submission (Nill's decisions)

- Whether to report the level-2 model as the main method, or the window encoder with the level-2 model as an extension.
- Whether to name the quiet and active ground states as rest/roost and perched activity. The names are interpretation.
- The target journal. The template is Wiley.
- Confirmation from the data owners on the points in section 7.
