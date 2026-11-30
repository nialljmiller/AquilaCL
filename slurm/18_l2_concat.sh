#!/bin/bash
# Concatenation designs only (scripts/l2_variants.py concat) for seeds 0-4: runs/<CAT>_s<n> from runs/<SEQ>_s<n>.
# Usage: SEQ=sc_seqtime CAT=sc_seqtimecat [SEEDS="0"] sbatch slurm/18_l2_concat.sh  (SEEDS default 0 1 2 3 4)
#SBATCH --account=ai4wy-eap
#SBATCH --partition=gp-1,gp-2
#SBATCH --job-name=aquilacl_l2cat
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/project/ai4wy-eap/nmille39/aquilacl/logs/%x_%j.log
set -euo pipefail
source "$HOME/opt/miniforge3/etc/profile.d/conda.sh"; conda activate aquilacl
ROOT=/project/ai4wy-eap/nmille39/aquilacl
: "${SEQ:?}"; : "${CAT:?}"
cd "$HOME/AquilaCL"
for n in ${SEEDS:-0 1 2 3 4}; do
  python scripts/l2_variants.py concat --seq-run "$ROOT/runs/${SEQ}_s$n" --windows "$ROOT/data_2026-11/windows_v4" \
      --split "$ROOT/results_2026-11/v4/scorecard_split/split.json" --out "$ROOT/runs/${CAT}_s$n"
done
