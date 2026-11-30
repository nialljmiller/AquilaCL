#!/bin/bash
# Derived level-2 designs and controls (scripts/l2_variants.py) for seeds 0-4 of a seq variant, on one H200:
#   runs/<CAT>_s<n>   concatenation design [parent h, contextual h]
#   runs/<SHUF>_s<n>  control: parent stream shuffled within (day, format), returned to the original rows
#   runs/<BLANK>_s<n> control: parent h replaced by the bird's mean h
# Usage: SEQ=sc_seq CAT=sc_seqcat SHUF=sc_seqshuf BLANK=sc_seqblank sbatch slurm/16_l2_variants.sh
#SBATCH --account=ai4wy-eap
#SBATCH --partition=gp-1,gp-2
#SBATCH --job-name=aquilacl_l2var
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=03:00:00
#SBATCH --output=/project/ai4wy-eap/nmille39/aquilacl/logs/%x_%j.log
set -euo pipefail
source "$HOME/opt/miniforge3/etc/profile.d/conda.sh"; conda activate aquilacl
ROOT=/project/ai4wy-eap/nmille39/aquilacl
: "${SEQ:?}"; : "${CAT:?}"; : "${SHUF:?}"; : "${BLANK:?}"
W=$ROOT/data_2026-11/windows_v4
SPLIT=$ROOT/results_2026-11/v4/scorecard_split/split.json
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
cd "$HOME/AquilaCL"
for n in 0 1 2 3 4; do
  S=$ROOT/runs/${SEQ}_s$n
  python scripts/l2_variants.py concat --seq-run "$S" --windows "$W" --split "$SPLIT" --out "$ROOT/runs/${CAT}_s$n"
  python scripts/l2_variants.py shuffle --seq-run "$S" --windows "$W" --out "$ROOT/runs/${SHUF}_s$n" --device cuda --seed $n
  python scripts/l2_variants.py blank --seq-run "$S" --windows "$W" --out "$ROOT/runs/${BLANK}_s$n" --device cuda --seed $n
done
echo "== done $(date)"
