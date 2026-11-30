#!/bin/bash
# Level-2 environment model inputs (scripts/env_model_inputs.py) from the env.py join output.
# Usage: FEATURES=<env features dir> OUT=<new dir> sbatch slurm/17_env_model_inputs.sh
#SBATCH --account=ai4wy-eap
#SBATCH --partition=gp-1,gp-2
#SBATCH --job-name=aquilacl_envin
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/project/ai4wy-eap/nmille39/aquilacl/logs/%x_%j.log
set -euo pipefail
source "$HOME/opt/miniforge3/etc/profile.d/conda.sh"; conda activate aquilacl
: "${FEATURES:?}"; : "${OUT:?}"
cd "$HOME/AquilaCL"
python scripts/env_model_inputs.py --features "$FEATURES" --out "$OUT"
