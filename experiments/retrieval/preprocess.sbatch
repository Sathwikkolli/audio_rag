#!/bin/bash
# ---------------------------------------------------------------------------
# Step 0 (preprocess.py + check_questions.py) as a small CPU job.
# PyMuPDF table/drawing detection over 21 papers is ~10 min and spawns many
# threads, which is too heavy for the shared login node.
#
# Submit from the repo root:
#     sbatch experiments/retrieval/preprocess.sbatch                  # the 21 papers
#     sbatch experiments/retrieval/preprocess.sbatch --distractors    # the 60 distractors
# ---------------------------------------------------------------------------
#SBATCH --job-name=rag-preprocess
#SBATCH --account=hafiz1
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=experiments/retrieval/logs/%j.out

set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /scratch/hafiz_root/hafiz1/ksathwik/envs/audio_rag

cd experiments/retrieval
python preprocess.py "$@"
if [ $# -eq 0 ]; then
    python check_questions.py     # gold labels only refer to the 21 papers
fi
