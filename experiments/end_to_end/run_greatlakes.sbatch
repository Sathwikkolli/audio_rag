#!/bin/bash
# ---------------------------------------------------------------------------
# End-to-end eval of the live RAG (run_eval.py) as a small CPU job.
# Builds the live index first if chroma_db/ does not exist yet (build_index.py,
# needs experiments/retrieval/work/blocks.json), then asks every question.
# Groq calls need the internet; Great Lakes compute nodes have outbound access.
#
# Submit from the repo root:
#     sbatch experiments/end_to_end/run_greatlakes.sbatch
# Stopped by Groq's daily token limit? Submit again the next day: it resumes.
# ---------------------------------------------------------------------------
#SBATCH --job-name=rag-e2e-eval
#SBATCH --account=hafiz1
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=experiments/end_to_end/logs/%j.out

set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /scratch/hafiz_root/hafiz1/ksathwik/envs/audio_rag

export HF_HOME=/scratch/hafiz_root/hafiz1/ksathwik/hf_cache
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

if [ ! -d chroma_db ]; then
    python -m audio_rag.rag.build_index
fi
cd experiments/end_to_end
python run_eval.py
