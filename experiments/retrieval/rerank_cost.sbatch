#!/bin/bash
# ---------------------------------------------------------------------------
# rerank_cost.py on CPU only: how fast is each reranker where the live chat runs?
# Needs work/blocks.json and the embedding cache from run_benchmark.py.
#
# Submit from the repo root:
#     sbatch experiments/retrieval/rerank_cost.sbatch
# ---------------------------------------------------------------------------
#SBATCH --job-name=rag-rerank-cost
#SBATCH --account=hafiz1
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=experiments/retrieval/logs/%j.out

set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /scratch/hafiz_root/hafiz1/ksathwik/envs/audio_rag

export HF_HOME=/scratch/hafiz_root/hafiz1/ksathwik/hf_cache
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

lscpu | grep "Model name"
cd experiments/retrieval
python rerank_cost.py
