#!/bin/bash
# ---------------------------------------------------------------------------
# Retrieval benchmark (run_benchmark.py) on one GPU.
# Needs work/blocks.json first (preprocess.sbatch).
#
# Submit from the repo root:
#     sbatch experiments/retrieval/run_greatlakes.sbatch
# Watch it:
#     squeue -u $USER
#     tail -f experiments/retrieval/logs/<jobid>.out
# ---------------------------------------------------------------------------
#SBATCH --job-name=rag-retrieval
#SBATCH --account=hafiz1
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=experiments/retrieval/logs/%j.out

set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /scratch/hafiz_root/hafiz1/ksathwik/envs/audio_rag

# Models (BGE-base, BGE-M3, bge-reranker-v2-m3) are already in the scratch cache.
export HF_HOME=/scratch/hafiz_root/hafiz1/ksathwik/hf_cache
export HF_HUB_OFFLINE=1

nvidia-smi --query-gpu=name,memory.total --format=csv
cd experiments/retrieval
python run_benchmark.py "$@"
