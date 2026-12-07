#!/bin/bash
# ---------------------------------------------------------------------------
# Figure-retrieval experiment on the U-M Great Lakes cluster (SLURM).
#
# Submit from the repo root:
#     sbatch experiments/figure_retrieval/run_greatlakes.sbatch
# Watch it:
#     squeue -u $USER
#     tail -f experiments/figure_retrieval/logs/<jobid>.out
#
# EDIT the three lines marked "EDIT" before the first run.
# ---------------------------------------------------------------------------
#SBATCH --job-name=fig-retrieval
#SBATCH --account=hafiz1                      # EDIT: your Great Lakes account (see: my_accounts)
#SBATCH --partition=gpu                       # GPU partition (spgpu also works)
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=experiments/figure_retrieval/logs/%j.out

set -euo pipefail

# EDIT: activate your existing environment (pick ONE of these styles)
# (in a batch script, conda.sh must be sourced before "conda activate" works)
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /scratch/hafiz_root/hafiz1/ksathwik/envs/audio_rag

# EDIT (optional): where model weights are cached. Scratch avoids filling your home quota.
export HF_HOME=/scratch/hafiz_root/hafiz1/ksathwik/hf_cache

cd experiments/figure_retrieval
echo "node: $(hostname)  |  GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
python -c "import torch; print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available())"

# Step 1: crop every figure out of the PDFs (CPU, ~1 min)
python extract_figures.py

# Step 2: vision-LLM descriptions (API calls; cached, so finished figures are skipped).
#         If compute nodes have no internet, run this step on a login node instead.
python describe_figures.py

# Step 3: embed with every method, rank, score, write results/ (GPU)
python run_experiment.py

echo "done. Results: experiments/figure_retrieval/results/results.md"
