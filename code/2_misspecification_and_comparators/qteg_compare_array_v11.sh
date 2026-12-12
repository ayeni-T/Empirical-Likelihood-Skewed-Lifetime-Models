#!/bin/bash
#SBATCH --job-name=QTEG_CMP_v11
# Edit the account and partition below for your cluster.
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --array=0-43
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=16:00:00
#SBATCH --output=logs/cmp_%A_%a.out
#SBATCH --error=logs/cmp_%A_%a.err

# v11 comparator study (review round of December 2026), 44 blocks:
#   11 designs (same as the paper) x n in {15, 30, 50, 100}, 5,000 replications each,
#   same data seeds as v9/v10, so every dataset is identical to the paper's.
#   python QTEG_JEL_compare_v11.py --list   shows block -> design, n
# Expected about 2-3 h per block on one core (profile EL dominates). Checkpoints every
# 250 replications; resubmitting a block resumes from its checkpoint.
#
# Submit from the folder that contains this script:   sbatch qteg_compare_array_v11.sh

WORKDIR="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$WORKDIR"
mkdir -p "$WORKDIR/logs" "$WORKDIR/results"

QTEG_ENV="${QTEG_ENV:-$HOME/qteg_env_v8}"   # reuse the v8 environment
module load miniconda3/25.5.1
eval "$(conda shell.bash hook)"
conda activate "$QTEG_ENV"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

echo "Block:   ${SLURM_ARRAY_TASK_ID}   Job: ${SLURM_JOB_ID}   Node: $(hostname)"
echo "CPU:     $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
echo "Python:  $CONDA_PREFIX/bin/python    Started: $(date)"

"$CONDA_PREFIX/bin/python" "$WORKDIR/QTEG_JEL_compare_v11.py" --block ${SLURM_ARRAY_TASK_ID}

echo "Block ${SLURM_ARRAY_TASK_ID} completed at $(date)"
