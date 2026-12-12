#!/bin/bash
#SBATCH --job-name=qteg_is
# Edit the account and partition below for your cluster.
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --array=0-65
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=logs/is_%A_%a.out
#SBATCH --error=logs/is_%A_%a.err

# v11 interval-score run (review round of December 2026): the paper's 95% intervals,
#   5,000 replications per block, same data seeds as v9/v10 (identical datasets).
# Interval score and one-sided miss rates, 66 blocks (11 designs x 6 n), about 5 min per block.
# Submit from the folder that contains this script:   sbatch qteg_iscore_array_v11.sh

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

"$CONDA_PREFIX/bin/python" "$WORKDIR/QTEG_JEL_iscore_v11.py" --block ${SLURM_ARRAY_TASK_ID}

echo "Block ${SLURM_ARRAY_TASK_ID} completed at $(date)"
