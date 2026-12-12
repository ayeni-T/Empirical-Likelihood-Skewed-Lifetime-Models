#!/bin/bash
#SBATCH --job-name=QTEG_JEL_v9
# Edit the account and partition below for your cluster.
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --array=0-53
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=10:00:00
#SBATCH --output=logs/qteg_%A_%a.out
#SBATCH --error=logs/qteg_%A_%a.err

# v9: 54 blocks (expected 30 min to 2 h each; about 60 CPU hours in total)
#     same seeds as v8, so alpha/beta results reproduce v8 exactly
#     54 blocks = 9 designs x 6 sample sizes (15, 20, 30, 50, 100, 200)
#     python QTEG_JEL_Arctic_v9.py --list   shows block -> design, n
# Each block: 5,000 replications, all three nominal levels on the same datasets.
# One CPU and single-threaded BLAS so the timing study is clean.
# A block that is stopped resumes from its last checkpoint when resubmitted.
#
# Submit from the folder that contains this script:   sbatch qteg_jel_array_v9.sh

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

"$CONDA_PREFIX/bin/python" "$WORKDIR/QTEG_JEL_Arctic_v9.py" --block ${SLURM_ARRAY_TASK_ID}

echo "Block ${SLURM_ARRAY_TASK_ID} completed at $(date)"
