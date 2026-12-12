#!/bin/bash
#SBATCH --job-name=QTEG_JEL_v10
# Edit the account and partition below for your cluster.
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --array=30-41,54-65
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=10:00:00
#SBATCH --output=logs/qteg_%A_%a.out
#SBATCH --error=logs/qteg_%A_%a.err

# v10: additional misspecification run, 24 blocks
#   Sc.6  (blocks 30-35)  sqrt(Y) lognormal            - reruns v9 exactly, adds _pop columns
#   Sc.7  (blocks 36-41)  5% small outliers            - reruns v9 exactly, adds _pop columns
#   Sc.10 (blocks 54-59)  sqrt(Y) generalized gamma    - NEW (heavier tail)
#   Sc.11 (blocks 60-65)  5% large outliers (x 50)     - NEW
#   python QTEG_JEL_Arctic_v10.py --list   shows block -> design, n
# Each block: 5,000 replications, n in {15, 20, 30, 50, 100, 200}, same seeds as v9.
# Expected 35-90 min per block on one core.
#
# Submit from the folder that contains this script:   sbatch qteg_jel_array_v10.sh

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

"$CONDA_PREFIX/bin/python" "$WORKDIR/QTEG_JEL_Arctic_v10.py" --block ${SLURM_ARRAY_TASK_ID}

echo "Block ${SLURM_ARRAY_TASK_ID} completed at $(date)"
