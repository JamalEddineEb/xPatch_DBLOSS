#!/bin/bash
#SBATCH --partition=pt
#SBATCH --mem=32G
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --job-name=Exchange_MultiH
#SBATCH --output=slurm_logs/slurm-Exchange-%j.out

echo "================================================================="
echo "=== xPatch Multi-Horizon Benchmark: Exchange Rate ==="
echo "================================================================="
echo "Job ID:        $SLURM_JOB_ID"
echo "Host:          $(hostname)"
echo "CUDA Devices:  $CUDA_VISIBLE_DEVICES"
echo "Date:          $(date)"

if [ -n "${CONDA_ENV:-}" ] && [ -d "$CONDA_ENV" ]; then
    source "$CONDA_ENV/bin/activate" "$CONDA_ENV" 2>/dev/null || export PATH="$CONDA_ENV/bin:$PATH"
fi

ulimit -d unlimited 2>/dev/null || true
PYTHON_EXEC=${PYTHON_EXEC:-$(which python3 2>/dev/null || which python)}
echo "Python:        $PYTHON_EXEC"

$PYTHON_EXEC -u experiments/run_multi_horizon_evaluation.py \
    --dataset Exchange \
    --horizons 96 192 336 720

echo "=== Exchange Multi-Horizon Benchmark Complete ==="
