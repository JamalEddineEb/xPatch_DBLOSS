#!/bin/bash
#SBATCH --partition=pt
#SBATCH --mem=32G
#SBATCH --gpus=3
#SBATCH --cpus-per-task=8
#SBATCH --job-name=Sensitivity_xPatch
#SBATCH --output=logs/sensitivity/slurm-%j.out

# Activate Conda environment if CONDA_ENV is set
if [ -n "${CONDA_ENV:-}" ] && [ -d "$CONDA_ENV" ]; then
    source "$CONDA_ENV/bin/activate" "$CONDA_ENV" 2>/dev/null || export PATH="$CONDA_ENV/bin:$PATH"
fi
ulimit -d unlimited 2>/dev/null || true
PYTHON_EXEC=${PYTHON_EXEC:-$(which python3 2>/dev/null || which python)}

echo "================================================================="
echo "=== xPatch Hyperparameter Sensitivity Benchmark Orchestration ==="
echo "================================================================="
echo "Using Python: $PYTHON_EXEC"
echo "Host: $(hostname)"
echo "GPUs Available: $(nvidia-smi -L)"

# Run sensitivity experiments across ETTh1, ETTh2, ETTm2
$PYTHON_EXEC -u experiments/sensitivity/run_sensitivity_experiments.py \
    --datasets ETTh1 ETTh2 ETTm2 \
    --horizons 96 \
    --losses ArctanDBLoss \
    --gpus 2 3 5 \
    "$@"

# Generate publication plots and tables
echo ""
echo "=== Generating Sensitivity Analysis Plots and Tables ==="
$PYTHON_EXEC -u scripts/analyze_sensitivity.py

echo "=== Hyperparameter Sensitivity Benchmark Complete ==="
