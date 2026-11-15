#!/bin/bash
#SBATCH --partition=pt
#SBATCH --account=hamza
#SBATCH --exclude=speed-42
#SBATCH --mem=32G
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --job-name=ETTm2_MultiH
#SBATCH --output=slurm_logs/slurm-ETTm2-%j.out

echo "================================================================="
echo "=== xPatch Multi-Horizon Benchmark: ETTm2 ==="
echo "================================================================="
echo "Job ID:        $SLURM_JOB_ID"
echo "Host:          $(hostname)"
echo "CUDA Devices:  $CUDA_VISIBLE_DEVICES"
echo "Date:          $(date)"

# Activate Conda environment if available
if [ -d "/speed-scratch/j_elbeti/myconda" ]; then
    source /speed-scratch/j_elbeti/myconda/bin/activate /speed-scratch/j_elbeti/myconda 2>/dev/null || export PATH="/speed-scratch/j_elbeti/myconda/bin:$PATH"
fi

ulimit -d unlimited 2>/dev/null || true
PYTHON_EXEC=$(which python)
echo "Python:        $PYTHON_EXEC"

$PYTHON_EXEC -u experiments/run_multi_horizon_evaluation.py \
    --dataset ETTm2 \
    --horizons 96 192 336 720

echo "=== ETTm2 Multi-Horizon Benchmark Complete ==="
