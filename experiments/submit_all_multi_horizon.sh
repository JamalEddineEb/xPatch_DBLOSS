#!/bin/bash
# Master launcher to submit all multi-horizon SLURM jobs

echo "Submitting multi-horizon jobs for ETTh1, ETTh2, and ETTm2..."

JOB_ETTh1=$(sbatch experiments/sbatch_etth1_multi_horizon.sh | awk '{print $4}')
echo "  [Submitted] ETTh1 Multi-Horizon Job ID: $JOB_ETTh1"

JOB_ETTh2=$(sbatch experiments/sbatch_etth2_multi_horizon.sh | awk '{print $4}')
echo "  [Submitted] ETTh2 Multi-Horizon Job ID: $JOB_ETTh2"

JOB_ETTm2=$(sbatch experiments/sbatch_ettm2_multi_horizon.sh | awk '{print $4}')
echo "  [Submitted] ETTm2 Multi-Horizon Job ID: $JOB_ETTm2"

echo ""
echo "Current Slurm Queue Status:"
squeue -u $USER
