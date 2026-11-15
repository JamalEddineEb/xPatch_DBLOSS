#!/bin/bash
#SBATCH --partition=pt
#SBATCH --account=hamza
#SBATCH --exclude=speed-42
#SBATCH --mem=32G
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --job-name=Tier2_DBLoss_Manual
#SBATCH --output=archive/legacy_slurm_logs/slurm-%j.out

# Activate Conda environment if available
if [ -d "/speed-scratch/j_elbeti/myconda" ]; then
    source /speed-scratch/j_elbeti/myconda/bin/activate /speed-scratch/j_elbeti/myconda 2>/dev/null || export PATH="/speed-scratch/j_elbeti/myconda/bin:$PATH"
fi

ulimit -d unlimited 2>/dev/null || true
PYTHON_EXEC=$(which python)

echo "================================================================="
echo "=== Tier 2: DBLoss with Manual Beta (Canonical 0.50 & Sweeps) ==="
echo "================================================================="
echo "Using Python: $PYTHON_EXEC"

# Allow CLI arguments or default to canonical configurations
TARGET_DATASETS=${1:-"ETTh1 ETTh2 ETTm1 ETTm2 Weather Electricity"}
TARGET_HORIZONS=${2:-"96 192"}
TARGET_BETAS=${3:-"0.50 0.10 0.30 0.70 0.80 0.90"}

for DATASET in $TARGET_DATASETS; do
    for HORIZON in $TARGET_HORIZONS; do
        if [ "$HORIZON" -eq 96 ]; then
            HP_ARCH='"d_ff": 2048, "d_model": 512, "e_layers": 1, "factor": 3, "n_headers": 2, "norm": true, "seq_len": 96, "alpha": 0.08'
        else
            HP_ARCH='"d_ff": 512, "d_model": 128, "norm": true, "seq_len": 512, "alpha": 0.08'
        fi

        for BETA in $TARGET_BETAS; do
            echo ""
            echo ">>> Running DBLoss (beta=$BETA) on $DATASET (H=$HORIZON) <<<"
            HP='{"dataset": "'$DATASET'", "loss": "DBLoss", "beta": '$BETA', "horizon": '$HORIZON', '"$HP_ARCH"'}'
            SA='{"horizon": '$HORIZON'}'

            $PYTHON_EXEC -u ./scripts/run_benchmark.py \
                --config-path "config/rolling_forecast_config.json" \
                --data-name-list "${DATASET}.csv" \
                --strategy-args "$SA" \
                --model-name "xPatch.xPatch" \
                --model-hyper-params "$HP" \
                --gpus 0 --num-workers 1 --timeout 60000 \
                --save-true-pred True \
                --save-path "02_dbloss_manual/${DATASET}/b${BETA}_h${HORIZON}"
        done
    done
done

echo "=== Tier 2 DBLoss Manual Benchmark Complete ==="
