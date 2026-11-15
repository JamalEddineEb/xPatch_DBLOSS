#!/encs/bin/tcsh

#SBATCH --partition=pt
#SBATCH --mem=32G
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --job-name=HighBetaGrid
#SBATCH --output=slurm-%j.out

# Usage:
#   sbatch run_high_beta_datasets.sh 0.90
#   sbatch run_high_beta_datasets.sh 0.80

set BETA = "0.90"
if ($#argv >= 1) then
    set BETA = $argv[1]
endif

echo "=========================================================="
echo "=== Starting High-Beta Evaluation Grid (beta=$BETA) ==="
echo "=========================================================="

conda activate /speed-scratch/j_elbeti/myconda

# Datasets to evaluate (fast and standard multivariate benchmarks)
set DATASETS = ( ETTh1 ETTh2 ETTm1 ETTm2 Weather )
set HORIZON = 96

foreach DATASET ($DATASETS)
    echo ""
    echo "=========================================================="
    echo ">>> Running DBLoss_L1_Decay on $DATASET (H=$HORIZON, beta=$BETA) <<<"
    echo "=========================================================="

    set HP = '{"dataset": "'$DATASET'", "d_ff": 2048, "d_model": 512, "e_layers": 1, "factor": 3, "n_headers": 2, "norm": true, "seq_len": 96, "alpha": 0.08, "beta": '$BETA', "loss": "DBLoss_Decay", "horizon": '$HORIZON'}'
    set SA = '{"horizon": '$HORIZON'}'

    python -u ./scripts/run_benchmark.py \
        --config-path "rolling_forecast_config.json" \
        --data-name-list "${DATASET}.csv" \
        --strategy-args "$SA" \
        --model-name "xPatch.xPatch" \
        --model-hyper-params "$HP" \
        --gpus 0 --num-workers 1 --timeout 60000 \
        --save-true-pred True \
        --save-path "ab/Beta_${BETA}/${DATASET}"
end

echo ""
echo "=== All datasets completed for beta=$BETA ==="
echo "=== Summary Results Table: ==="
python -u summarize_results.py ETTh1 ETTh2 ETTm1 ETTm2 Weather
