#!/encs/bin/tcsh

#SBATCH --partition=pt
#SBATCH --mem=32G
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --job-name=MultiGrid
#SBATCH --output=slurm-%j.out

# Usage:
#   sbatch run_multi_dataset_grid.sh ETTh1 ETTh2
#   sbatch run_multi_dataset_grid.sh ETTm1 ETTm2
#   sbatch run_multi_dataset_grid.sh Weather

conda activate /speed-scratch/j_elbeti/myconda

# Default datasets if none provided
set DATASETS = ( ETTh1 ETTh2 )
if ($#argv >= 1) then
    set DATASETS = ( $argv )
endif

set HORIZONS = ( 96 192 )
# Core configurations: Unified beta=0.80 for both DBLoss and ArctanDBLoss, plus ArctanDBLoss beta=0.90
set CONFIGS = ( "ArctanDBLoss:0.80" "DBLoss:0.80" "ArctanDBLoss:0.90" )

echo "=========================================================="
echo "=== Multi-Dataset Horizon Benchmark Grid ==="
echo "Datasets: $DATASETS"
echo "Horizons: $HORIZONS"
echo "Configs:  $CONFIGS"
echo "=========================================================="

foreach DATASET ($DATASETS)
    foreach HORIZON ($HORIZONS)

        # Per-horizon architecture parameters
        if ($HORIZON == 96) then
            set HP_ARCH = '"d_ff": 2048, "d_model": 512, "e_layers": 1, "factor": 3, "n_headers": 2, "norm": true, "seq_len": 96, "alpha": 0.08'
        else if ($HORIZON == 192) then
            set HP_ARCH = '"d_ff": 512, "d_model": 128, "norm": true, "seq_len": 512, "alpha": 0.08'
        endif

        set SA = '{"horizon": '$HORIZON'}'

        foreach CFG ($CONFIGS)
            set LOSS = `echo $CFG | cut -d: -f1`
            set BETA = `echo $CFG | cut -d: -f2`

            echo ""
            echo "----------------------------------------------------------"
            echo ">>> Running $LOSS (beta=$BETA) on $DATASET (H=$HORIZON) <<<"
            echo "----------------------------------------------------------"

            set HP = '{"dataset": "'$DATASET'", "loss": "'$LOSS'", "beta": '$BETA', "horizon": '$HORIZON', '"$HP_ARCH"'}'

            python -u ./scripts/run_benchmark.py \
                --config-path "rolling_forecast_config.json" \
                --data-name-list "${DATASET}.csv" \
                --strategy-args "$SA" \
                --model-name "xPatch.xPatch" \
                --model-hyper-params "$HP" \
                --gpus 0 --num-workers 1 --timeout 60000 \
                --save-true-pred True \
                --save-path "ab/${LOSS}_b${BETA}/${DATASET}"
        end

    end
end

echo ""
echo "=========================================================="
echo "=== Benchmark Complete! ==="
echo "=========================================================="
