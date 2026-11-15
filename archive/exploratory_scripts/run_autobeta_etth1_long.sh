#!/encs/bin/tcsh

#SBATCH --partition=pt
#SBATCH --account=hamza
#SBATCH --exclude=speed-42
#SBATCH --mem=32G
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --job-name=Long_ETTh1
#SBATCH --output=slurm-%j.out

conda activate /speed-scratch/j_elbeti/myconda

echo "=========================================================="
echo "=== Long Horizon Auto-Beta Benchmark: ETTh1 (H=336, 720) ==="
echo "=========================================================="

set DATASET  = "ETTh1"
set LOSSES   = ( DBLoss ArctanDBLoss )
set HORIZONS = ( 336 720 )

foreach HORIZON ($HORIZONS)
    set HP_ARCH = '"batch_size": 64, "d_ff": 512, "d_model": 128, "lr": 0.0001, "norm": true, "seq_len": 512, "alpha": 0.08'

    foreach LOSS ($LOSSES)
        echo ""
        echo ">>> Running $LOSS (AutoBeta) on $DATASET (H=$HORIZON) <<<"
        set HP = '{"dataset": "'$DATASET'", "loss": "'$LOSS'", "beta": "auto", "horizon": '$HORIZON', '"$HP_ARCH"'}'
        set SA = '{"horizon": '$HORIZON'}'

        python -u ./scripts/run_benchmark.py \
            --config-path "rolling_forecast_config.json" \
            --data-name-list "${DATASET}.csv" \
            --strategy-args "$SA" \
            --model-name "xPatch.xPatch" \
            --model-hyper-params "$HP" \
            --gpus 0 --num-workers 1 --timeout 60000 \
            --save-true-pred True \
            --save-path "AutoBeta_Benchmark/${DATASET}/${LOSS}_h${HORIZON}"
    end
end

echo "=== ETTh1 Long Horizon Benchmark Complete ==="
