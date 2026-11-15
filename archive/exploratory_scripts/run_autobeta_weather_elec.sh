#!/encs/bin/tcsh

#SBATCH --partition=pt
#SBATCH --account=hamza
#SBATCH --exclude=speed-42
#SBATCH --mem=32G
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --job-name=AutoBeta_Ext
#SBATCH --output=slurm-%j.out

conda activate /speed-scratch/j_elbeti/myconda

echo "=========================================================="
echo "=== Auto-Beta Benchmark: Weather & Electricity (beta='auto') ==="
echo "=========================================================="

set DATASETS = ( Weather Electricity )
set LOSSES   = ( DBLoss ArctanDBLoss )
set HORIZONS = ( 96 192 )

foreach DATASET ($DATASETS)
    foreach HORIZON ($HORIZONS)
        if ($HORIZON == 96) then
            set HP_ARCH = '"d_ff": 2048, "d_model": 512, "e_layers": 1, "factor": 3, "n_headers": 2, "norm": true, "seq_len": 96, "alpha": 0.08'
        else if ($HORIZON == 192) then
            set HP_ARCH = '"d_ff": 512, "d_model": 128, "norm": true, "seq_len": 512, "alpha": 0.08'
        endif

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
end

echo "=== Weather & Electricity Auto-Beta Benchmark Complete ==="
