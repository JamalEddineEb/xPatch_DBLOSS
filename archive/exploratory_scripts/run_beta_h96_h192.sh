#!/encs/bin/tcsh

#SBATCH --partition=pt
#SBATCH --mem=32G
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --job-name=Beta_H96_192
#SBATCH --output=slurm-%j.out

conda activate /speed-scratch/j_elbeti/myconda

echo "=========================================================="
echo "=== Beta Ablation for Horizons 96 & 192 on ETTh2 ==="
echo "Losses:  DBLoss ArctanDBLoss"
echo "Betas:   0.50 0.70 0.80 0.90"
echo "=========================================================="

set LOSSES   = ( DBLoss ArctanDBLoss )
set BETAS    = ( 0.50 0.70 0.80 0.90 )
set HORIZONS = ( 96 192 )

foreach HORIZON ($HORIZONS)
    if ($HORIZON == 96) then
        set HP_ARCH = '"d_ff": 2048, "d_model": 512, "e_layers": 1, "factor": 3, "n_headers": 2, "norm": true, "seq_len": 96, "alpha": 0.08'
    else if ($HORIZON == 192) then
        set HP_ARCH = '"d_ff": 512, "d_model": 128, "norm": true, "seq_len": 512, "alpha": 0.08'
    endif

    foreach LOSS ($LOSSES)
        foreach BETA ($BETAS)
            echo ""
            echo "----------------------------------------------------------"
            echo ">>> Running $LOSS (beta=$BETA) on ETTh2 (H=$HORIZON) <<<"
            echo "----------------------------------------------------------"

            set HP = '{"dataset": "ETTh2", "loss": "'$LOSS'", "beta": '$BETA', "horizon": '$HORIZON', '"$HP_ARCH"'}'
            set SA = '{"horizon": '$HORIZON'}'

            python -u ./scripts/run_benchmark.py \
                --config-path "rolling_forecast_config.json" \
                --data-name-list "ETTh2.csv" \
                --strategy-args "$SA" \
                --model-name "xPatch.xPatch" \
                --model-hyper-params "$HP" \
                --gpus 0 --num-workers 1 --timeout 60000 \
                --save-true-pred True \
                --save-path "ab/BetaSweep/${LOSS}_b${BETA}_h${HORIZON}/ETTh2"
        end
    end
end

echo "=== H96 & H192 Complete ==="
