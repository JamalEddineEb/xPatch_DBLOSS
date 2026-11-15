#!/encs/bin/tcsh

#SBATCH --partition=pt
#SBATCH --account=hamza
#SBATCH --exclude=speed-42
#SBATCH --mem=32G
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --job-name=AutoBeta_ETTh1
#SBATCH --output=slurm-%j.out

conda activate /speed-scratch/j_elbeti/myconda

echo "=========================================================="
echo "=== ETTh1 Auto-Beta (beta*=0.70) Experiment ==="
echo "=========================================================="

set HORIZONS = ( 96 192 )
set LOSSES   = ( ArctanDBLoss DBLoss )
set BETA     = 0.70

foreach HORIZON ($HORIZONS)
    if ($HORIZON == 96) then
        set HP_ARCH = '"d_ff": 2048, "d_model": 512, "e_layers": 1, "factor": 3, "n_headers": 2, "norm": true, "seq_len": 96, "alpha": 0.08'
    else if ($HORIZON == 192) then
        set HP_ARCH = '"d_ff": 512, "d_model": 128, "norm": true, "seq_len": 512, "alpha": 0.08'
    endif

    foreach LOSS ($LOSSES)
        echo ""
        echo "----------------------------------------------------------"
        echo ">>> Running $LOSS (AutoBeta*=0.70) on ETTh1 (H=$HORIZON) <<<"
        echo "----------------------------------------------------------"

        set HP = '{"dataset": "ETTh1", "loss": "'$LOSS'", "beta": '$BETA', "horizon": '$HORIZON', '"$HP_ARCH"'}'
        set SA = '{"horizon": '$HORIZON'}'

        python -u ./scripts/run_benchmark.py \
            --config-path "rolling_forecast_config.json" \
            --data-name-list "ETTh1.csv" \
            --strategy-args "$SA" \
            --model-name "xPatch.xPatch" \
            --model-hyper-params "$HP" \
            --gpus 0 --num-workers 1 --timeout 60000 \
            --save-true-pred True \
            --save-path "ab/BetaSweep/${LOSS}_b${BETA}_h${HORIZON}/ETTh1"
    end
end

echo "=== ETTh1 AutoBeta Complete ==="
