#!/encs/bin/tcsh

#SBATCH --partition=pt
#SBATCH --mem=32G
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --job-name=BetaAblate
#SBATCH --output=slurm-%j.out

conda activate /speed-scratch/j_elbeti/myconda

echo "=========================================================="
echo "=== Complete Beta Ablation Study on ETTh2 (H=96) ==="
echo "Losses:  DBLoss ArctanDBLoss DBLoss_L1_Decay"
echo "Betas:   0.10 0.30 0.50 0.70 0.80 0.85 0.90 0.95"
echo "=========================================================="

set LOSSES = ( DBLoss ArctanDBLoss DBLoss_L1_Decay )
set BETAS  = ( 0.10 0.30 0.50 0.70 0.80 0.85 0.90 0.95 )

set HP_ARCH = '"d_ff": 2048, "d_model": 512, "e_layers": 1, "factor": 3, "n_headers": 2, "norm": true, "seq_len": 96, "alpha": 0.08'

foreach LOSS ($LOSSES)
    foreach BETA ($BETAS)
        echo ""
        echo "----------------------------------------------------------"
        echo ">>> Running $LOSS (beta=$BETA) on ETTh2 (H=96) <<<"
        echo "----------------------------------------------------------"

        set HP = '{"dataset": "ETTh2", "loss": "'$LOSS'", "beta": '$BETA', "horizon": 96, '"$HP_ARCH"'}'

        python -u ./scripts/run_benchmark.py \
            --config-path "rolling_forecast_config.json" \
            --data-name-list "ETTh2.csv" \
            --strategy-args '{"horizon": 96}' \
            --model-name "xPatch.xPatch" \
            --model-hyper-params "$HP" \
            --gpus 0 --num-workers 1 --timeout 60000 \
            --save-true-pred True \
            --save-path "ab/BetaSweep/${LOSS}_b${BETA}/ETTh2"
    end
end

echo ""
echo "=========================================================="
echo "=== Beta Ablation Sweep Complete! ==="
echo "=========================================================="

python -u plot_complete_beta_ablation.py
