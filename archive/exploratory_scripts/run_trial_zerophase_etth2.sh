#!/encs/bin/tcsh

#SBATCH --partition=pt
#SBATCH --account=hamza
#SBATCH --exclude=speed-42
#SBATCH --mem=32G
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --job-name=Trial_ZeroPhase
#SBATCH --output=slurm-%j.out

conda activate /speed-scratch/j_elbeti/myconda

echo "=========================================================="
echo "=== Zero-Phase ArctanDBLoss Trial on ETTh2 (H=96) ==="
echo "=========================================================="

set DATASET = "ETTh2"
set HORIZON = 96
set HP_ARCH = '"d_ff": 2048, "d_model": 512, "e_layers": 1, "factor": 3, "n_headers": 2, "norm": true, "seq_len": 96, "alpha": 0.08'
set HP = '{"dataset": "'$DATASET'", "beta": "auto", "horizon": '$HORIZON', '"$HP_ARCH"'}'
set SA = '{"horizon": '$HORIZON'}'

python -u ./scripts/run_benchmark.py \
    --config-path "rolling_forecast_config.json" \
    --data-name-list "${DATASET}.csv" \
    --strategy-args "$SA" \
    --model-name "test_zerophase.xPatch_ZeroPhase" \
    --model-hyper-params "$HP" \
    --gpus 0 --num-workers 1 --timeout 60000 \
    --save-true-pred True \
    --save-path "ZeroPhase_Trial/${DATASET}_h${HORIZON}"

echo "=== Zero-Phase Trial Complete ==="
