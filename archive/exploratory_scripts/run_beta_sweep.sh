#!/encs/bin/tcsh

#SBATCH --partition=pt
#SBATCH --mem=32G
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --job-name=BetaSweep
#SBATCH --output=slurm-%j.out

conda activate /speed-scratch/j_elbeti/myconda

echo "=== 1/2: Running Decomp Arctan (beta=0.70) on ETTh2 H=96 ==="
python -u ./scripts/run_benchmark.py \
    --config-path "rolling_forecast_config.json" \
    --data-name-list "ETTh2.csv" \
    --strategy-args '{"horizon": 96}' \
    --model-name "xPatch.xPatch" \
    --model-hyper-params '{"d_ff": 2048, "d_model": 512, "e_layers": 1, "factor": 3, "n_headers": 2, "norm": true, "seq_len": 96, "alpha": 0.08, "beta": 0.70, "loss": "DBLoss_L1_Decay", "horizon": 96}' \
    --gpus 0 --num-workers 1 --timeout 60000 \
    --save-true-pred True \
    --save-path "ab/Beta_0.70/ETTh2"

echo "=== 2/2: Running Decomp Arctan (beta=0.80) on ETTh2 H=96 ==="
python -u ./scripts/run_benchmark.py \
    --config-path "rolling_forecast_config.json" \
    --data-name-list "ETTh2.csv" \
    --strategy-args '{"horizon": 96}' \
    --model-name "xPatch.xPatch" \
    --model-hyper-params '{"d_ff": 2048, "d_model": 512, "e_layers": 1, "factor": 3, "n_headers": 2, "norm": true, "seq_len": 96, "alpha": 0.08, "beta": 0.90, "loss": "DBLoss_L1_Decay", "horizon": 96}' \
    --gpus 0 --num-workers 1 --timeout 60000 \
    --save-true-pred True \
    --save-path "ab/Beta_0.80/ETTh2"


echo "=== Generating Multi-Run Comparison Diagnostic Plots ==="
python -u plot_diagnostics.py
