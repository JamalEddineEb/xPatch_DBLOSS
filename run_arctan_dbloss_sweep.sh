#!/encs/bin/tcsh

#SBATCH --partition=pt
#SBATCH --mem=32G
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --job-name=ArctanDBSweep
#SBATCH --output=slurm-%j.out

conda activate /speed-scratch/j_elbeti/myconda

echo "=========================================================="
echo "=== 1/4: Running True ArctanDBLoss (beta=0.70) on ETTh2 ==="
echo "=========================================================="
python -u ./scripts/run_benchmark.py \
    --config-path "rolling_forecast_config.json" \
    --data-name-list "ETTh2.csv" \
    --strategy-args '{"horizon": 96}' \
    --model-name "xPatch.xPatch" \
    --model-hyper-params '{"dataset": "ETTh2", "d_ff": 2048, "d_model": 512, "e_layers": 1, "factor": 3, "n_headers": 2, "norm": true, "seq_len": 96, "alpha": 0.08, "beta": 0.70, "loss": "ArctanDBLoss", "horizon": 96}' \
    --gpus 0 --num-workers 1 --timeout 60000 \
    --save-true-pred True \
    --save-path "ab/ArctanDBLoss_b0.70/ETTh2"

echo "=========================================================="
echo "=== 2/4: Running True ArctanDBLoss (beta=0.90) on ETTh2 ==="
echo "=========================================================="
python -u ./scripts/run_benchmark.py \
    --config-path "rolling_forecast_config.json" \
    --data-name-list "ETTh2.csv" \
    --strategy-args '{"horizon": 96}' \
    --model-name "xPatch.xPatch" \
    --model-hyper-params '{"dataset": "ETTh2", "d_ff": 2048, "d_model": 512, "e_layers": 1, "factor": 3, "n_headers": 2, "norm": true, "seq_len": 96, "alpha": 0.08, "beta": 0.90, "loss": "ArctanDBLoss", "horizon": 96}' \
    --gpus 0 --num-workers 1 --timeout 60000 \
    --save-true-pred True \
    --save-path "ab/ArctanDBLoss_b0.90/ETTh2"

echo "=========================================================="
echo "=== 3/4: Running Original DBLoss (beta=0.80) on ETTh2 ==="
echo "=========================================================="
python -u ./scripts/run_benchmark.py \
    --config-path "rolling_forecast_config.json" \
    --data-name-list "ETTh2.csv" \
    --strategy-args '{"horizon": 96}' \
    --model-name "xPatch.xPatch" \
    --model-hyper-params '{"dataset": "ETTh2", "d_ff": 2048, "d_model": 512, "e_layers": 1, "factor": 3, "n_headers": 2, "norm": true, "seq_len": 96, "alpha": 0.08, "beta": 0.80, "loss": "DBLoss", "horizon": 96}' \
    --gpus 0 --num-workers 1 --timeout 60000 \
    --save-true-pred True \
    --save-path "ab/OrigDBLoss_b0.80/ETTh2"

echo "=========================================================="
echo "=== 4/4: Running Original DBLoss (beta=0.90) on ETTh2 ==="
echo "=========================================================="
python -u ./scripts/run_benchmark.py \
    --config-path "rolling_forecast_config.json" \
    --data-name-list "ETTh2.csv" \
    --strategy-args '{"horizon": 96}' \
    --model-name "xPatch.xPatch" \
    --model-hyper-params '{"dataset": "ETTh2", "d_ff": 2048, "d_model": 512, "e_layers": 1, "factor": 3, "n_headers": 2, "norm": true, "seq_len": 96, "alpha": 0.08, "beta": 0.90, "loss": "DBLoss", "horizon": 96}' \
    --gpus 0 --num-workers 1 --timeout 60000 \
    --save-true-pred True \
    --save-path "ab/OrigDBLoss_b0.90/ETTh2"

echo "=========================================================="
echo "=== Generating Comparison Diagnostic Plots ==="
echo "=========================================================="
python -u plot_diagnostics.py
