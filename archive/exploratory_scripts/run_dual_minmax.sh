#!/encs/bin/tcsh

#SBATCH --partition=pt
#SBATCH --mem=32G
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --job-name=DualMinMax
#SBATCH --output=slurm-%j.out

conda activate /speed-scratch/j_elbeti/myconda

echo "=== Running DualMinMaxHybridLoss (Han et al., arXiv:2411.11340) on ETTh2 H=96 ==="
python -u ./scripts/run_benchmark.py \
    --config-path "rolling_forecast_config.json" \
    --data-name-list "ETTh2.csv" \
    --strategy-args '{"horizon": 96}' \
    --model-name "xPatch.xPatch" \
    --model-hyper-params '{"d_ff": 2048, "d_model": 512, "e_layers": 1, "factor": 3, "n_headers": 2, "norm": true, "seq_len": 96, "alpha": 0.08, "lambda1": 0.9, "lambda2": 0.1, "loss": "DualMinMaxHybridLoss", "horizon": 96}' \
    --gpus 0 --num-workers 1 --timeout 60000 \
    --save-true-pred True \
    --save-path "ab/DualMinMaxHybridLoss/ETTh2"

echo "=== Benchmark complete. Summary Report ==="
python -u print_report.py "ab/DualMinMaxHybridLoss/ETTh2"
