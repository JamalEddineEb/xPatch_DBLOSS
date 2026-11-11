#!/encs/bin/tcsh

#SBATCH --partition=pt
#SBATCH --mem=32G
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --job-name=IntSeason
#SBATCH --output=slurm-%j.out

conda activate /speed-scratch/j_elbeti/myconda

echo "=== Running InternalSeason (aux_weight=0.05, alpha=0.08) on ETTh2 H=96 ==="
python -u ./scripts/run_benchmark.py \
    --config-path "rolling_forecast_config.json" \
    --data-name-list "ETTh2.csv" \
    --strategy-args '{"horizon": 96}' \
    --model-name "xPatch.xPatch" \
    --model-hyper-params '{"d_ff": 2048, "d_model": 512, "e_layers": 1, "factor": 3, "n_headers": 2, "norm": true, "seq_len": 96, "alpha": 0.08, "aux_weight": 0.05, "loss": "InternalSeason", "horizon": 96}' \
    --gpus 0 --num-workers 1 --timeout 60000 \
    --save-true-pred True \
    --save-path "ab/InternalSeason/ETTh2"

echo "=== Benchmark complete. Summary Report ==="
python -u print_report.py "ab/InternalSeason/ETTh2"
