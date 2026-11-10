#!/encs/bin/tcsh

#SBATCH --partition=pt
#SBATCH --mem=32G
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4

# Usage: sbatch run_xpatch.sh <LOSS>
#   LOSS is one of: DBLoss  Arctan  ArctanDBLoss

if ($#argv < 1) then
    echo "Usage: sbatch run_xpatch.sh <DBLoss|Arctan|ArctanDBLoss>"
    exit 1
endif
set LOSS = $argv[1]

conda activate /speed-scratch/j_elbeti/myconda

set DATASETS = ( ETTh1 ETTh2 ETTm1 ETTm2 Weather Solar Electricity Traffic )
set HORIZONS = ( 96 192 )

foreach DATASET ($DATASETS)
    foreach HORIZON ($HORIZONS)

        echo "Running loss=$LOSS dataset=$DATASET horizon=$HORIZON"

        # Per-horizon hyperparameters (everything except loss and horizon)
        if ($HORIZON == 96) then
            set HP_REST = '"d_ff": 2048, "d_model": 512, "e_layers": 1, "factor": 3, "n_headers": 2, "norm": true, "seq_len": 96, "alpha": 0.08, "beta": 0.5'
        else if ($HORIZON == 192) then
            set HP_REST = '"d_ff": 512, "d_model": 128, "norm": true, "seq_len": 512, "alpha": 0.08, "beta": 0.5'
        else
            set HP_REST = '"batch_size": 64, "d_ff": 512, "d_model": 128, "lr": 0.0001, "norm": true, "seq_len": 512, "alpha": 0.08, "beta": 0.5'
        endif

        set HP = '{"loss": "'$LOSS'", "horizon": '$HORIZON', '"$HP_REST"'}'
        set SA = '{"horizon": '$HORIZON'}'

        python ./scripts/run_benchmark.py \
            --config-path "rolling_forecast_config.json" \
            --data-name-list "${DATASET}.csv" \
            --strategy-args "$SA" \
            --model-name "xPatch.xPatch" \
            --model-hyper-params "$HP" \
            --gpus 0 --num-workers 1 --timeout 60000 \
            --save-true-pred True \
            --save-path "ab/${LOSS}/${DATASET}"

    end
end