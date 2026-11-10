"""Central configuration. Edit here, or override paths on the command line."""
from pathlib import Path

# --- paths -----------------------------------------------------------------
RESULTS_DIR = Path("./result")                     # folder containing DBLoss/, Arctan/, ArctanDBLoss/
DATA_DIR = Path("dataset/forecasting")      # TFB dataset CSVs: <Dataset>.csv
OUT_DIR = Path("figures")
FORMATS = ("png", "pdf")

# --- experiment ------------------------------------------------------------
LOSSES = ["DBLoss", "Arctan", "DBLoss_L1_Decay", "ArctanDBLoss", "ArctanAuxDBLoss"]
BASELINE = "Arctan"                         # reference for the relative-difference heatmaps
DATASETS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Electricity", "Traffic", "Weather", "Solar"]
HORIZONS = [96, 192, 336, 720]
METRICS = ["mse_norm", "mae_norm"]          # metrics are on the normalized scale

# --- decomposition figure --------------------------------------------------
DECOMP_ALPHA = 0.2                          # DBLoss default alpha
DECOMP_MODULE = "ts_benchmark.baselines.utils"   # module that defines DECOMP

# --- look -----------------------------------------------------------------
LABELS = {
    "DBLoss": "DBLoss",
    "Arctan": "Arctan (xPatch)",
    "DBLoss_L1_Decay": "Decomp-Arctan (Proposed)",
    "ArctanDBLoss": "Arctan-weighted DBLoss",
    "ArctanAuxDBLoss": "Arctan with DBLoss as auxiliary",
}
COLORS = {                                  # colour-blind-safe palette
    "DBLoss": "#0072B2",
    "Arctan": "#D55E00",
    "DBLoss_L1_Decay": "#CC79A7",
    "ArctanDBLoss": "#009E73",
    "ArctanAuxDBLoss": "#FFE100",
}
TRUTH_COLOR = "#222222"
LOOKBACK_COLOR = "#9a9a9a"
