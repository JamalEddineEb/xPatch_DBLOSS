"""Entry point.  Run from the folder that contains the `tsplots` package:

    python -m tsplots.make_figures --results-dir RESULTS --data-dir DATA compare
    python -m tsplots.make_figures --results-dir RESULTS --data-dir DATA forecast \
        --dataset ETTh1 --horizon 96 --windows 100 1500 --channels 0 6 --lookback-show 96
    python -m tsplots.make_figures --data-dir DATA decomp \
        --dataset ETTh1 --channel 6 --start 1000 --length 96 --alphas 0.1 0.2 0.5
"""
import argparse
from pathlib import Path

from . import config


def main() -> None:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--results-dir", type=Path, help=f"default: {config.RESULTS_DIR}")
    common.add_argument("--data-dir", type=Path, help=f"default: {config.DATA_DIR}")
    common.add_argument("--out-dir", type=Path, help=f"default: {config.OUT_DIR}")

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("compare", parents=[common], help="loss comparison tables and figures")
    p.add_argument("--metrics", nargs="+", default=config.METRICS)

    p = sub.add_parser("forecast", parents=[common], help="lookback + truth + predictions")
    p.add_argument("--dataset", required=True)
    p.add_argument("--horizon", type=int, required=True)
    p.add_argument("--windows", type=int, nargs="+", required=True, help="test-window indices")
    p.add_argument("--channels", type=int, nargs="+", default=[0])
    p.add_argument("--lookback-show", type=int, default=None, help="show only the last K lookback steps")

    p = sub.add_parser("decomp", parents=[common], help="signal and its decomposition")
    p.add_argument("--dataset", required=True)
    p.add_argument("--channel", type=int, default=0)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--length", type=int, default=96)
    p.add_argument("--alphas", type=float, nargs="+", default=[config.DECOMP_ALPHA])
    p.add_argument("--decomp-module", default=config.DECOMP_MODULE)

    args = parser.parse_args()
    if args.results_dir:
        config.RESULTS_DIR = args.results_dir
    if args.data_dir:
        config.DATA_DIR = args.data_dir
    if args.out_dir:
        config.OUT_DIR = args.out_dir

    if args.cmd == "compare":
        from .compare import run
        run(args.metrics)
    elif args.cmd == "forecast":
        from .forecast import make_forecast_figures
        make_forecast_figures(args.dataset, args.horizon, args.windows, args.channels, args.lookback_show)
    else:
        from .decomp import plot_decomposition
        plot_decomposition(args.dataset, args.channel, args.start, args.length, args.alphas,
                           args.decomp_module)


if __name__ == "__main__":
    main()
