"""Run the upstream Route B example with the assignment settings."""
from pathlib import Path
import argparse
import os
import subprocess
import sys


def plot_pair(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    import pandas as pd

    predictions = pd.read_csv(output / "test_comparison_forecasts.csv",
                              parse_dates=["ds", "origin"])
    target = pd.read_csv(output / "plotted_test_windows.csv",
                         parse_dates=["origin"]).iloc[0]
    window = predictions.loc[
        (predictions.origin == target.origin) &
        (predictions.unique_id == target.unique_id)
    ]
    fig, axis = plt.subplots(figsize=(10, 4), layout="constrained")
    for model, color in [("SeasonalNaive", "#A36422"), ("AutoRidge", "#365DA9")]:
        group = window.loc[window.model == model].sort_values("ds")
        assert len(group) == 96
        axis.plot(group.ds, group.y_pred, color=color, label=model)
    axis.plot(group.ds, group.y, color="#161A22", lw=2.2, label="Observed")
    axis.set_title(f"PVOD station00  |  Test origin {target.origin:%Y-%m-%d %H:%M}")
    axis.set_ylabel("Power (PVOD units)")
    axis.set_xlabel("Target timestamp")
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    axis.grid(alpha=0.2)
    axis.legend(frameon=False)
    fig.savefig(output / "power_comparison.png", dpi=160)
    plt.close(fig)


def default_repo():
    script = Path(__file__).resolve()
    standalone = script.parents[2] / "Wanxiang-fork"
    if (standalone / "packages/energy-expert").is_dir():
        return standalone
    for root in script.parents:
        if (root / "packages/energy-expert").is_dir():
            return root
    return standalone


def main():
    parser = argparse.ArgumentParser()
    default = default_repo()
    parser.add_argument("--repo", type=Path, default=default)
    args = parser.parse_args()
    package = args.repo.resolve() / "packages" / "energy-expert"
    output = Path(__file__).resolve().parent / "results"
    output.mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update(
        PYTHONPATH=str(package), PYTHONUTF8="1", MPLBACKEND="Agg",
        OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
    )
    command = [
        sys.executable, "examples/pvod_models_pipeline.py",
        "dataset/PVOD/station00.csv", "--models", "SeasonalNaive", "AutoRidge",
        "--h", "96", "--step", "96", "--season-length", "96",
        "--context", "672", "--num-samples", "3", "--top-k", "2",
        "--plot", "--plot-windows", "1", "--plot-seed", "42",
        "--plot-context", "96", "--output", str(output),
    ]
    with (output / "run.log").open("w", encoding="utf-8") as log:
        log.write(subprocess.list2cmdline(command) + "\n")
        log.flush()
        subprocess.run(command, cwd=package, env=env, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    plot_pair(output)


if __name__ == "__main__":
    main()
