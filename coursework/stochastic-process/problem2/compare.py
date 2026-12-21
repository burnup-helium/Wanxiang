"""Compare three Route B candidates in test windows grouped by NWP change."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DAY = 96
MODELS = ("SeasonalNaive", "AutoRidge", "DirectRidgeTuned")
GHI = "nwp_globalirrad"
MEASURED_GHI = "lmd_totalirrad"


def run_pipeline(package, output):
    sys.path[:0] = [str(package), str(package / "examples")]
    from eneygyexpert.data import ForecastData
    from eneygyexpert.pipeline import train_validation_test
    from eneygyexpert.rolling_models import create_model
    from eneygyexpert.rolling_models.report import save_pipeline_result
    from eneygyexpert.tuning import GridTunedWindowModel, direct_ridge_grid
    from pvod_split_pipeline import load_station

    frame = load_station(package / "dataset/PVOD/station00.csv")
    frame["unique_id"] = "PVOD"
    historical = tuple(c for c in frame if c.startswith("lmd_"))
    future = tuple(c for c in frame if c.startswith("nwp_"))
    data = ForecastData(
        frame, "15min", historical_covariate_cols=historical + future,
        future_covariate_cols=future,
        future_covariates=frame[["unique_id", "ds", *future]],
    )
    models = [
        create_model(MODELS[0], h=DAY, season_length=DAY),
        create_model(MODELS[1], h=DAY, season_length=DAY,
                     context_length=672, num_samples=3),
        GridTunedWindowModel(
            direct_ridge_grid(
                historical_covariate_cols=(MEASURED_GHI, "lmd_temperature"),
                future_covariate_cols=(GHI, "nwp_directirrad", "nwp_temperature"),
                lags=(2, 4), context_lengths=(672,), alphas=(0.1, 1.0),
                lower_bound=0,
            ),
            alias=MODELS[2], inner_h=DAY, inner_step_size=DAY, seasonality=DAY,
        ),
    ]
    result = train_validation_test(
        data, models, h=DAY, step_size=DAY, seasonality=DAY, top_k=len(MODELS),
    )
    save_pipeline_result(result, output)
    return frame


def change_score(ghi, starts):
    scores = []
    for start in starts:
        previous = ghi[start - DAY:start]
        current = ghi[start:start + DAY]
        denominator = np.maximum(previous, current).sum()
        scores.append(np.abs(current - previous).sum() / denominator if denominator else 0)
    return np.array(scores)


def summarize(frame, output):
    config = json.loads((output / "selection.json").read_text(encoding="utf-8"))
    boundaries = {key: pd.Timestamp(value) for key, value in config["boundaries"].items()}
    index = pd.Index(frame.ds)
    ghi = frame[GHI].to_numpy().clip(min=0)
    training_end = index.get_loc(boundaries["train_end"]) + 1
    test_start = index.get_loc(boundaries["test_start"])
    phase = test_start % DAY
    first_training = DAY + phase
    training_scores = change_score(ghi, range(first_training, training_end - DAY + 1, DAY))
    threshold = float(np.median(training_scores))

    forecasts = pd.read_csv(output / "test_comparison_forecasts.csv",
                            parse_dates=["ds", "origin"])
    forecasts = forecasts.loc[forecasts.model.isin(MODELS)].copy()
    keys = ["origin", "ds"]
    assert forecasts.groupby(keys).model.nunique().eq(len(MODELS)).all()
    assert not forecasts.duplicated([*keys, "model"]).any()
    origins = pd.DatetimeIndex(sorted(forecasts.origin.unique()))
    starts = index.get_indexer(origins) + 1
    assert np.all(starts > 0) and np.all(starts >= test_start)
    windows = pd.DataFrame({"origin": origins, "nwp_change": change_score(ghi, starts)})
    windows["scenario"] = np.where(
        windows.nwp_change <= threshold, "lower_change", "higher_change",
    )
    assert windows.scenario.nunique() == 2
    forecasts = forecasts.merge(windows, on="origin", validate="many_to_one")
    scores = forecasts.groupby(["scenario", "model"], as_index=False).agg(
        windows=("origin", "nunique"), points=("ds", "size"),
        mae=("absolute_error", "mean"), rmse=("squared_error", "mean"),
    )
    scores["rmse"] = np.sqrt(scores.rmse)
    scores.sort_values(["scenario", "mae"]).to_csv(output / "scenario_scores.csv", index=False)
    plot_scenarios(scores, output)
    by_window = forecasts.groupby(["origin", "scenario", "model"], as_index=False).agg(
        mae=("absolute_error", "mean"), nwp_change=("nwp_change", "first"),
    )
    by_window.to_csv(output / "window_scores.csv", index=False)
    high = by_window.loc[(by_window.scenario == "higher_change") &
                         (by_window.model == MODELS[0])]
    case = high.sort_values(["mae", "origin"], ascending=[False, True]).iloc[0]
    plot_case(frame, forecasts, case, output, threshold, len(training_scores))


def plot_scenarios(scores, output):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    scenarios = ["lower_change", "higher_change"]
    positions = np.arange(len(scenarios))
    color = ["#A36422", "#365DA9", "#008779"]
    for axis, metric in zip(axes, ("mae", "rmse")):
        for i, model in enumerate(MODELS):
            values = scores.loc[scores.model == model].set_index("scenario").loc[scenarios, metric]
            axis.bar(positions + (i - 1) * 0.23, values, 0.21, color=color[i], label=model)
        counts = scores.groupby("scenario").windows.first()
        axis.set_xticks(positions, [f"{s.replace('_', ' ').capitalize()} ({counts[s]})" for s in scenarios])
        axis.set_ylabel(f"{metric.upper()} (PVOD units)")
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False)
    fig.savefig(output / "scenario_comparison.png", dpi=160)
    plt.close(fig)


def plot_case(frame, forecasts, case, output, threshold, n_training):
    selected = forecasts.loc[forecasts.origin == case.origin].copy()
    start = selected.ds.min()
    dates = pd.DatetimeIndex(sorted(selected.ds.unique()))
    previous = frame.set_index("ds").loc[dates - pd.Timedelta(days=1)].set_axis(dates)
    current = frame.set_index("ds").loc[dates]
    comparison_columns = ["ds", "model", "absolute_error"]
    selected[comparison_columns].to_csv(output / "case_errors.csv", index=False)
    case_mae = selected.groupby("model").absolute_error.mean()
    facts = {
        "training_windows": n_training,
        "scenario_threshold": threshold,
        "origin": case.origin.isoformat(),
        "target_start": start.isoformat(),
        "target_end": dates[-1].isoformat(),
        "nwp_change": float(case.nwp_change),
        "mae": {name: float(case_mae[name]) for name in MODELS},
        "previous_observed_ghi_peak": float(previous[MEASURED_GHI].max()),
        "target_observed_ghi_peak": float(current[MEASURED_GHI].max()),
        "target_nwp_ghi_peak": float(current[GHI].max()),
        "previous_power_peak": float(previous.y.max()),
        "target_power_peak": float(current.y.max()),
        "target_nwp_ghi_peak_time": current[GHI].idxmax().isoformat(),
        "target_observed_ghi_peak_time": current[MEASURED_GHI].idxmax().isoformat(),
    }
    (output / "case_summary.json").write_text(json.dumps(facts, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, layout="constrained")
    axes[0].plot(dates, current.y, color="#161A22", lw=2.2, label="Observed")
    base_cols = {"SeasonalNaive": "#A36422", "AutoRidge": "#365DA9",
                 "DirectRidgeTuned": "#008779"}
    for name, group in selected.groupby("model"):
        axes[0].plot(group.ds, group.y_pred, color=base_cols[name], label=name)
    axes[0].set_ylabel("Power (PVOD units)")
    axes[0].set_title(f"High-error test window starting {start:%Y-%m-%d %H:%M}")
    axes[1].plot(dates, current[MEASURED_GHI], color="#161A22", lw=2.2,
                 label="Observed irradiance")
    axes[1].plot(dates, current[GHI], color="#008779", label="Target NWP")
    axes[1].plot(dates, previous[MEASURED_GHI], color="#A36422", ls="--",
                 label="Previous-day observed")
    for axis in axes:
        axis.axvline(current[MEASURED_GHI].idxmax(), color="#526775", ls=":", lw=1.1)
    axes[1].set_ylabel("Irradiance (W/m²)")
    axes[1].set_xlabel("Target timestamp")
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.legend(frameon=False, ncols=2)
    fig.savefig(output / "high_error_case.png", dpi=160)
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
    parser.add_argument("--repo", type=Path,
                        default=default_repo())
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    package = args.repo.resolve() / "packages/energy-expert"
    output = Path(__file__).resolve().parent / "results"
    output.mkdir(exist_ok=True)
    if args.summarize_only:
        sys.path[:0] = [str(package), str(package / "examples")]
        from pvod_split_pipeline import load_station
        frame = load_station(package / "dataset/PVOD/station00.csv")
    else:
        frame = run_pipeline(package, output)
    summarize(frame, output)


if __name__ == "__main__":
    main()
