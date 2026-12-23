"""Compute problem-2 metrics and two scenario schemes from saved forecasts."""
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

DAY = 96
MODELS = ("SeasonalNaive", "AutoRidge", "DirectRidgeTuned")
GHI = "nwp_globalirrad"
OBSERVED_GHI = "lmd_totalirrad"


def load_station(repo):
    """Reuse the project's PVOD cleaning and complete-grid checks."""
    package = Path(repo).resolve() / "packages/energy-expert"
    sys.path[:0] = [str(package), str(package / "examples")]
    from pvod_split_pipeline import load_station as project_loader
    return project_loader(package / "dataset/PVOD/station00.csv")


def change_score(ghi, starts):
    scores = []
    for start in starts:
        previous = ghi[start - DAY:start]
        current = ghi[start:start + DAY]
        if len(previous) != DAY or len(current) != DAY:
            raise ValueError("Each scenario requires two complete adjacent windows")
        denominator = np.maximum(previous, current).sum()
        scores.append(np.abs(current - previous).sum() / denominator if denominator else 0.)
    return np.asarray(scores)


def window_features(frame, start, panel):
    target = frame.iloc[start:start + DAY]
    ghi = target[GHI].to_numpy().clip(0)
    level = float(ghi.mean())
    return {
        "panel": panel,
        "origin": frame.ds.iloc[start - 1],
        "target_start": target.ds.iloc[0],
        "target_end": target.ds.iloc[-1],
        "level": level,
        "rough": float(np.sqrt(np.mean(np.diff(ghi) ** 2)) / max(level, 1.)),
        "mean_power": float(target.y.mean()),
        "mean_observed_ghi": float(target[OBSERVED_GHI].mean()),
    }


def match_windows(test):
    """Choose disjoint pairs by NWP alone, then compare power and errors."""
    candidates = []
    for a, b in combinations(test.itertuples(index=False), 2):
        low, high = sorted((a, b), key=lambda w: w.rough)
        mean = (low.level + high.level) / 2
        if mean <= 0 or low.rough <= 0:
            continue
        gap = abs(low.level - high.level) / mean
        ratio = high.rough / low.rough
        if gap <= 0.05 and ratio >= 1.2:
            candidates.append((gap, ratio, low, high))

    used = set()
    rows = []
    for gap, ratio, low, high in sorted(candidates, key=lambda pair: pair[0]):
        keep = low.origin not in used and high.origin not in used
        if keep:
            used.update([low.origin, high.origin])
        rows.append({
            "low_start": low.target_start, "high_start": high.target_start,
            "relative_gap": gap, "rough_ratio": ratio, "selected": keep,
            "power_delta": high.mean_power - low.mean_power,
            **{m + "_mae_delta": getattr(high, m + "_mae") - getattr(low, m + "_mae")
               for m in MODELS},
        })
    return pd.DataFrame(rows)


def summarize(frame, predictions_dir, output):
    predictions_dir, output = Path(predictions_dir), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    selection_path = predictions_dir / "selection.json"
    forecast_path = predictions_dir / "test_comparison_forecasts.csv"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    boundaries = {key: pd.Timestamp(value) for key, value in selection["boundaries"].items()}
    index = pd.Index(frame.ds)
    train_end = index.get_loc(boundaries["train_end"]) + 1
    test_start = index.get_loc(boundaries["test_start"])
    test_end = index.get_loc(boundaries["test_end"]) + 1
    phase = test_start % DAY
    training_starts = list(range(DAY + phase, train_end - DAY + 1, DAY))
    test_starts = list(range(test_start, test_end - DAY + 1, DAY))
    if not training_starts or not test_starts:
        raise ValueError("The split must contain complete training and test windows")
    ghi = frame[GHI].to_numpy().clip(0)
    training_changes = change_score(ghi, training_starts)
    threshold = float(np.median(training_changes))

    forecasts = pd.read_csv(forecast_path, parse_dates=["origin", "ds"])
    forecasts = forecasts.loc[forecasts.model.isin(MODELS)].copy()
    if set(forecasts.model) != set(MODELS):
        raise ValueError("Predictions for all three methods are required")
    assert not forecasts.duplicated(["model", "origin", "ds"]).any()
    assert forecasts.groupby(["origin", "model"]).size().eq(DAY).all()
    assert forecasts.groupby(["origin", "ds"]).model.nunique().eq(len(MODELS)).all()
    assert np.isfinite(forecasts[["y", "y_pred"]].to_numpy()).all()
    expected_origins = set(frame.ds.iloc[np.asarray(test_starts) - 1])
    assert set(forecasts.origin) == expected_origins
    measured = frame.set_index("ds").y.reindex(forecasts.ds).to_numpy()
    np.testing.assert_allclose(measured, forecasts.y, rtol=0, atol=1e-10)
    for origin, group in forecasts.groupby("origin"):
        expected_dates = pd.date_range(origin + pd.Timedelta(minutes=15), periods=DAY, freq="15min")
        for _, method in group.groupby("model"):
            assert pd.DatetimeIndex(method.sort_values("ds").ds).equals(expected_dates)
    forecasts["error"] = forecasts.y_pred - forecasts.y
    forecasts["absolute_error"] = forecasts.error.abs()
    forecasts["squared_error"] = forecasts.error ** 2

    windows = pd.DataFrame([
        window_features(frame, start, panel)
        for panel, starts in (("train", training_starts), ("test", test_starts))
        for start in starts
    ])
    windows["nwp_change"] = np.r_[training_changes, change_score(ghi, test_starts)]
    windows["scenario"] = np.where(windows.nwp_change <= threshold, "lower_change", "higher_change")
    training = windows.loc[windows.panel == "train"]
    tertiles = training.level.quantile([1 / 3, 2 / 3]).to_numpy()
    windows["level_bin"] = np.searchsorted(tertiles, windows.level, side="left")
    medians = training.groupby(np.searchsorted(tertiles, training.level, side="left")).rough.median()
    if set(medians.index) != {0, 1, 2}:
        raise ValueError("Training data cannot support all three level bins")
    windows["rough_group"] = np.where(
        windows.rough <= windows.level_bin.map(medians), "low", "high")
    test = windows.loc[windows.panel == "test"]
    forecasts = forecasts.merge(test[["origin", "scenario"]], on="origin", validate="m:1")

    def metrics(keys):
        result = forecasts.groupby(keys, as_index=False).agg(
            windows=("origin", "nunique"), points=("ds", "size"),
            mae=("absolute_error", "mean"), mse=("squared_error", "mean"),
            bias=("error", "mean"))
        result["rmse"] = np.sqrt(result.pop("mse"))
        return result

    overall = metrics(["model"])
    scenarios = metrics(["scenario", "model"])
    by_window = metrics(["origin", "scenario", "model"])
    by_window["nwp_change"] = by_window.origin.map(test.set_index("origin").nwp_change)
    for name, method in by_window.groupby("model"):
        windows = windows.merge(
            method[["origin", "mae", "bias"]].rename(
                columns={"mae": name + "_mae", "bias": name + "_bias"}),
            on="origin", how="left", validate="1:1")
    test = windows.loc[windows.panel == "test"]
    aggregation = {
        "n": ("origin", "size"), "mean_forecast": ("level", "mean"),
        "roughness": ("rough", "mean"), "mean_power": ("mean_power", "mean"),
        "measured_ghi": ("mean_observed_ghi", "mean"),
        **{name + "_mae": (name + "_mae", "mean") for name in MODELS},
    }
    strata = test.groupby(["level_bin", "rough_group"]).agg(**aggregation)
    all_bins = pd.MultiIndex.from_product([range(3), ["low", "high"]],
                                         names=["level_bin", "rough_group"])
    strata = strata.reindex(all_bins).reset_index()
    strata["n"] = strata.n.fillna(0).astype(int)

    # Pool all 96-point windows before taking the square root; empty strata stay NaN.
    strata_points = forecasts.merge(
        test[["origin", "level_bin", "rough_group"]],
        on="origin", validate="m:1")
    strata_rmse = (
        strata_points.groupby(["level_bin", "rough_group", "model"])
        .squared_error.mean().pow(0.5).unstack("model").reindex(all_bins)
    )
    for name in MODELS:
        strata[name + "_rmse"] = strata_rmse[name].to_numpy()

    case = by_window.loc[by_window.model == MODELS[0]].sort_values(
        ["mae", "origin"], ascending=[False, True]).iloc[0]
    selected = forecasts.loc[forecasts.origin == case.origin]
    dates = pd.DatetimeIndex(sorted(selected.ds.unique()))
    current = frame.set_index("ds").loc[dates]
    previous = frame.set_index("ds").loc[dates - pd.Timedelta(days=1)]
    case_summary = {
        "origin": case.origin.isoformat(),
        "target_start": dates[0].isoformat(), "target_end": dates[-1].isoformat(),
        "nwp_change": float(case.nwp_change), "scenario": case.scenario,
        "scenario_threshold": threshold, "training_windows": len(training_starts),
        "mae": selected.groupby("model").absolute_error.mean().to_dict(),
        "previous_power_peak": float(previous.y.max()),
        "target_power_peak": float(current.y.max()),
        "target_nwp_ghi_mae": float(abs(current[GHI] - current[OBSERVED_GHI]).mean()),
    }
    tables = {
        "test_comparison_scores": overall, "scenario_scores": scenarios,
        "window_scores": by_window, "windows": windows, "strata": strata,
        "pairs": match_windows(test),
        "case_errors": selected[["ds", "model", "absolute_error"]],
    }
    for name, table in tables.items():
        table.to_csv(output / (name + ".csv"), index=False)
    (output / "case_summary.json").write_text(
        json.dumps(case_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    facts = {
        "boundaries": selection["boundaries"],
        "training_windows": len(training_starts), "test_windows": len(test_starts),
        "change_threshold": threshold, "level_tertiles": tertiles.tolist(),
        "roughness_medians": {str(key): float(value) for key, value in medians.items()},
        "test_above_training_level_max": int((test.level > training.level.max()).sum()),
        "hashes": {
            "selection": hashlib.sha256(selection_path.read_bytes()).hexdigest(),
            "forecasts": hashlib.sha256(forecast_path.read_bytes()).hexdigest(),
            "script": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
    }
    (output / "scenario_metadata.json").write_text(
        json.dumps(facts, ensure_ascii=False, indent=2), encoding="utf-8")
    print(overall.to_string(index=False))
    print(scenarios.to_string(index=False))
    print(strata.to_string(index=False))
    return facts
