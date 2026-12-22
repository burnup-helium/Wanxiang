"""Run the three Route B methods and compute problem-2 scenario metrics."""
import argparse
from pathlib import Path
import sys

from scenarios import DAY, MODELS, GHI, OBSERVED_GHI, load_station, summarize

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
                historical_covariate_cols=(OBSERVED_GHI, "lmd_temperature"),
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=default_repo())
    parser.add_argument("--summarize-only", action="store_true",
                        help="Recompute metrics from existing predictions without training")
    parser.add_argument("--predictions-dir", type=Path,
                        help="Read selection.json and test_comparison_forecasts.csv here")
    parser.add_argument("--out-dir", type=Path,
                        default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    output = args.out_dir.resolve()
    if args.summarize_only or args.predictions_dir is not None:
        frame = load_station(args.repo)
        predictions = args.predictions_dir or output
    else:
        output.mkdir(parents=True, exist_ok=True)
        frame = run_pipeline(args.repo.resolve() / "packages/energy-expert", output)
        predictions = output
    summarize(frame, predictions, output)


if __name__ == "__main__":
    main()
