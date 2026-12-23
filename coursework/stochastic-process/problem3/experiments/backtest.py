"""Reproduce report tables 5–7 from the public training data and a fixed calendar."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import baseline
import previous
import regime_v1
import regime_v2
import regime_v3
import v4
import hmm_model
import v6_ablation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import run
import solution

KEY = ["cutoff", "site", "date"]
FORECAST = ["site", "time", "capacity_mw", "nwp_ghi", "nwp_temp"]
EARLY = dict(ridge=baseline, shared=previous, V1=regime_v1, V2=regime_v2, V3=regime_v3)
CORE = dict(V4=v4, HMM=hmm_model, V6=solution)
VARIANTS = ["no_transition", "conditional_mean", "raw_hmm", "reference_gate",
            "single_entropy", "no_adjustment", "hard_state", "no_entropy", "one_day"]


def replay(calendar):
    data = run.load(ROOT / "train.csv")
    sites = {s: g.sort_values("time") for s, g in data.groupby("site")}
    early_keys = set(calendar.loc[calendar.suite.isin(["official", "development"]),
                                  KEY].itertuples(index=False, name=None))
    rows = []
    for cutoff, cases in calendar.drop_duplicates(KEY).groupby("cutoff"):
        train = data.loc[data.time < cutoff]
        models = {name: module.fit(train.copy()) for name, module in CORE.items()}
        diagnostic = v6_ablation.fit(train.copy())
        if any(key[0] == cutoff for key in early_keys):
            models.update({name: module.fit(train.copy()) for name, module in EARLY.items()})
            local = previous.fit_calibration(train, previous.REGULARIZATION)
        for case in cases.itertuples():
            frame = sites[case.site]
            i = frame.time.searchsorted(pd.Timestamp(case.date))
            history, target = frame.iloc[i-672:i], frame.iloc[i:i+96]
            assert len(history) == 672 and history.time.min() >= pd.Timestamp(cutoff)
            assert len(target) == 96 and target.time.iloc[0] == pd.Timestamp(case.date)
            forecast = target[FORECAST].copy()
            capacity, truth = target.capacity_mw.to_numpy(), target.power_mw.to_numpy()

            def loss(pred):
                assert pred.shape == (96,) and np.isfinite(pred).all()
                assert (pred >= 0).all() and (pred <= capacity).all()
                return 100 * np.mean(np.abs(pred - truth) / capacity)

            key = (cutoff, case.site, case.date)
            row = dict(zip(KEY, key))
            modules = CORE.copy()
            if key in early_keys:
                modules.update(EARLY)
                row["local"] = loss(previous.predict_variants(local, history, forecast)["NWP + history"])
            for name, module in modules.items():
                pred = module.predict(models[name], history.copy(), forecast.copy())
                row[name] = loss(pred)
                if name == "V6":
                    check, _, _, variants = v6_ablation.distribution(diagnostic, history, forecast)
                    np.testing.assert_allclose(pred, check, rtol=0, atol=1e-10)
                    row.update({k: loss(v) for k, v in variants().items()})
            rows.append(row)
        print(cutoff, len(rows), flush=True)
    return calendar.merge(pd.DataFrame(rows), on=KEY, validate="many_to_one")


def summarize(scores):
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    public = scores[scores.suite == "official"]
    dev = scores[scores.suite == "development"]
    expanded = scores[scores.suite == "expanded"]
    seasonal = scores[scores.suite == "seasonal"]
    stress = seasonal[seasonal.cutoff == "2025-08-19"]
    full = scores[scores.suite.isin(["expanded", "supplement", "official"])]
    assert not full.duplicated(["site", "date"]).any() and len(full) == 1011
    groups = dict(official=public, development=dev, expanded=expanded,
                  stress=stress, seasonal=seasonal, full=full)
    early = ["ridge", "local", "shared", "V1", "V2", "V3", *CORE]
    iterations = pd.DataFrame({k: groups[k][early].mean() for k in ["development", "official"]})
    comparison = pd.DataFrame.from_dict({
        name: dict(cases=len(g), **g[list(CORE)].mean().to_dict()) for name, g in groups.items()
    }, orient="index")
    ablation = full[["V6", *VARIANTS]].mean().to_frame("nMAE")
    ablation["delta_pp"] = ablation.nMAE - ablation.loc["V6", "nMAE"]
    for name, table in [("iterations", iterations), ("comparison", comparison),
                        ("ablation", ablation), ("sites", full.groupby("site")[list(CORE)].mean())]:
        table.to_csv(out / (name + ".csv"), float_format="%.8f", index_label="item")
        print(table.round(6))
    full[KEY + list(CORE) + VARIANTS].sort_values(["date", "site"]).to_csv(
        out / "daily.csv", index=False, float_format="%.8f")

    # Resample consecutive dates, keeping the three stations together.
    diff = full.V6 - full.V4
    x = diff.groupby(full.date).mean().sort_index().to_numpy()
    starts = np.random.default_rng(15).integers(len(x), size=(10000, (len(x)+7)//8, 1))
    samples = x[(starts + np.arange(8)) % len(x)].reshape(10000, -1)[:, :len(x)]
    interval = np.quantile(samples.mean(axis=1), [0.025, 0.975])
    print("V6 wins:", (diff < 0).sum(), "95% CI (pp):", interval.round(4))


if __name__ == "__main__":
    calendar = pd.read_csv(HERE / "calendar.csv")
    summarize(replay(calendar))
