"""Day-ahead PV forecasts using NWP and day-level history from the same site."""
from dataclasses import dataclass

import numpy as np


POINTS = 96
HISTORY_DAYS = 7
SMOOTHER = np.array([1, 2, 3, 2, 1]) / 9
DAY_WEIGHTS = np.exp(-np.arange(HISTORY_DAYS - 1, -1, -1) / 2)
DAY_WEIGHTS /= DAY_WEIGHTS.sum()
REGULARIZATION = 16.0
SHARED_REGULARIZATION = 4.0
ANALOG_COUNT = 12
ANALOG_WEIGHT = 0.25
ANALOG_SCALES = np.array([0.12, 0.19, 0.20, 0.05])
# Extra shrinkage for seasonal interactions and the less direct history terms.
SHRINKAGE = np.array([0, 0, 0, 0, 4, 4, 1, 0, 0.2, 0.8, 2])


@dataclass(frozen=True)
class SiteModel:
    static: np.ndarray
    adaptive: np.ndarray


@dataclass(frozen=True)
class AnalogDays:
    descriptors: np.ndarray
    normalized_output: np.ndarray
    gain: float


@dataclass(frozen=True)
class ForecastModel:
    calibration: np.ndarray
    analogs: dict


def day_rows(frame, column):
    return frame[column].to_numpy(dtype=float).reshape(-1, POINTS)


def solar_profile(daylight):
    """Unit-mean smooth daylight curve, based on the forecast's day length."""
    rank = np.cumsum(daylight, axis=1) - 0.5
    count = np.maximum(daylight.sum(axis=1, keepdims=True), 1)
    curve = np.maximum(np.sin(np.pi * np.clip(rank / count, 0, 1)), 0) * daylight
    mean = curve.mean(axis=1, keepdims=True)
    return curve / np.maximum(mean, 1e-6)


def features(irradiance, temperature, historical_actual, historical_forecast):
    """Create matched training/inference features without target-day observations."""
    daylight = irradiance > 0
    profile = solar_profile(daylight)
    smooth = np.stack([np.convolve(day, SMOOTHER, mode="same") for day in irradiance])
    smooth *= daylight
    amplitude = smooth.mean(axis=1, keepdims=True)
    day_length = daylight.mean(axis=1, keepdims=True)
    skies = amplitude / np.maximum(day_length, 0.1)
    temp = (temperature - 15) / 20
    nominal = amplitude * profile
    last = historical_actual[:, -1:] - amplitude
    recent = historical_actual @ DAY_WEIGHTS
    recent = recent[:, None] - amplitude
    bias = (historical_actual - historical_forecast) @ DAY_WEIGHTS
    bias = bias[:, None]
    spread = historical_actual.std(axis=1, keepdims=True)
    static = np.stack([
        profile * day_length,
        nominal,
        smooth - nominal,
        irradiance - smooth,
        nominal * skies,
        nominal * (day_length - 0.5),
        smooth * temp,
    ], axis=-1)
    adaptive = np.concatenate([
        static,
        np.stack([profile * last, profile * recent, profile * bias,
                  profile * spread], axis=-1),
    ], axis=-1)
    return daylight, static, adaptive


def robust_coefficients(x, y, strength):
    """Fit a regularized smooth approximation to the absolute-error loss."""
    scale = np.maximum(np.sqrt((x ** 2).mean(axis=0)), 0.01)
    z = x / scale
    coef = np.zeros(z.shape[1])
    penalty = np.diag(0.005 + strength * SHRINKAGE[:z.shape[1]])
    for _ in range(18):
        w = 1 / np.sqrt((y - z @ coef) ** 2 + 0.015 ** 2)
        weighted = z.T * (w / len(z))
        coef = np.linalg.solve(weighted @ z + penalty, weighted @ y)
    return coef / scale


def training_blocks(train):
    for site, frame in train.groupby("site", sort=False):
        frame = frame.sort_values("time")
        forecast = day_rows(frame, "nwp_ghi") / 1000
        actual_curve = day_rows(frame, "lmd_ghi") / 1000
        actual = actual_curve.mean(axis=1)
        nwp_daily = forecast.mean(axis=1)
        historical_actual = np.lib.stride_tricks.sliding_window_view(
            actual[:-1], HISTORY_DAYS,
        )
        historical_forecast = np.lib.stride_tricks.sliding_window_view(
            nwp_daily[:-1], HISTORY_DAYS,
        )
        mask, static, adaptive = features(
            forecast[HISTORY_DAYS:], day_rows(frame, "nwp_temp")[HISTORY_DAYS:],
            historical_actual, historical_forecast,
        )
        y = day_rows(frame, "power_mw") / day_rows(frame, "capacity_mw")
        yield site, forecast, actual_curve, y, static[mask], adaptive[mask], y[HISTORY_DAYS:][mask]


def fit_calibration(train, strength):
    """Fit the previous per-site method for the historical and NWP-only controls."""
    models = {}
    for site, _, _, _, static_x, adaptive_x, y in training_blocks(train):
        models[site] = SiteModel(
            robust_coefficients(static_x, y, strength),
            robust_coefficients(adaptive_x, y, strength),
        )
    return models


def _sample_inputs(history, forecast):
    history = history.sort_values("time")
    # Preserve the caller's row order even if it differs from chronological order.
    order = np.argsort(forecast["time"].to_numpy(), kind="stable")
    ordered = forecast.iloc[order]
    mask, static, adaptive = features(
        day_rows(ordered, "nwp_ghi") / 1000, day_rows(ordered, "nwp_temp"),
        day_rows(history, "lmd_ghi").mean(axis=1)[None, :] / 1000,
        day_rows(history, "nwp_ghi").mean(axis=1)[None, :] / 1000,
    )
    return history, ordered, np.argsort(order), mask[0], static[0], adaptive[0]


def predict_variants(models, history, forecast):
    model = models[forecast["site"].iloc[0]]
    _, ordered, inverse, mask, static, adaptive = _sample_inputs(history, forecast)
    capacity = ordered["capacity_mw"].to_numpy(dtype=float)
    return {
        name: (np.where(mask, np.clip(design @ coef, 0, 1), 0) * capacity)[inverse]
        for name, design, coef in [
            ("NWP only", static, model.static),
            ("NWP + history", adaptive, model.adaptive),
        ]
    }


def _daylight_mean(curve):
    coverage = (curve > 0).mean(axis=1)
    return curve.mean(axis=1) / np.maximum(coverage, 0.1)


def _day_descriptors(irradiance, previous_intensity):
    daylight = irradiance > 0
    profile = solar_profile(daylight)
    curve_deviation = np.abs(irradiance - irradiance.mean(axis=1, keepdims=True) * profile)
    return np.column_stack((
        _daylight_mean(irradiance), previous_intensity, daylight.mean(axis=1),
        curve_deviation.mean(axis=1),
    ))


def fit_shared(train, strength):
    """Fit a common irradiance response in gain-normalized units, using train only."""
    predictors, targets, catalogs = [], [], {}
    for site, nwp, observed, fraction, _, design, target in training_blocks(train):
        gain = float(np.sum(observed * fraction) / np.maximum(np.sum(observed ** 2), 1e-6))
        gain = max(gain, 1e-4)
        predictors.append(design)
        targets.append(target / gain)
        day_fraction = (nwp[1:] > 0).mean(axis=1)
        catalogs[site] = AnalogDays(
            _day_descriptors(nwp[1:], _daylight_mean(observed[:-1])),
            fraction[1:].mean(axis=1) / np.maximum(day_fraction, 0.1) / gain,
            gain,
        )
    coef = robust_coefficients(
        np.concatenate(predictors), np.concatenate(targets), strength,
    )
    return ForecastModel(coef, catalogs)


def predict_components(models, history, forecast, count=ANALOG_COUNT, weight=ANALOG_WEIGHT):
    """Return the shared and analog-adjusted forecasts for the same test sample."""
    catalog = models.analogs[forecast["site"].iloc[0]]
    history, ordered, inverse, mask, _, design = _sample_inputs(history, forecast)
    capacity = ordered["capacity_mw"].to_numpy(dtype=float)
    shared = np.where(mask, np.clip(design @ models.calibration * catalog.gain, 0, 1), 0)
    target_ghi = day_rows(ordered, "nwp_ghi") / 1000
    previous_ghi = day_rows(history, "lmd_ghi")[-1:] / 1000
    descriptors = _day_descriptors(target_ghi, _daylight_mean(previous_ghi))[0]
    distance = np.square((catalog.descriptors - descriptors) / ANALOG_SCALES).sum(axis=1)
    neighbors = np.argsort(distance, kind="stable")[:count]
    nearest_distances = distance[neighbors]
    weights = np.exp(-0.5 * (nearest_distances - nearest_distances.min()))
    order = np.argsort(catalog.normalized_output[neighbors], kind="stable")
    center = np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2)
    analog_mean = catalog.normalized_output[neighbors[order[center]]] * mask.mean() * catalog.gain
    correction = weight * (analog_mean - shared.mean()) * solar_profile(mask[None, :])[0]
    revised = np.clip(shared + correction, 0, 1)
    return (shared * capacity)[inverse], (revised * capacity)[inverse]


def fit(train):
    """Fit the frozen competition method with the selected regularization."""
    return fit_shared(train, SHARED_REGULARIZATION)


def predict(models, history, forecast):
    """Return all 96 target-day powers in MW, preserving the forecast row order."""
    return predict_components(models, history, forecast)[1]
