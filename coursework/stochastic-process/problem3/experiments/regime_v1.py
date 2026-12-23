"""Day-ahead PV power via three weather regimes and a mixture median.

Only fit() sees the public training rows. Each predict() is independent.
The envelope and logit scale are specific to the supplied simulator.
"""
from dataclasses import dataclass

import numpy as np

SLOTS = 96
HOURS = np.arange(SLOTS, dtype=float)[None, :]
TEMP_CYCLE = 5 * np.cos(2 * np.pi * (HOURS - 56) / SLOTS)
EXPONENT = 1.18


def sky_features(ghi, temp):
    """Fit a smooth daylight envelope and a temperature-linked fluctuation.

    The synthetic forecasts support G(t) ~ cos_+^p(pi*(t-c)/d) * (b + k*h(t)).
    h is the centred temperature after removal of the diurnal harmonic.
    Estimate c, d, b and k for each day independently by Gauss-Newton.
    """
    sunny = ghi > 0
    duration = np.maximum(sunny.sum(axis=1, keepdims=True), 1).astype(float)
    center = (HOURS * sunny).sum(axis=1, keepdims=True) / duration
    h = temp - TEMP_CYCLE
    h -= h.mean(axis=1, keepdims=True)
    level = ghi.max(axis=1, keepdims=True)
    scale = np.full_like(level, 220.)
    for _ in range(7):
        theta = np.pi * (HOURS - center) / duration
        cos = np.maximum(np.cos(theta), 0.) * sunny
        curve = cos ** EXPONENT
        amp = level + scale * h
        slope = EXPONENT * cos ** (EXPONENT - 1) * np.sin(theta) * amp / duration
        jac = np.stack((slope * np.pi, slope * theta, curve, curve * h), axis=2)
        jt = jac.transpose(0, 2, 1)
        error = ghi - curve * amp
        step = np.linalg.solve(jt @ jac + 1e-9 * np.eye(4), jt @ error[:, :, None])
        center += step[:, 0, :].clip(-1, 1)
        duration += step[:, 1, :].clip(-2, 2)
        level += step[:, 2, :]
        scale += step[:, 3, :]

    theta = np.pi * (HOURS - center) / duration
    curve = np.maximum(np.cos(theta), 0.) ** EXPONENT * sunny
    # The bounded index is measured in temperature-equivalent units.
    index = np.clip(h + level / scale.clip(50, 500), .571, 3.569)
    signal = np.log((index - .57) / (3.57 - index))
    envelope = curve * (740 + 17 * (duration - 48))
    return envelope, signal


@dataclass(frozen=True)
class Model:
    transitions: dict
    prevalence: np.ndarray
    centers: np.ndarray
    spreads: np.ndarray
    regressions: np.ndarray
    noise: np.ndarray
    efficiency: dict


def days(frame, column):
    return frame[column].to_numpy(dtype=float).reshape(-1, SLOTS)


def weather_proxy(measured, envelope):
    """Label training days or completed history days, never a target forecast."""
    ratio = measured / np.maximum(envelope, 1.)
    avg = measured.sum(1) / np.maximum(envelope.sum(1), 1.)
    daytime = envelope > 0.1 * envelope.max(1, keepdims=True)
    pairs = daytime[:, 1:] & daytime[:, :-1]
    rms = np.sqrt((np.diff(ratio)**2 * pairs).sum(1) / pairs.sum(1).clip(1))
    clear = (avg > .72) & (rms < .057)
    dim = (avg < .59) & (rms < .15 * avg + .014)
    return np.where(clear, 2, np.where(dim, 0, 1))


def descriptors(signal):
    innovations = signal[:, 1:] - .90 * signal[:, :-1]
    return np.column_stack([signal.mean(1), np.log(innovations.std(1).clip(.001))])


def design(signal):
    level = np.broadcast_to(signal.mean(1, keepdims=True), signal.shape)
    return np.stack([np.ones_like(signal), level, signal - level], axis=-1)


def fit_expert(signal, measured, envelope):
    mask = envelope > .12 * envelope.max(axis=1, keepdims=True)
    x = design(signal)[mask]
    y = measured[mask] / envelope[mask]
    coef = np.linalg.lstsq(x, y, rcond=None)[0]
    for _ in range(6):
        weighted = x.T / np.sqrt((y - x @ coef)**2 + .025**2)
        coef = np.linalg.solve(weighted @ x + np.diag([0., 150., 150.]), weighted @ y)
    return coef, max(.01, 1.5 * np.median(np.abs(y - x @ coef)))


def power_design(ghi, temp):
    g = ghi / 1000
    return np.stack([g, g**2, g * (temp - 15) / 20, g**3], axis=-1)


def fit(train):
    """Estimate transition probabilities, forecast likelihoods and power curves."""
    counts, efficiency, blocks = {}, {}, []
    for site, group in train.groupby("site"):
        group = group.sort_values("time")
        env, z = sky_features(days(group, "nwp_ghi"), days(group, "nwp_temp"))
        obs = days(group, "lmd_ghi")
        label = weather_proxy(obs, env)
        states = np.eye(3)[label]
        counts[site] = states[:-1].T @ states[1:]
        blocks.append((env, z, obs, label))
        x = power_design(obs, days(group, "lmd_temp")).reshape(-1, 4)
        y = (group.power_mw / group.capacity_mw).to_numpy()
        efficiency[site] = np.linalg.solve(x.T @ x + .1 * np.eye(4), x.T @ y)

    pooled = sum(counts.values()) + 1.
    pooled /= pooled.sum(axis=1, keepdims=True)
    transitions = {}
    for site, local in counts.items():
        smoothed = local + 30 * pooled
        transitions[site] = smoothed / smoothed.sum(axis=1, keepdims=True)

    env, signal, measured, labels = (np.concatenate(part) for part in zip(*blocks))
    features = descriptors(signal)
    centers, spreads, regressions, noise = [], [], [], []
    for k in range(3):
        group = labels == k
        x = features[group]
        center = np.median(x, axis=0)
        limits = np.array([3., .17])
        sd = np.clip(x - center, -limits, limits).std(axis=0)
        # Stabilize small-sample scales with a common prior, then allow
        # extra dispersion for the uncertain innovation statistic.
        sd = (len(x) * sd + 40 * np.array([1.2, .077])) / (len(x) + 40)
        centers.append(center)
        spreads.append(sd * [1., 1.2])
        coef, scale = fit_expert(signal[group], measured[group], env[group])
        regressions.append(coef)
        noise.append(scale)
    freq = np.bincount(labels, minlength=3) + 1.
    return Model(transitions, freq / freq.sum(), np.array(centers), np.array(spreads),
                 np.array(regressions), np.array(noise), efficiency)


def mixture_median(curves, scales, weights):
    """Pointwise median of a mixture of symmetric logistic distributions."""
    lo, hi = np.zeros(SLOTS), np.full(SLOTS, 1.2)
    for _ in range(18):
        mid = .5 * (lo + hi)
        below = weights @ np.tanh(.83 * (mid - curves) / scales[:, None]) < 0
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return .5 * (lo + hi)


def predict_variant(models, history, forecast, *, use_history=True, use_variation=True,
                    use_median=True):
    order = np.argsort(forecast.time.to_numpy(), kind="stable")
    ordered = forecast.iloc[order]
    site = ordered.site.iloc[0]
    temp = days(ordered, "nwp_temp")
    env, z = sky_features(days(ordered, "nwp_ghi"), temp)
    prior = models.prevalence
    if use_history:
        # A first-order transition needs only the last completed day.
        last = history.sort_values("time").iloc[-SLOTS:]
        past_env, _ = sky_features(days(last, "nwp_ghi"), days(last, "nwp_temp"))
        state = weather_proxy(days(last, "lmd_ghi"), past_env)[0]
        prior = models.transitions[site][state]
    diff = (descriptors(z) - models.centers) / models.spreads
    terms = -.5 * diff**2 - np.log(models.spreads)
    logp = np.log(prior) + (terms.sum(1) if use_variation else terms[:, 0])
    weights = np.exp(logp - logp.max())
    weights /= weights.sum()
    curves = models.regressions @ design(z)[0].T
    fraction = (mixture_median(curves, models.noise, weights)
                if use_median else weights @ curves)
    ghi = env[0] * fraction.clip(0, 1.2)
    output = power_design(ghi, temp[0]) @ models.efficiency[site]
    mw = output.clip(0, 1) * ordered.capacity_mw.to_numpy()
    return mw[np.argsort(order)]


def predict(models, history, forecast):
    """Return 96 finite forecasts in MW, following the caller's input order."""
    return predict_variant(models, history, forecast)
