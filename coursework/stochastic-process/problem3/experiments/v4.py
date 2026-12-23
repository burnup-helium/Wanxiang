"""Day-ahead PV power with weather regimes and lagged irradiance error calibration.

Only fit() sees the public training rows. Each predict() is independent.
The envelope and logit scale are specific to the supplied simulator.
"""
from dataclasses import dataclass

import numpy as np

SLOTS = 96
HOURS = np.arange(SLOTS, dtype=float)[None, :]
TEMP_CYCLE = 5 * np.cos(2 * np.pi * (HOURS - 56) / SLOTS)
EXPONENT = 1.18
IRRADIANCE_FLOOR = .13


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
    season = (duration - 48) / 8.4
    # Seasonal daylight ceiling, specific to this simulator.
    ceiling = curve * (810 + 170 * season)
    anomaly = (temp - index).mean(1) - 13.4 * season[:, 0]
    return signal, anomaly, ceiling


@dataclass(frozen=True)
class Model:
    transitions: dict
    prevalence: np.ndarray
    centers: np.ndarray
    spreads: np.ndarray
    regressions: np.ndarray
    noise: np.ndarray
    efficiency: dict
    calibration: np.ndarray


def days(frame, column):
    return frame[column].to_numpy(dtype=float).reshape(-1, SLOTS)


def daylight(ceiling):
    return ceiling > .1 * ceiling.max(axis=1, keepdims=True)


def measured_logit(measured, ceiling):
    ratio = measured / np.maximum(ceiling, .001)
    return np.log(np.maximum(ratio - IRRADIANCE_FLOOR, .001) / np.maximum(1 - ratio, .001))


def weather_proxy(measured, ceiling):
    """Use only completed days. A common scale avoids compressing bright-day changes."""
    index = measured_logit(measured, ceiling)
    mask = daylight(ceiling)
    pairs = mask[:, 1:] & mask[:, :-1]
    energy = (np.diff(index)**2 * pairs).sum(1)
    rms = np.sqrt(energy / pairs.sum(1).clip(1))
    level = (index * mask).sum(1) / mask.sum(1).clip(1)
    # Training data show distinct clusters of 15-minute changes. For the two
    # quieter regimes, the daily level separates dim from clear conditions.
    return np.where(rms > .47, 1, np.where(level > 0., 2, 0))


def daily_level(signal):
    # With autocorrelated errors, the endpoints carry more independent
    # information about the daily intercept than adjacent interior points.
    return .75 * signal.mean(1) + .125 * (signal[:, 0] + signal[:, -1])


def descriptors(signal, temperature_anomaly):
    innovations = signal[:, 1:] - .94 * signal[:, :-1]
    return np.column_stack([daily_level(signal), np.log(innovations.std(1).clip(.001)),
                            temperature_anomaly])


def design(signal):
    level = np.broadcast_to(daily_level(signal)[:, None], signal.shape)
    return np.stack([np.ones_like(signal), level, signal - level], axis=-1)


def fit_expert(signal, measured, ceiling):
    """Fit separate daily and intraday slopes on a bounded log-odds scale."""
    mask = daylight(ceiling)
    y = measured_logit(measured, ceiling)[mask]
    level = daily_level(signal).mean()
    x = design(signal)[mask, 1:].copy()
    x[:, 0] -= level
    slopes = np.linalg.lstsq(x, y - y.mean(), rcond=None)[0]
    # Match the slope of 15-minute changes using only consecutive daylight
    # pairs from this fold. This estimate is insensitive to daily bias.
    adjacent = mask[:, 1:] & mask[:, :-1]
    target = np.zeros_like(signal)
    target[mask] = y
    dx = np.diff(signal)[adjacent]
    dy = np.diff(target)[adjacent]
    short_slope = np.clip(dx @ dy / max(dx @ dx, 1e-8), 0., 1.)
    prior = np.array([.2, short_slope])
    count = len(signal)
    sigma = np.std(y - x @ slopes)
    # Regularize the daily sensitivity and the response to short changes
    # more strongly than the regime intercept on short training prefixes.
    slopes = (count * slopes + 300 * prior) / (count + 300)
    center = (count * y.mean() + 100 * level) / (count + 100)
    return [center - level * slopes[0], slopes[0], slopes[1]], max(.05, sigma)


def fit_power(x, y):
    """Anchor poorly identified temperature and curvature terms to a PV response."""
    shape = np.array([1., -.10, -.08, 0.])
    p = x @ shape
    anchor = shape * ((p @ y) / max(p @ p, 1e-8))
    penalty = np.diag([.02, 100., 100., 100.])
    return np.linalg.solve(x.T @ x + penalty, x.T @ y + penalty @ anchor)


def power_design(ghi, temp):
    g = ghi / 1000
    return np.stack([g, g**2, g * (temp - 15) / 20, g**3], axis=-1)


def completed_error(signal, observed, ceiling, labels, regressions):
    """Mean daylight residual against the unadjusted expert for each completed day."""
    fitted = np.einsum("ntp,np->nt", design(signal), regressions[labels])
    mask = daylight(ceiling)
    error = (measured_logit(observed, ceiling) - fitted) * mask
    return error.sum(1) / mask.sum(1).clip(1)


def fit_calibration(blocks, centers, regressions):
    """Fit a robust power correction per regime, using consecutive days within a site."""
    pairs = []
    for ceiling, z, obs, state, anomaly, temp, power, coeff in blocks:
        residual = completed_error(z, obs, ceiling, state, regressions)
        # Linearize the PV response around the predicted logit. This weights
        # a shift in irradiance by how much it actually changes power.
        level = np.einsum("ntp,np->nt", design(z), regressions[state])
        index = 1 / (1 + np.exp(-level))
        ghi = ceiling * (IRRADIANCE_FLOOR + (1 - IRRADIANCE_FLOOR) * index)
        adjusted = temp - .4 * (anomaly - centers[state, 2])[:, None]
        error = power - power_design(ghi, adjusted) @ coeff
        g = ghi / 1000
        slope = (coeff[0] + 2 * coeff[1] * g + coeff[2] * (adjusted - 15) / 20
                 + 3 * coeff[3] * g**2)
        jac = slope * ceiling / 1000 * (1 - IRRADIANCE_FLOOR) * index * (1 - index)
        pairs.append((residual[:-1], state[1:], daylight(ceiling)[1:], error[1:], jac[1:]))

    lag, states, valid, errors, jac = (np.concatenate(part) for part in zip(*pairs))
    params = np.zeros((3, 4))
    params[:, 1] = 1.
    for k in range(3):
        use = states == k
        if use.sum() < 3:
            continue
        x = lag[use]
        center, scale = x.mean(), max(x.std(), 1e-6)
        daily = np.column_stack([np.ones(len(x)), ((x - center) / scale).clip(-2.5, 2.5)])
        design_matrix = (daily[:, None, :] * jac[use, :, None])[valid[use]]
        target = errors[use][valid[use]]
        if len(target) == 0:
            continue
        # Smooth absolute loss with a shrinkage penalty measured in days.
        penalty = 100 * len(target) / len(x) * np.mean(design_matrix[:, 1]**2)
        beta = np.zeros(2)
        for _ in range(4):
            diff = (target - design_matrix @ beta) / max(target.std(), 1e-8)
            weighted = design_matrix.T / np.sqrt(diff**2 + .2**2)
            lhs = weighted @ design_matrix + max(penalty, 1e-9) * np.eye(2)
            beta = np.linalg.solve(lhs, weighted @ target)
        params[k] = center, scale, beta[0], beta[1]
    return params


def fit(train):
    """Estimate transition probabilities, forecast likelihoods and power curves."""
    counts, efficiency, blocks = {}, {}, []
    for site, group in train.groupby("site"):
        group = group.sort_values("time")
        temp = days(group, "nwp_temp")
        z, anomaly, ceiling = sky_features(days(group, "nwp_ghi"), temp)
        obs = days(group, "lmd_ghi")
        label = weather_proxy(obs, ceiling)
        states = np.eye(3)[label]
        counts[site] = states[:-1].T @ states[1:]
        x = power_design(obs, days(group, "lmd_temp")).reshape(-1, 4)
        y = (group.power_mw / group.capacity_mw).to_numpy()
        efficiency[site] = fit_power(x, y)
        blocks.append((ceiling, z, obs, label, anomaly, temp, y.reshape(-1, SLOTS), efficiency[site]))

    pooled = sum(counts.values()) + 1.
    pooled /= pooled.sum(axis=1, keepdims=True)
    transitions = {}
    for site, local in counts.items():
        smoothed = local + 100 * pooled
        transitions[site] = smoothed / smoothed.sum(axis=1, keepdims=True)

    ceiling, signal, measured, labels, anomaly = (
        np.concatenate([block[i] for block in blocks]) for i in range(5))
    features = descriptors(signal, anomaly)
    centers, spreads, regressions, noise = [], [], [], []
    for k in range(3):
        group = labels == k
        # If a short training prefix omits a regime, borrow the pooled
        # response. Its transition weight still comes from the smoothed counts.
        if not group.any():
            group = np.ones(len(labels), dtype=bool)
        x = features[group]
        center = np.mean(x, axis=0)
        limits = np.array([3., .17, 10.])
        sd = np.clip(x - center, -limits, limits).std(axis=0)
        # Stabilize small-sample scales with a common prior, then allow
        # extra dispersion for the uncertain innovation statistic.
        sd = (len(x) * sd + 40 * np.array([1.2, .077, 4.2])) / (len(x) + 40)
        centers.append(center)
        spreads.append(sd * [.90, 1.25, 1.])
        coef, scale = fit_expert(signal[group], measured[group], ceiling[group])
        regressions.append(coef)
        noise.append(scale)
    # Similar within-regime dispersions for log volatility and temperature.
    # Pool their scales while retaining distinct regime means and level spreads.
    spreads = np.asarray(spreads)
    spreads[:, 1:] = spreads[:, 1:].mean(axis=0)
    freq = np.bincount(labels, minlength=3) + 1.
    centers, regressions = np.array(centers), np.array(regressions)
    calibration = fit_calibration(blocks, centers, regressions)
    return Model(transitions, freq / freq.sum(), centers, spreads,
                 regressions, np.array(noise), efficiency, calibration)


def mixture_median(curves, scales, weights):
    """Pointwise median of a mixture of symmetric logistic distributions."""
    lo, hi = np.full(SLOTS, -6.), np.full(SLOTS, 6.)
    for _ in range(18):
        mid = .5 * (lo + hi)
        below = weights @ np.tanh(.83 * (mid - curves) / scales[:, None]) < 0
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return .5 * (lo + hi)


def probabilities(logp):
    unscaled = np.exp(logp - logp.max())
    return unscaled / unscaled.sum()


def regime_power(models, site, curves, weights, ceiling, temp, anomaly,
                 use_median, use_temperature):
    if use_median:
        # The logistic transform is monotone, so it preserves quantiles.
        median = mixture_median(curves, models.noise, weights)
        index = 1 / (1 + np.exp(-median))
    else:
        # Approximate each component mean by integrating its quantile function.
        u = (np.arange(64) + .5) / 64
        samples = curves[:, :, None] + models.noise[:, None, None] * np.log(u / (1 - u)) / 1.66
        index = weights @ (1 / (1 + np.exp(-samples))).mean(2)
    ghi = ceiling * (IRRADIANCE_FLOOR + (1 - IRRADIANCE_FLOOR) * index)
    correction = .4 * (anomaly - weights @ models.centers[:, 2]) if use_temperature else 0.
    output = power_design(ghi, temp - correction) @ models.efficiency[site]
    return output.clip(0, 1)


def predict_variant(models, history, forecast, *, use_history=True, use_variation=True,
                    use_median=True, use_temperature=True, use_blend=True, use_calibration=True):
    order = np.argsort(forecast.time.to_numpy(), kind="stable")
    ordered = forecast.iloc[order]
    site = ordered.site.iloc[0]
    temp = days(ordered, "nwp_temp")
    z, anomaly, ceiling = sky_features(days(ordered, "nwp_ghi"), temp)
    prior = models.prevalence
    shifts = np.zeros(3)
    if use_history:
        # A first-order transition needs only the last completed day.
        last = history.sort_values("time").iloc[-SLOTS:]
        past_z, _, past_ceiling = sky_features(days(last, "nwp_ghi"), days(last, "nwp_temp"))
        observed = days(last, "lmd_ghi")
        state = weather_proxy(observed, past_ceiling)
        prior = models.transitions[site][state[0]]
        if use_calibration:
            lag = completed_error(past_z, observed, past_ceiling, state, models.regressions)[0]
            center, scale, intercept, slope = models.calibration.T
            shifts = intercept + slope * np.clip((lag - center) / scale, -2.5, 2.5)
    diff = (descriptors(z, anomaly) - models.centers) / models.spreads
    terms = -.5 * diff**2 - np.log(models.spreads)
    common = .85 * np.log(prior)
    if use_variation:
        common += terms[:, 1]
    temperature = terms[:, 2] if use_temperature else 0.
    weights = probabilities(1.5 * (common + 1.25 * terms[:, 0] + .5 * temperature))
    curves = models.regressions @ design(z)[0].T + shifts[:, None]

    def forecast_power(p):
        return regime_power(models, site, curves, p, ceiling[0], temp[0], anomaly[0],
                            use_median, use_temperature)

    output = forecast_power(weights)
    if use_blend:
        # A nearly tied posterior can move the median between distant modes.
        # Blend power forecasts with a softer rule, at most half by weight.
        soft = probabilities(common + terms[:, 0] + .25 * temperature)
        uncertainty = min(1., 2 * (1 - weights.max()))
        output += .5 * uncertainty**2 * (forecast_power(soft) - output)
    mw = output * ordered.capacity_mw.to_numpy()
    return mw[np.argsort(order)]


def predict(models, history, forecast):
    """Return 96 finite forecasts in MW, following the caller's input order."""
    return predict_variant(models, history, forecast)
