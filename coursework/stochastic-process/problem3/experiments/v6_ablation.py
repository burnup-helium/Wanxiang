"""V6. Temperature/solar separation and power design adapted from LQC V4."""

from typing import NamedTuple
import numpy as np

SLOTS = 96
HOURS = np.arange(SLOTS, dtype=float)[None, :]
TEMP_CYCLE = 5 * np.cos(2 * np.pi * (HOURS - 56) / SLOTS)
EXPONENT = 1.18
IRRADIANCE_FLOOR = 0.13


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
    scale = np.full_like(level, 220.0)
    for _ in range(7):
        theta = np.pi * (HOURS - center) / duration
        cos = np.maximum(np.cos(theta), 0.0) * sunny
        curve = cos**EXPONENT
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
    curve = np.maximum(np.cos(theta), 0.0) ** EXPONENT * sunny
    # The bounded index is measured in temperature-equivalent units.
    index = np.clip(h + level / scale.clip(50, 500), 0.571, 3.569)
    signal = np.log((index - 0.57) / (3.57 - index))
    season = (duration - 48) / 8.4
    # Seasonal daylight ceiling, specific to this simulator.
    ceiling = curve * (810 + 170 * season)
    anomaly = (temp - index).mean(1) - 13.4 * season[:, 0]
    return signal, anomaly, ceiling


def days(frame, column):
    return frame[column].to_numpy(dtype=float).reshape(-1, SLOTS)


def daylight(ceiling):
    return ceiling > 0.1 * ceiling.max(axis=1, keepdims=True)


def measured_logit(measured, ceiling):
    ratio = measured / np.maximum(ceiling, 0.001)
    return np.log(
        np.maximum(ratio - IRRADIANCE_FLOOR, 0.001) / np.maximum(1 - ratio, 0.001)
    )


def power_design(ghi, temp):
    g = ghi / 1000
    return np.stack([g, g**2, g * (temp - 15) / 20, g**3], axis=-1)


def daily_level(signal):
    # With autocorrelated errors, the endpoints carry more independent
    # information about the daily intercept than adjacent interior points.
    return 0.75 * signal.mean(1) + 0.125 * (signal[:, 0] + signal[:, -1])


def reference_features(signal, temperature_anomaly):
    innovations = signal[:, 1:] - 0.94 * signal[:, :-1]
    return np.column_stack(
        [
            daily_level(signal),
            np.log(innovations.std(1).clip(0.001)),
            temperature_anomaly,
        ]
    )


class Model(NamedTuple):
    site: dict
    transition: np.ndarray
    initial: np.ndarray
    measured: tuple
    forecast: tuple
    heads: np.ndarray
    spread: np.ndarray
    pv: np.ndarray
    temperature: np.ndarray
    rho: float
    fallback: tuple


def norm(x):
    return x / x.sum(-1, keepdims=True).clip(1e-200)


def soft(z):
    return norm(np.exp(z - z.max(-1, keepdims=True)))


def observed(y, c):
    m = daylight(c)
    dif = m[:, 1:] & m[:, :-1]
    rms = np.sqrt((np.diff(y) ** 2 * dif).sum(1) / dif.sum(1).clip(1))
    return np.c_[(y * m).sum(1) / m.sum(1).clip(1), np.log(rms.clip(1e-6))]


def gls(z, rho):
    return ((1 - rho) * z.sum(1) + rho * (z[:, 0] + z[:, -1])) / (
        z.shape[1] * (1 - rho) + 2 * rho
    )


def features(z, anomaly, rho):
    mu = gls(z, rho)
    eps = z[:, 1:] - rho * z[:, :-1] - (1 - rho) * mu[:, None]
    energy = (eps**2).sum(1) + (1 - rho**2) * (z[:, 0] - mu) ** 2
    return np.c_[mu, energy / (z.shape[1] - 1), anomaly]


def moments(x, w):
    avg = w.T @ x / w.sum(0)[:, None].clip(1e-8)
    var = (w.T @ (x * x) / w.sum(0)[:, None].clip(1e-8) - avg**2).clip(1e-8)
    return avg, var


def log_measured(x, params):
    mu, var = params
    return -0.5 * ((x[:, None, :] - mu) ** 2 / var + np.log(var)).sum(-1)


def log_forecast(x, params):
    mu, var = params
    sq = (x[:, None, :] - mu) ** 2 / var
    a = -0.5 * (sq + np.log(var))
    a[:, :, 1] = -0.5 * (SLOTS - 1) * (x[:, 1, None] / mu[:, 1] + np.log(mu[:, 1]))
    return a.sum(-1)


def fb(lik, tr, initial):
    """Scaled forward/backward, each site's sequence starts separately."""
    n = len(lik)
    f = np.empty_like(lik)
    p = initial
    for j in range(n):
        v = p * lik[j]
        f[j] = v / v.sum()
        p = f[j] @ tr
    b = np.ones_like(lik)
    for j in range(n - 2, -1, -1):
        v = tr @ (b[j + 1] * lik[j + 1])
        b[j] = v / v.sum()
    xi = f[:-1, :, None] * tr * (b[1:] * lik[1:])[:, None, :]
    return norm(f * b), (xi / xi.sum((1, 2), keepdims=True)).sum(0)


def train_hmm(obs, fc, lengths):
    # V4's proxy is used only as the initial partition.
    ids = np.where(obs[:, 1] > np.log(0.47), 1, np.where(obs[:, 0] > 0, 2, 0))
    w = np.eye(3)[ids] + 1e-10
    cuts = np.cumsum(lengths)[:-1]
    tr = np.full((len(lengths), 3, 3), 1 / 3)
    for it in range(12):
        init = norm(w.sum(0) + 0.5)
        pars = moments(obs, w)
        nwp = moments(fc, w)
        nwp[0][:, 1] = nwp[0][:, 1].clip(1e-8)
        like = soft(log_measured(obs, pars) + log_forecast(fc, nwp))
        pairs = [fb(x, q, init) for x, q in zip(np.split(like, cuts), tr)]
        gamma = norm(np.vstack([p[0] for p in pairs]) + 1e-10)
        count = np.stack([p[1] for p in pairs])
        pooled = norm(count.sum(0) + 1.0)
        tr = norm(count + 100 * pooled)
        if it and np.max(abs(w - gamma)) < 1e-6:
            break
        w = gamma
    return tr, init, pars, nwp, gamma


def fit(train):
    """Estimate an AR(1) model, soft Markov transitions and shared response slopes."""
    frames = [(s, g.sort_values("time")) for s, g in train.groupby("site")]
    site = {s: i for i, (s, _) in enumerate(frames)}
    lengths = [len(g) // 96 for _, g in frames]

    def col(key):
        return np.concatenate([days(g, key) for _, g in frames])

    x, t, o, u, p, cap = map(
        col, ["nwp_ghi", "nwp_temp", "lmd_ghi", "lmd_temp", "power_mw", "capacity_mw"]
    )
    z, a, c = sky_features(x, t)
    y = measured_logit(o, c)
    # Estimate common within-day AR persistence by a two-lag variogram ratio.
    h = 16
    ratio = np.mean((z[:, h:] - z[:, :-h]) ** 2) / np.mean(np.diff(z) ** 2)
    rho = np.interp(
        ratio,
        np.sum(np.linspace(0, 0.999, 1000)[:, None] ** np.arange(h), 1),
        np.linspace(0, 0.999, 1000),
    )
    fc = features(z, a, rho)
    tr, pi, pars, nwp, w = train_hmm(observed(y, c), fc, lengths)
    mu = nwp[0][:, 0]
    mean = fc[:, 0]
    mask = daylight(c)
    pairs = mask[:, 1:] & mask[:, :-1]
    dz, dy = np.diff(z), np.diff(y)
    intra = (w.T @ (pairs * dz * dy).sum(1)) / (w.T @ (pairs * dz**2).sum(1)).clip(1e-8)
    dw = mask / mask.sum(1, keepdims=True).clip(1)
    diff = z - mean[:, None]
    yl = (dw * y).sum(1)[:, None] - (dw * diff).sum(1)[:, None] * intra
    centered = mean[:, None] - mu
    slope = np.sum(w * centered * yl) / np.sum(w * centered**2)
    level = (w * yl).sum(0) / w.sum(0)
    center = (level + mu) * 0.5
    heads = np.stack([center - slope * mu, np.full(3, slope), intra], 1)
    residual = y[:, None, :] - (
        heads[:, 0][None, :, None]
        + slope * mean[:, None, None]
        + diff[:, None, :] * intra[None, :, None]
    )
    spread = np.sqrt((w * (dw[:, None, :] * residual**2).sum(2)).sum(0) / w.sum(0))
    pv = []
    for xi, yi in zip(
        np.split(power_design(o, u), np.cumsum(lengths)[:-1]),
        np.split(p / cap, np.cumsum(lengths)[:-1]),
    ):
        pv.append(np.linalg.lstsq(xi.reshape(-1, 4), yi.ravel(), rcond=None)[0])
    t_err = (u - t).mean(1)
    design = np.c_[w, a - w @ nwp[0][:, 2]]
    temperature = np.linalg.lstsq(design, t_err, rcond=None)[0]
    # V4-style reference likelihood, using soft state assignments.
    ref = reference_features(z, a)
    stats = []
    for k in range(3):
        weight = w[:, k]
        size = weight.sum()
        mean = np.average(ref, axis=0, weights=weight)
        deviation = (ref - mean).clip(
            -np.array([3.0, 0.17, 10.0]), np.array([3.0, 0.17, 10.0])
        )
        centered = deviation - np.average(deviation, axis=0, weights=weight)
        sd = np.sqrt(np.average(centered**2, axis=0, weights=weight))
        sd = (size * sd + 40 * np.array([1.2, 0.077, 4.2])) / (size + 40)
        stats.append((mean, sd * [0.90, 1.25, 1.0]))
    ref_mu, ref_sd = map(np.array, zip(*stats))
    ref_sd[:, 1:] = ref_sd[:, 1:].mean(0)
    return Model(
        site,
        tr,
        pi,
        pars,
        nwp,
        heads,
        spread,
        np.asarray(pv),
        temperature,
        rho,
        (ref_mu, ref_sd),
    )


# All cases share these calibration settings. No date or site lookup.
CORRECTION = 0.10
TEMPERATURE = 3.0


def distribution(model, history, forecast):
    site = model.site[forecast.site.iloc[0]]
    order = np.argsort(forecast.time.to_numpy(), kind="stable")
    f = forecast.iloc[order]
    h = history.sort_values("time")
    hz, ha, hc = sky_features(days(h, "nwp_ghi"), days(h, "nwp_temp"))
    hy = measured_logit(days(h, "lmd_ghi"), hc)
    hf = features(hz, ha, model.rho)
    obs = observed(hy, hc)
    evidence = log_measured(obs, model.measured) + log_forecast(hf, model.forecast)

    # Filter seven complete days, then predict tomorrow's prior.
    def filter_days(rows):
        prob = model.initial
        for log_lik in rows:
            last = soft(np.log(prob) + log_lik)
            prob = last @ model.transition[site]
        return prob, last

    prior, last = filter_days(evidence)
    temp = days(f, "nwp_temp")
    x = days(f, "nwp_ghi")
    z, a, c = sky_features(x, temp)
    fc = features(z, a, model.rho)
    mu, var = model.forecast
    # Approximate log-variance likelihood using Var(log s²) ~ 2/95.
    energy = -0.25 * 95 * (np.log(fc[0, 1] / mu[:, 1]) + 1 / 95) ** 2
    thermal = -0.5 * (a[0] - mu[:, 2]) ** 2 / var[:, 2].mean()
    level = -0.5 * ((fc[0, 0] - mu[:, 0]) ** 2 / var[:, 0] + np.log(var[:, 0]))
    score = 2 * level + energy + thermal / 3
    rm, rs = model.fallback
    terms = -0.5 * ((reference_features(z, a) - rm) / rs) ** 2 - np.log(rs)
    ref = 1.25 * terms[:, 0] + terms[:, 1] + 0.5 * terms[:, 2]

    def combine(p):
        sharp = soft(TEMPERATURE * (np.log(p) + score))
        backup = soft(1.5 * (0.85 * np.log(p) + ref))
        entropy = -sharp @ np.log(sharp.clip(1e-100)) / np.log(3.0)
        # Back off only if the reference distribution is less uncertain.
        ref_entropy = -backup @ np.log(backup.clip(1e-100)) / np.log(3.0)
        weight = entropy if ref_entropy < entropy else 0.0
        return sharp + (backup - sharp) * weight, entropy, sharp, backup

    weights, entropy, sharp, backup = combine(prior)
    raw = soft(np.log(prior) + log_forecast(fc, model.forecast)[0])
    # Signed residual, integrated over the filtered state of the last day.
    prev = last @ model.heads
    pred = prev[0] + prev[1] * hf[-1, 0] + prev[2] * (hz[-1] - hf[-1, 0])
    lag = np.mean((hy[-1] - pred)[daylight(hc)[-1]])
    seasonal = ((x > 0).sum() - 48) / 8.4
    adjustment = CORRECTION * (
        lag * np.array([1.0, 0.0, 1.0])
        + seasonal * np.array([1.0, -1.0, 0.0])
        + np.clip(-seasonal, 0, 1) * np.array([0.0, 1.0, -1.0])
    )
    b = model.heads
    curves = b[:, 0, None] + b[:, 1, None] * fc[0, 0] + b[:, 2, None] * (z - fc[0, 0])

    def estimate(w, decision="median", correct=True):
        heads = curves + adjustment[:, None] if correct else curves
        delta = w @ model.temperature[:3] + model.temperature[3] * (a[0] - w @ mu[:, 2])

        def response(latent):
            ghi = c[0] * (
                IRRADIANCE_FLOOR + (1 - IRRADIANCE_FLOOR) / (1 + np.exp(-latent))
            )
            return (power_design(ghi, temp[0] + delta) @ model.pv[site]).clip(0, 1)

        if decision == "median":
            lo = heads.min(0)
            hi = heads.max(0)
            for _ in range(22):
                mid = (lo + hi) / 2
                left = (
                    w @ np.tanh(0.83 * (mid - heads) / model.spread[:, None].clip(1e-8))
                    < 0
                )
                lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)
            fraction = response((lo + hi) / 2)
        elif decision == "mean":
            q = (np.arange(64) + 0.5) / 64
            values = (
                heads[:, None, :]
                + model.spread[:, None, None]
                * np.log(q / (1 - q))[None, :, None]
                / 1.66
            )
            fraction = w @ response(values).mean(1)
        elif decision == "mode":
            fraction = response(heads[w.argmax()])
        else:
            raise ValueError(decision)
        return (fraction * f.capacity_mw.to_numpy())[np.argsort(order)]

    def ablations():
        yesterday = filter_days(evidence[-1:])[0]
        return dict(
            no_entropy=estimate(sharp),
            single_entropy=estimate(sharp + entropy * (backup - sharp)),
            reference_gate=estimate(backup),
            raw_hmm=estimate(raw),
            no_transition=estimate(combine(model.initial)[0]),
            one_day=estimate(combine(yesterday)[0]),
            conditional_mean=estimate(weights, "mean"),
            hard_state=estimate(weights, "mode"),
            no_adjustment=estimate(weights, correct=False),
        )

    return estimate(weights), entropy, weights, ablations


def predict(models, history, forecast):
    """The course interface. No validation labels or other test cases are accessed."""
    return distribution(models, history, forecast)[0]
