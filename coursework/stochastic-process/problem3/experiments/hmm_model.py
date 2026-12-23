"""Three weather regimes, forecast-conditioned analogs and regime-dependent quantiles."""
import numpy as np

N = 96
GRID = (np.arange(64) + .5) / 64


def days(df, key):
    return df[key].to_numpy(float).reshape(-1, N)


def unit(a):
    return a / np.maximum(a.sum(axis=-1, keepdims=True), 1e-100)


def solar(x):
    mask = x > 0
    length = mask.sum(1)
    phase = np.clip((mask.cumsum(1) - .5) / length[:, None], 0, 1)
    profile = unit(np.sin(np.pi * phase)**1.2 * mask) * N
    # Approximate clear-day mean from daylight duration (15-minute intervals).
    scale = 220 + 10 * (length - 48) + .1 * (length - 48)**2
    return phase, profile, scale


def obs(g, scale):
    return np.column_stack((g.mean(1), np.diff(g, 2).std(1))) / scale[:, None]


def descriptors(x, t, scale):
    temp_noise = np.diff(t, 2).std(1)
    irr_noise = np.diff(x, 2).std(1) / scale
    return np.column_stack((x.mean(1) / scale, temp_noise, irr_noise,
                            t.mean(1) - 1.55 * ((x > 0).sum(1) - 48)))


def emission(z, mu, sd):
    e = -.5 * (((z[:, None] - mu) / sd)**2).sum(2) - np.log(sd).sum(1)
    return np.exp(np.maximum(e - e.max(1, keepdims=True), -80))


def forward(e, tr):
    f = np.empty_like(e)
    p = np.ones(3) / 3
    for i, row in enumerate(e):
        u = p * row
        f[i] = u / u.sum()
        p = f[i] @ tr
    return f


def hmm(sequences):
    """Baum-Welch. Shared Gaussian emissions, partially pooled transitions."""
    mu = np.array([[.31, .10], [.67, .29], [.98, .05]])
    sd = np.array([[.08, .04], [.15, .08], [.06, .02]])
    trans = {s: .55 * np.eye(3) + .15 for s in sequences}
    z = np.concatenate(list(sequences.values()))
    for _ in range(10):
        weights, counts = [], {}
        for s, series in sequences.items():
            a = trans[s]
            e = emission(series, mu, sd)
            f = forward(e, a)
            b = np.ones_like(e)
            for i in range(len(e)-2, -1, -1):
                v = a @ (e[i+1] * b[i+1])
                b[i] = v / v.sum()
            weights.append(unit(f * b))
            xi = f[:-1, :, None] * a * (e[1:] * b[1:])[:, None, :]
            counts[s] = (xi / xi.sum((1, 2), keepdims=True)).sum(0)
        pooled = unit(sum(counts.values()) + 1)
        trans = {s: unit(c + 40 * pooled) for s, c in counts.items()}
        w = np.concatenate(weights)
        mu = (w.T @ z) / w.sum(0)[:, None]
        sd = np.sqrt(np.maximum((w.T @ z**2) / w.sum(0)[:, None] - mu**2, .0001))
    return mu, sd, trans, w


def power_design(g, t):
    r = g / 1000
    return np.stack([r, r*r, r * (t - 20) / 20], axis=-1)


def fit(train):
    seq, coefficients, data, curves = {}, {}, [], []
    for site, frame in train.groupby("site", sort=False):
        frame = frame.sort_values("time")
        x, t, g, u, y, cap = [days(frame, k) for k in
            ("nwp_ghi", "nwp_temp", "lmd_ghi", "lmd_temp", "power_mw", "capacity_mw")]
        phase, profile, scale = solar(x)
        seq[site] = obs(g, scale)
        data.append(descriptors(x, t, scale))
        design = power_design(g, u).reshape(-1, 3)
        coefficients[site] = np.linalg.lstsq(design, (y/cap).ravel(), rcond=None)[0]
        dev = x - x.mean(1, keepdims=True) * profile
        for i in range(len(x)):
            k = x[i] > 0
            curves.append([np.interp(GRID, phase[i,k], v[k]) / scale[i] * k.mean()
                           for v in (g[i], dev[i])])
    mu, sd, tr, w = hmm(seq)
    return mu, sd, tr, w, coefficients, np.concatenate(data), np.array(curves)


def prepare(model, history, forecast):
    mu, sd, tr, w, coef, data, curves = model
    site = forecast.site.iloc[0]
    h = history.sort_values("time")
    order = np.argsort(forecast.time.to_numpy())
    f = forecast.iloc[order]
    x, t = days(f, "nwp_ghi"), days(f, "nwp_temp")
    z = obs(days(h, "lmd_ghi"), solar(days(h, "nwp_ghi"))[2])
    prior = forward(emission(z, mu, sd), tr[site])[-1] @ tr[site]
    phase, profile, scale = solar(x)
    d = descriptors(x, t, scale)
    k = x[0] > 0
    offset = ((x - x.mean() * profile)[0,k] / scale[0]) * k.mean()
    return (prior, d, k, offset, phase[0,k], scale[0] / k.mean(), t[0,k],
            coef[site], f.capacity_mw.to_numpy(), np.argsort(order))


def estimate(model, inputs, bandwidth=(.16, .02, .07, 5), memory=.5, adjust=1., regimes=True,
             quantiles=(.40, .60, .25)):
    _, _, _, w, _, data, curves = model
    prior, d, k, offset, phase, scale, temp, coef, cap, inverse = inputs
    # The kernel estimates the evidence from the target forecast. Temper the prior to allow switches.
    distance = (((data - d) / bandwidth)**2).sum(1)
    likelihood = np.exp(-.5 * (distance - distance.min()))
    weights = unit(likelihood * (w @ ((prior / w.mean(0))**memory)))
    # Diagnostic regime proportions before truncation to the 200 closest weighted analogs.
    posterior = weights @ w
    # Low irradiance, high variability, stable clear sky. Tuned on the public validation set.
    quantile = posterior @ np.asarray(quantiles)
    ix = np.argsort(weights)[-200:]
    slope = w[ix] @ np.array([.32, .68, .08]) if regimes else np.full(len(ix), .4)
    grid = curves[ix, 0] + (np.interp(GRID, phase, offset) - curves[ix, 1]) * slope[:, None] * adjust
    idx = grid.argsort(0)
    cdf = unit(weights[ix])[idx].cumsum(0)
    curve = grid[idx[(cdf >= quantile).argmax(0), np.arange(len(GRID))], np.arange(len(GRID))]
    ghi = np.maximum(np.interp(phase, GRID, curve), 0) * scale
    pred = np.zeros(N)
    pred[k] = power_design(ghi, temp) @ coef
    return (np.clip(pred, 0, 1) * cap)[inverse], posterior


def predict(models, history, forecast):
    return estimate(models, prepare(models, history, forecast))[0]
