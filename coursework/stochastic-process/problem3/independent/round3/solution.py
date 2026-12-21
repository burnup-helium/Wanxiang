"""PV prediction from daily weather regimes and forecast increments.

Public API: fit(train), predict(models, history, forecast).
All fitting uses only the supplied train frame. No file I/O or global state.
"""
from typing import NamedTuple

import numpy as np


HOUR = np.arange(96) / 4
COS = np.cos(HOUR * np.pi / 12)
SIN = np.sin(HOUR * np.pi / 12)


class Model(NamedTuple):
    geometry: np.ndarray
    seasonal: np.ndarray
    pv: np.ndarray
    observed: tuple
    prior: np.ndarray
    transition: np.ndarray
    forecast: tuple
    heads: tuple
    bounds: tuple


def phase(frame):
    days = frame.time.dt.day_of_year.to_numpy()[::96]
    return 2 * np.pi * (days - 172) / 365


def matrix(frame, col):
    return frame[col].to_numpy(float).reshape(-1, 96)


def solar(x, theta):
    length, noon, exponent = theta[:3]
    duration = 12 + length * np.cos(x[:, None])
    return np.maximum(np.cos(np.pi * (HOUR - noon) / duration), 0) ** exponent


def separate(x, g, t, theta):
    """Fit G = v*(a + b*q) per forecast day. q is detrended temperature.

    Centering q with weights v^2 makes the two columns orthogonal.
    q + a/b is defined even at night, without dividing G by small v.
    """
    v = solar(x, theta)
    r = t - theta[3] * COS - theta[4] * SIN
    w = v * v
    q = r - ((w * r).sum(1) / w.sum(1))[:, None]
    a = (v * g).sum(1) / w.sum(1)
    b = (v * q * g).sum(1) / (w * q * q).sum(1).clip(1e-10)
    residual = v * (a[:, None] + b[:, None] * q) - g
    return residual, b, q + a[:, None] / b[:, None].clip(.05)


def geometry(x, g, t):
    """Gauss-Newton fit of 3 daylight and 2 temperature parameters per site."""
    sun = g > 0
    noon = (HOUR * sun).sum() / sun.sum()
    theta = np.array([2., noon, 1.2, 2 * (t * COS).mean(), 2 * (t * SIN).mean()])
    for _ in range(8):
        err = separate(x, g, t, theta)[0]
        jac = np.stack([
            (separate(x, g, t, theta + e)[0] - err).ravel() / 1e-5
            for e in np.eye(5) * 1e-5
        ], axis=1)
        step = np.linalg.lstsq(jac, err.ravel(), rcond=None)[0]
        theta -= step
        if np.linalg.norm(step) < 1e-8:
            break
    return theta


def envelope(x, theta, level):
    return solar(x, theta) * (level[0] + level[1] * np.cos(x[:, None]))


def obs(c, measured):
    """Observed daily level and log roughness in the daylight core."""
    u = measured / c.clip(.001)
    ok = c > .2 * c.max(1, keepdims=True)
    ok = ok[:, 1:] & ok[:, :-1]
    vol = np.sqrt((ok * np.diff(u)**2).sum(1) / ok.sum(1))
    return np.c_[measured.sum(1) / c.sum(1), np.log(vol + .001)]


def bounds(z):
    """Fit logit limits using an increment scale criterion with Jacobian."""
    def loss(left, right):
        h = np.log((z - left) / (right - z))
        scale = np.mean(np.diff(h)**2, 1).clip(1e-12)
        log_jac = np.log((right - left) / ((right - z) * (z - left)))
        return .5 * np.log(scale).mean() - log_jac.mean()

    a, b = z.min(), z.max()
    hi = b + .01
    margins = np.geomspace(.001, .05, 30)
    for _ in range(2):
        lo = min(a - margins, key=lambda left: loss(left, hi))
        hi = min(b + margins, key=lambda right: loss(lo, right))
    return lo, hi


def latent(z, limits):
    lo, hi = limits
    return np.log((z - lo).clip(.001) / (hi - z).clip(.001))


def forecast_stats(h):
    rms = np.sqrt(np.mean(np.diff(h)**2, 1))
    return np.c_[h.mean(1), np.log(rms.clip(1e-8))]


def normalize(a):
    return a / a.sum(-1, keepdims=True).clip(1e-100)


def stats(u, w):
    p = w / w.sum(0).clip(1e-10)
    mu = p.T @ u
    cov = np.array([((u - m).T * pk) @ (u - m) for m, pk in zip(mu, p.T)])
    return mu, cov + np.eye(u.shape[1]) * .0002


def likelihood(u, model):
    """Gaussian likelihoods up to a common multiplier for each day."""
    mu, cov = model
    arr = []
    for m, c in zip(mu, cov):
        v = u - m
        arr.append(-.5 * ((v @ np.linalg.inv(c) * v).sum(1) + np.linalg.slogdet(c)[1]))
    ll = np.stack(arr, 1)
    return np.exp(ll - ll.max(1, keepdims=True))


def fit_states(u):
    # Only initialization uses these thresholds. EM subsequently soft-assigns days.
    labels = np.where(u[:, 1] > -1.44, 1, np.where(u[:, 0] > 2, 2, 0))
    w = np.eye(3)[labels]
    for _ in range(12):
        w = normalize(likelihood(u, stats(u, w)) * w.mean(0))
    return w


def design(h):
    m = h.mean(1, keepdims=True)
    return np.stack([np.ones_like(h), np.broadcast_to(m, h.shape), h - m], -1)


def ridge(x, y, w, penalty=.1, l1=False):
    """Weighted ridge or 12 IRLS solves for smoothed absolute error."""
    x = x.reshape(-1, x.shape[-1])
    y, w = y.ravel(), w.ravel()
    q = w
    for _ in range(12 if l1 else 1):
        gram = (x.T * q) @ x + penalty * np.eye(x.shape[1])
        beta = np.linalg.solve(gram, x.T @ (q * y))
        if l1:
            q = w / np.sqrt((y - x @ beta)**2 + .025**2)
    return beta


def hardware(g, t):
    return np.stack([g, g * g, g * (t - 25) / 20], -1)


def fit(train):
    batches = {}
    for site, d in train.groupby('site'):
        d = d.sort_values('time')
        x = phase(d)
        g, t, o, b, p = [matrix(d, k) for k in
                         ('nwp_ghi', 'nwp_temp', 'lmd_ghi', 'lmd_temp', 'power_mw')]
        theta = geometry(x, g, t)
        _, slope, z = separate(x, g, t, theta)
        power = p / float(d.capacity_mw.iloc[0])
        pv = ridge(hardware(o / 1000, b), power, np.ones_like(p), .001)
        batches[site] = (theta, x, slope, z, o, pv)

    # Pool physical observations across the training sites only.
    cos, s = np.concatenate([np.c_[np.cos(x), b] for _, x, b, *_ in batches.values()]).T
    level = np.linalg.lstsq(np.c_[np.ones_like(cos), cos], s, rcond=None)[0]
    limits = bounds(np.concatenate([batch[3] for batch in batches.values()]))
    data = [(envelope(x, theta, level), latent(z, limits), o)
            for theta, x, _, z, o, _ in batches.values()]
    c, h, o = map(np.concatenate, zip(*data))
    u, f = obs(c, o), forecast_stats(h)
    w = fit_states(np.c_[u, f])
    observed = stats(u, w)
    emission = stats(f, w)
    # Approximate Var(log RMS) for 95 Gaussian increments by the delta method.
    emission[1][:, 0, 1] = emission[1][:, 1, 0] = 0.
    emission[1][:, 1, 1] = 1 / (2 * (96 - 1))

    features = design(h)
    target = o / c.clip(.001)
    heads = []
    for wk in w.T:
        wt = wk[:, None] * c
        beta = ridge(features, target, wt, l1=True)
        sigma = np.sqrt(np.average((target - features @ beta)**2, weights=wt))
        heads.append((beta, max(sigma, 1e-6)))

    # Soft counts never include a transition across site boundaries.
    models = {}
    i = 0
    for site, (theta, x, _, _, _, pv) in batches.items():
        ws = w[i:i + len(x)]
        transition = normalize(ws[:-1].T @ ws[1:] + .5)
        models[site] = Model(theta, level, pv, observed, ws.mean(0), transition,
                             emission, tuple(heads), limits)
        i += len(x)
    return models


def median(w, mu, sigma):
    """Per-slot mixture median by bisection with a tanh normal CDF approximation."""
    lo, hi = mu.min(-1), mu.max(-1)
    for _ in range(22):
        mid = (lo + hi) / 2
        z = (mid[..., None] - mu) / sigma
        cdf = .5 + .5 * np.tanh(.79788456 * (z + .044715 * z**3))
        left = (w[:, None, :] * cdf).sum(-1) < .5
        lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)
    return (lo + hi) / 2


def infer(model, hx, ho, x, g, t, mode='full'):
    """Each row is one isolated site-day. Optional modes support ablation tests."""
    prev = envelope(hx, model.geometry, model.seasonal)
    yesterday = normalize(likelihood(obs(prev, ho), model.observed) * model.prior)
    prior = model.prior if mode == 'iid' else yesterday @ model.transition

    _, _, z = separate(x, g, t, model.geometry)
    h = latent(z, model.bounds)
    f = forecast_stats(h)
    emission = model.forecast
    if mode == 'level':
        mu, cov = emission
        f, emission = f[:, :1], (mu[:, :1], cov[:, :1, :1])
    w = normalize(prior * likelihood(f, emission))
    features = design(h)
    mu = np.stack([features @ b for b, _ in model.heads], -1)
    sigma = np.array([s for _, s in model.heads])
    y = (w[:, None, :] * mu).sum(-1) if mode == 'mean' else median(w, mu, sigma)
    c = envelope(x, model.geometry, model.seasonal)
    return (hardware(y * c / 1000, t) @ model.pv).clip(0, 1), w


def predict(models, history, forecast):
    order = np.argsort(forecast.time.to_numpy())
    d = forecast.iloc[order]
    prev = history.sort_values('time').iloc[-96:]
    y, _ = infer(models[d.site.iloc[0]], phase(prev), matrix(prev, 'lmd_ghi'),
                 phase(d), matrix(d, 'nwp_ghi'), matrix(d, 'nwp_temp'))
    return y[0, np.argsort(order)] * float(d.capacity_mw.iloc[0])
