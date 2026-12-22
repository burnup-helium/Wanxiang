"""第三题 · V6 光伏日前功率预测。

课程入口为 fit 和 predict。仅使用传入的数据，不跨样本缓存历史观测。
日照包络、温度分离和功率响应设计沿用组员 LQC V4 的思路。
天气状态顺序固定为低辐照、波动、晴稳。日内数组的最后一维为 96 个时刻。
"""

from typing import NamedTuple

import numpy as np

__all__ = ["fit", "predict"]

SLOTS = 96
N_STATES = 3
SLOT_INDEX = np.arange(SLOTS, dtype=float)[None, :]
TEMP_CYCLE = 5 * np.cos(2 * np.pi * (SLOT_INDEX - 56) / SLOTS)
EXPONENT = 1.18
IRRADIANCE_FLOOR = 0.13
DAY_LENGTH_CENTER = 48
DAY_LENGTH_SCALE = 8.4

# 所有站点和样本共享的估计与校准设置。rho 和各站转移矩阵在 fit 中学习。
AR_LAG = 16
MAX_HMM_STEPS = 12
TRANSITION_PRIOR_COUNT = 100
SCORE_SCALE = 3.0
CORRECTION_SCALE = 0.10


class Model(NamedTuple):
    """按站存储转移矩阵与功率参数，跨站共享天气观测分布和辐照响应。"""

    site: dict  # 站名到数组下标
    transition: np.ndarray  # (站数, 3, 3)
    initial: np.ndarray  # 历史窗口起点的状态概率
    measured: tuple  # 各状态实测特征的均值、方差
    forecast: tuple  # 各状态预报特征的均值、方差
    heads: np.ndarray  # 各状态的截距、日均斜率、日内斜率
    spread: np.ndarray  # 各状态的辐照残差尺度
    pv: np.ndarray  # 各站的功率响应系数
    temperature: np.ndarray  # 温度偏差校正系数
    rho: float  # 日内 AR(1) 相关系数
    fallback: tuple  # V4 风格参考特征的均值、标准差


# 1. 按天提取预报与实测特征


def days(frame, column):
    """将时间已排序的一列数据整理为 (天数, 96)。"""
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


def sky_features(ghi, temp):
    """用高斯–牛顿法逐日拟合日照包络，返回预报信号、温度异常和辐照上界。

    以截断的余弦幂曲线拟合白昼时段，振幅随去除日周期后的温度起伏变化。
    每次迭代更新日照中心、日长、水平与温度响应系数四个参数。
    """
    sunny = ghi > 0
    duration = np.maximum(sunny.sum(axis=1, keepdims=True), 1).astype(float)
    center = (SLOT_INDEX * sunny).sum(axis=1, keepdims=True) / duration
    h = temp - TEMP_CYCLE
    h -= h.mean(axis=1, keepdims=True)
    level = ghi.max(axis=1, keepdims=True)
    scale = np.full_like(level, 220.0)
    for _ in range(7):
        theta = np.pi * (SLOT_INDEX - center) / duration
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

    theta = np.pi * (SLOT_INDEX - center) / duration
    curve = np.maximum(np.cos(theta), 0.0) ** EXPONENT * sunny
    # 对有界指数做 logit 变换，裁剪可避免对零取对数。
    index = np.clip(h + level / scale.clip(50, 500), 0.571, 3.569)
    signal = np.log((index - 0.57) / (3.57 - index))
    season = (duration - DAY_LENGTH_CENTER) / DAY_LENGTH_SCALE
    # 下列日长与辐照上界的关系针对课程模拟数据。
    ceiling = curve * (810 + 170 * season)
    anomaly = (temp - index).mean(1) - 13.4 * season[:, 0]
    return signal, anomaly, ceiling


def observed_features(signal, ceiling):
    """提取白昼信号均值及相邻白昼时刻的一阶差分均方根的对数。"""
    mask = daylight(ceiling)
    pairs = mask[:, 1:] & mask[:, :-1]
    rms = np.sqrt((np.diff(signal) ** 2 * pairs).sum(1) / pairs.sum(1).clip(1))
    level = (signal * mask).sum(1) / mask.sum(1).clip(1)
    return np.c_[level, np.log(rms.clip(1e-6))]


def estimate_rho(signal):
    """用相隔 16 步和 1 步的平均平方差之比，估计 AR(1) 系数。"""
    lagged = signal[:, AR_LAG:] - signal[:, :-AR_LAG]
    ratio = np.mean(lagged**2) / np.mean(np.diff(signal) ** 2)
    grid = np.linspace(0, 0.999, 1000)
    return np.interp(ratio, np.sum(grid[:, None] ** np.arange(AR_LAG), 1), grid)


def forecast_features(signal, anomaly, rho):
    """按 AR(1) 相关结构计算广义最小二乘日均值和新息能量。"""
    level = ((1 - rho) * signal.sum(1) + rho * (signal[:, 0] + signal[:, -1])) / (
        SLOTS * (1 - rho) + 2 * rho
    )
    innovations = signal[:, 1:] - rho * signal[:, :-1] - (1 - rho) * level[:, None]
    energy = (innovations**2).sum(1) + (1 - rho**2) * (signal[:, 0] - level) ** 2
    return np.c_[level, energy / (SLOTS - 1), anomaly]


def reference_features(signal, temperature_anomaly):
    """参考分布沿用固定的相关系数，给日均值的首尾时刻额外权重。"""
    level = 0.75 * signal.mean(1) + 0.125 * (signal[:, 0] + signal[:, -1])
    innovations = signal[:, 1:] - 0.94 * signal[:, :-1]
    return np.column_stack(
        [
            level,
            np.log(innovations.std(1).clip(0.001)),
            temperature_anomaly,
        ]
    )


# 2. 三状态隐马尔可夫模型


def normalize(x):
    return x / x.sum(-1, keepdims=True).clip(1e-200)


def softmax(z):
    return normalize(np.exp(z - z.max(-1, keepdims=True)))


def moments(x, w):
    """按各天属于每个状态的概率加权估计均值和方差。"""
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
    # 第二列是新息能量，按 95 个自由度的方差统计量计算对数似然。
    a[:, :, 1] = -0.5 * (SLOTS - 1) * (x[:, 1, None] / mu[:, 1] + np.log(mu[:, 1]))
    return a.sum(-1)


def forward_backward(likelihood, transition, initial):
    """在单个场站内计算每天的状态后验和相邻日期的期望转移次数。"""
    forward = np.empty_like(likelihood)
    prior = initial
    for day, evidence in enumerate(likelihood):
        joint = prior * evidence
        forward[day] = joint / joint.sum()
        prior = forward[day] @ transition

    backward = np.ones_like(likelihood)
    for day in range(len(likelihood) - 2, -1, -1):
        message = transition @ (backward[day + 1] * likelihood[day + 1])
        backward[day] = message / message.sum()

    posterior = normalize(forward * backward)
    pairs = (
        forward[:-1, :, None] * transition * (backward[1:] * likelihood[1:])[:, None, :]
    )
    counts = (pairs / pairs.sum((1, 2), keepdims=True)).sum(0)
    return posterior, counts


def train_hmm(observed, forecast, lengths):
    """用 V4 的阈值初始化，再交替更新状态归属、观测分布和转移矩阵。"""
    labels = np.where(
        observed[:, 1] > np.log(0.47), 1, np.where(observed[:, 0] > 0, 2, 0)
    )
    weights = np.eye(N_STATES)[labels] + 1e-10
    cuts = np.cumsum(lengths)[:-1]
    transition = np.full((len(lengths), N_STATES, N_STATES), 1 / N_STATES)
    for step in range(MAX_HMM_STEPS):
        initial = normalize(weights.sum(0) + 0.5)
        measured_stats = moments(observed, weights)
        forecast_stats = moments(forecast, weights)
        forecast_stats[0][:, 1] = forecast_stats[0][:, 1].clip(1e-8)
        likelihood = softmax(
            log_measured(observed, measured_stats)
            + log_forecast(forecast, forecast_stats)
        )

        # 在站点边界切断序列，避免将不同场站的首尾两天算成一次转移。
        sequences = np.split(likelihood, cuts)
        updates = [
            forward_backward(seq, matrix, initial)
            for seq, matrix in zip(sequences, transition)
        ]
        posterior = normalize(np.vstack([p for p, _ in updates]) + 1e-10)
        counts = np.stack([c for _, c in updates])
        pooled = normalize(counts.sum(0) + 1.0)
        transition = normalize(counts + TRANSITION_PRIOR_COUNT * pooled)
        if step and np.max(abs(weights - posterior)) < 1e-6:
            break
        weights = posterior
    return transition, initial, measured_stats, forecast_stats, posterior


# 3. 训练各状态的辐照响应、各场站的功率响应和参考分布


def fit_irradiance(signal, measured, ceiling, daily_mean, state_means, weights):
    """日内斜率按天气状态估计，日均斜率在三个状态间共享。"""
    mask = daylight(ceiling)
    pairs = mask[:, 1:] & mask[:, :-1]
    delta_forecast, delta_measured = np.diff(signal), np.diff(measured)
    intra = (weights.T @ (pairs * delta_forecast * delta_measured).sum(1)) / (
        weights.T @ (pairs * delta_forecast**2).sum(1)
    ).clip(1e-8)
    day_weights = mask / mask.sum(1, keepdims=True).clip(1)
    fluctuation = signal - daily_mean[:, None]
    adjusted_level = (day_weights * measured).sum(1)[:, None] - (
        day_weights * fluctuation
    ).sum(1)[:, None] * intra
    centered = daily_mean[:, None] - state_means
    slope = np.sum(weights * centered * adjusted_level) / np.sum(weights * centered**2)
    level = (weights * adjusted_level).sum(0) / weights.sum(0)
    center = (level + state_means) * 0.5
    heads = np.stack([center - slope * state_means, np.full(N_STATES, slope), intra], 1)
    residual = measured[:, None, :] - (
        heads[:, 0][None, :, None]
        + slope * daily_mean[:, None, None]
        + fluctuation[:, None, :] * intra[None, :, None]
    )
    spread = np.sqrt(
        (weights * (day_weights[:, None, :] * residual**2).sum(2)).sum(0)
        / weights.sum(0)
    )
    return heads, spread


def fit_power(ghi, temp, power_fraction, lengths):
    """对每个站单独拟合由实测辐照度和温度到归一化功率的映射。"""
    cuts = np.cumsum(lengths)[:-1]
    designs = np.split(power_design(ghi, temp), cuts)
    targets = np.split(power_fraction, cuts)
    coefficients = []
    for design, target in zip(designs, targets):
        coefficients.append(
            np.linalg.lstsq(design.reshape(-1, 4), target.ravel(), rcond=None)[0]
        )
    return np.asarray(coefficients)


def fit_reference(signal, anomaly, weights):
    """按隐状态软归属加权估计参考特征，限制极端值对标准差的影响。"""
    ref = reference_features(signal, anomaly)
    stats = []
    for k in range(N_STATES):
        weight = weights[:, k]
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
    return ref_mu, ref_sd


def fit(train) -> Model:
    """课程训练入口。按场站和时间整理完整日期，所有参数仅用传入的训练集拟合。"""
    frames = [(s, g.sort_values("time")) for s, g in train.groupby("site")]
    site = {s: i for i, (s, _) in enumerate(frames)}
    lengths = [len(g) // SLOTS for _, g in frames]

    def column(key):
        return np.concatenate([days(g, key) for _, g in frames])

    forecast_temp = column("nwp_temp")
    measured_ghi = column("lmd_ghi")
    measured_temp = column("lmd_temp")
    signal, anomaly, ceiling = sky_features(column("nwp_ghi"), forecast_temp)
    measured = measured_logit(measured_ghi, ceiling)
    rho = estimate_rho(signal)
    forecast = forecast_features(signal, anomaly, rho)
    observed = observed_features(measured, ceiling)
    transition, initial, measured_stats, forecast_stats, weights = train_hmm(
        observed, forecast, lengths
    )

    state_means = forecast_stats[0]
    heads, spread = fit_irradiance(
        signal, measured, ceiling, forecast[:, 0], state_means[:, 0], weights
    )
    power_fraction = column("power_mw") / column("capacity_mw")
    pv = fit_power(measured_ghi, measured_temp, power_fraction, lengths)
    temp_error = (measured_temp - forecast_temp).mean(1)
    design = np.c_[weights, anomaly - weights @ state_means[:, 2]]
    temperature = np.linalg.lstsq(design, temp_error, rcond=None)[0]

    return Model(
        site=site,
        transition=transition,
        initial=initial,
        measured=measured_stats,
        forecast=forecast_stats,
        heads=heads,
        spread=spread,
        pv=pv,
        temperature=temperature,
        rho=rho,
        fallback=fit_reference(signal, anomaly, weights),
    )


# 4. 用过去七天的实测和预报推算明日先验，再用明日预报更新


def filter_history(model, site, history):
    """逐日向前滤波。返回明日状态先验及昨日白昼的平均预测残差。"""
    signal, anomaly, ceiling = sky_features(
        days(history, "nwp_ghi"), days(history, "nwp_temp")
    )
    measured = measured_logit(days(history, "lmd_ghi"), ceiling)
    forecast = forecast_features(signal, anomaly, model.rho)
    observed = observed_features(measured, ceiling)
    evidence = log_measured(observed, model.measured) + log_forecast(
        forecast, model.forecast
    )

    prior = model.initial
    for log_likelihood in evidence:
        filtered = softmax(np.log(prior) + log_likelihood)
        prior = filtered @ model.transition[site]

    # 最后一次滤波得到的是昨日状态分布。用它加权昨日的辐照响应。
    intercept, daily, intra = filtered @ model.heads
    level = forecast[-1, 0]
    prediction = intercept + daily * level + intra * (signal[-1] - level)
    residual = np.mean((measured[-1] - prediction)[daylight(ceiling)[-1]])
    return prior, residual


def normalized_entropy(probabilities):
    """三类概率越接近均匀分布，归一化熵越接近 1。"""
    return -probabilities @ np.log(probabilities.clip(1e-100)) / np.log(N_STATES)


def weather_weights(model, prior, features, reference):
    """结合两套预报特征校准状态权重。仅在参考分布的熵更低时向其靠拢。"""
    mu, var = model.forecast
    daily_mean, variance, anomaly = features
    dof = SLOTS - 1
    # 用 Var(log s²) ≈ 2 / dof 近似对数方差的波动。
    energy = -0.25 * dof * (np.log(variance / mu[:, 1]) + 1 / dof) ** 2
    thermal = -0.5 * (anomaly - mu[:, 2]) ** 2 / var[:, 2].mean()
    level = -0.5 * ((daily_mean - mu[:, 0]) ** 2 / var[:, 0] + np.log(var[:, 0]))
    score = 2 * level + energy + thermal / 3
    main = softmax(SCORE_SCALE * (np.log(prior) + score))

    ref_mean, ref_sd = model.fallback
    terms = -0.5 * ((reference - ref_mean) / ref_sd) ** 2 - np.log(ref_sd)
    ref_score = 1.25 * terms[:, 0] + terms[:, 1] + 0.5 * terms[:, 2]
    backup = softmax(1.5 * (0.85 * np.log(prior) + ref_score))
    entropy = normalized_entropy(main)
    weight = entropy if normalized_entropy(backup) < entropy else 0.0
    return main + (backup - main) * weight


def corrected_curves(heads, signal, daily_mean, daylight_slots, residual):
    """在变换后的辐照空间，按昨日残差和当日日长修正三条状态曲线。"""
    seasonal = (daylight_slots - DAY_LENGTH_CENTER) / DAY_LENGTH_SCALE
    adjustment = CORRECTION_SCALE * (
        residual * np.array([1.0, 0.0, 1.0])
        + seasonal * np.array([1.0, -1.0, 0.0])
        + np.clip(-seasonal, 0, 1) * np.array([0.0, 1.0, -1.0])
    )
    curves = (
        heads[:, 0, None]
        + heads[:, 1, None] * daily_mean
        + heads[:, 2, None] * (signal - daily_mean)
    )
    return curves + adjustment[:, None]


def mixture_median(curves, weights, spread):
    """对 96 个时刻分别二分求解三状态混合分布的中位数，以适配绝对误差。"""
    lo = curves.min(0)
    hi = curves.max(0)
    scale = spread[:, None].clip(1e-8)
    for _ in range(22):
        mid = (lo + hi) / 2
        # 每个状态用 Logistic 分布近似。加权 CDF 小于 0.5 时提高下界。
        below_median = weights @ np.tanh(0.83 * (mid - curves) / scale) < 0
        lo, hi = np.where(below_median, mid, lo), np.where(below_median, hi, mid)
    return (lo + hi) / 2


def predict(models: Model, history, forecast) -> np.ndarray:
    """课程预测入口。用同一站 672 行历史与 96 行预报，按输入顺序返回 96 个功率值（MW）。"""
    site = models.site[forecast.site.iloc[0]]
    order = np.argsort(forecast.time.to_numpy(), kind="stable")
    ordered = forecast.iloc[order]
    prior, residual = filter_history(models, site, history.sort_values("time"))

    temp = days(ordered, "nwp_temp")
    ghi = days(ordered, "nwp_ghi")
    signal, anomaly, ceiling = sky_features(ghi, temp)
    features = forecast_features(signal, anomaly, models.rho)[0]
    reference = reference_features(signal, anomaly)
    weights = weather_weights(models, prior, features, reference)

    curves = corrected_curves(
        models.heads, signal, features[0], (ghi > 0).sum(), residual
    )
    median = mixture_median(curves, weights, models.spread)
    irradiance = ceiling[0] * (
        IRRADIANCE_FLOOR + (1 - IRRADIANCE_FLOOR) / (1 + np.exp(-median))
    )

    # 校正预报温度，将辐照度映射为功率占比，最后恢复输入行序。
    state_temp = models.forecast[0][:, 2]
    delta = weights @ models.temperature[:N_STATES] + models.temperature[N_STATES] * (
        anomaly[0] - weights @ state_temp
    )
    fraction = (power_design(irradiance, temp[0] + delta) @ models.pv[site]).clip(0, 1)
    power = fraction * ordered.capacity_mw.to_numpy()
    return power[np.argsort(order)]
