# 第三题 · V6 光伏日前功率预测

给定同一场站过去 7 天的完整记录和次日气象预报，预测次日 96 个时刻的光伏功率（MW）。模型代码全部在 `solution.py` 中，保留老师提供的 `run.py` 和 `train.csv`。

## 运行

将本目录的 solution.py 和 requirements.txt 放到教师提供的学生包目录，与原始 run.py、train.csv 同级。仓库不包含这两个课程文件。

已验证 Python 3.12.14、NumPy 2.1.3、pandas 2.3.3。在包含 `run.py` 的目录运行以下命令。

```bash
python -m pip install -r requirements.txt
python run.py
```

安装依赖后可以离线运行。算法没有随机抽样步骤。预期输出如下。

```text
SeasonalNaive validation nMAE = 2.4727%
solution validation nMAE = 1.1953%
```

本地验证使用 1 月 1 日至 11 月 29 日的数据训练，预测 12 月 7、15、23、31 日，三站共 12 个样本。正式盲测由老师使用后续数据另行评估。

## 阅读代码

先看 `fit(train)` 和 `predict(models, history, forecast)` 两个入口。训练只用传入的数据，预测只读当前样本，不在样本间更新模型。

| 步骤 | 函数 | 作用 |
| --- | --- | --- |
| 提取特征 | `sky_features`、`estimate_rho`、`forecast_features` | 分离日照与温度信号，用 AR(1) 描述日内相关性 |
| 估计隐状态 | `train_hmm`、`forward_backward` | 分站处理时间序列，估计低辐照、波动、晴稳三类天气的概率和转移矩阵 |
| 拟合响应 | `fit_irradiance`、`fit_power` | 分别学习各天气状态的辐照响应和各场站的功率响应 |
| 推断次日天气 | `filter_history`、`weather_weights` | 用历史 7 天逐日滤波，再结合次日预报和两套分布的熵校准状态权重 |
| 输出预测 | `corrected_curves`、`mixture_median`、`predict` | 校正三条曲线，逐时求混合分布的中位数，转为功率并恢复原行序 |

## 版本说明

日照包络、温度分离和功率响应设计沿用组员 LQC V4 的思路。V6 将隐状态的序列推断用于天气判断，保留少量经验校准项。输出的天气权重用于预测，没有真实天气标签可供验证。

原 V6 实验包另存了四个对照版本、九项消融和回测明细。整理前后在 2886 个不同预测案例上逐点核对，277056 个时刻的预测值完全一致。
