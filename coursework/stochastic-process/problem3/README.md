# 第三题 · V6 光伏日前功率预测

给定同一场站过去 7 天的完整记录和次日气象预报，预测次日 96 个时刻的光伏功率（MW）。模型代码全部在 `solution.py` 中，保留老师提供的 `run.py` 和 `train.csv`。

## 运行

最终模型为 [solution.py](solution.py)。本目录已包含课程原版 [run.py](run.py) 和公开训练集 [train.csv](train.csv)。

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

[experiments/independent_round3](experiments/independent_round3/) 保留早期探索代码。正式评测只需本目录的 `solution.py`、`run.py`、`train.csv` 和上面列出的依赖。

## 复现报告表 5 至表 7

在本目录执行以下命令。脚本读取[固定日历](experiments/calendar.csv)，按训练截止日期重新拟合各模型，并覆盖本目录下的结果表。

```bash
python experiments/backtest.py
```

| 报告位置 | 输出 | 核对内容 |
| --- | --- | --- |
| 表 5 | [模型迭代](results/iterations.csv) | 课程岭回归、逐站校准、共享与相似日、V1 至 V4、HMM 相似日、V6 |
| 表 6 | [同窗回测](results/comparison.csv) | 三种核心模型在六组窗口上的 nMAE（%） |
| 表 7 | [九项消融](results/ablation.csv) | 每次替换一项机制，`delta_pp` 为相对 V6 的误差增量（百分点） |
| 第 3.5 节 | [分站结果](results/sites.csv) · [每日明细](results/daily.csv) | 可按日期和场站核对熵校准前后的误差 |

| 验证窗口 | 场站日 | 阈值马尔可夫 V4 | HMM 相似日 | HMM 混合回归 V6 |
| --- | ---: | ---: | ---: | ---: |
| 12 月公开验证 | 12 | 1.2140% | 1.1441% | 1.1953% |
| 七折时间回测 | 84 | 2.1263% | 2.5998% | 2.1218% |
| 扩展回测 | 738 | 2.2540% | 2.7294% | 2.2361% |
| 8 组模拟盲测 | 288 | 1.8403% | 2.2510% | 1.8025% |
| 40 组跨季模拟 | 1,440 | 2.1841% | 2.6320% | 2.1713% |
| 去重日历 | 1,011 | 2.1231% | 2.5906% | 2.1099% |

HMM 相似日在 12 月误差最低，但跨季误差更高。综合六组结果，最终选用 V6。在 1,011 个去重场站日中，V6 有 505 次优于 V4。按日期进行 8 天分块自助抽样，二者平均差的 95% 置信区间为 [−0.0329, +0.0025] 个百分点，包含零。公开窗口参与过模型选择，正式盲测效果仍需由教师评测。

### 日历和复核方式

- 每行给出验证组、训练截止日期、目标日期、场站和可选偏移量。训练只读取 `time < cutoff` 的数据。预测只读取同站七天历史和目标日的时间、站点、容量及两列气象预报。
- `stress` 取 `seasonal` 中截止日期为 2025-08-19 的八组。去重日历取 `expanded`、`supplement` 和 `official`，每站 337 天。不同回测之间有重叠，不能直接相加。
- [回测脚本](experiments/backtest.py) 逐点核对最终模型与[消融实验版](experiments/v6_ablation.py)。含 `tuning` 在内共核对 2,886 个不同案例、277,056 个时刻。`tuning` 仅用于复核版本一致性，不纳入汇总。
- 置信区间使用固定种子 15，保留同日三个场站的配对关系，循环分块重抽样 10,000 次。结果打印在终端。
