# 气象预报变化与滚动预测误差

沿用第一题的 60%／20%／20% 时间划分、15 分钟粒度、96 点预测长度与步长，以及按验证 MAE 排名的流程。比较 SeasonalNaive、AutoRidge 和上游框架的 DirectRidgeTuned。后者以功率滞后、起点的实测辐照和温度、目标时刻的预报全球辐照、直射辐照和气温为特征，对 96 个预测步分别拟合岭回归。候选配置为滞后 2 或 4、岭罚项 0.1 或 1.0，均在训练内 91 窗评估。验证期 MAE 依次为 0.5082、0.4993、0.3563，DirectRidgeTuned 排第一。

以预报全球辐照曲线衡量两个相邻 96 点窗口的变化。设目标窗与前一窗的逐点非负预报为 A、B，变化分数为 Σ|A−B|／Σmax(A,B)，分母为零时设为零。按测试窗的起始相位对齐训练区间，在全部 97 对完整训练窗口上取中位数 0.07166。小于等于阈值为低变化，高于阈值为高变化。场景分组只使用 NWP 曲线，训练分组阈值不使用测试误差。各场景内每种模型使用完全相同的目标时刻，逐点计算 MAE 和 RMSE。

| 场景 | 窗数 | 预测点数 | 方法 | MAE | RMSE |
|---|---:|---:|---|---:|---:|
| 低变化 | 12 | 1152 | SeasonalNaive | 0.1587 | 0.3523 |
| 低变化 | 12 | 1152 | AutoRidge | 0.2180 | 0.4431 |
| 低变化 | 12 | 1152 | DirectRidgeTuned | 0.2800 | 0.3931 |
| 高变化 | 20 | 1920 | SeasonalNaive | 0.5011 | 0.9426 |
| 高变化 | 20 | 1920 | AutoRidge | 0.4298 | 0.8125 |
| 高变化 | 20 | 1920 | DirectRidgeTuned | 0.4238 | 0.6988 |

![两种场景中三个方法的 MAE 与 RMSE](results/scenario_comparison.png)

图中三个模型在高变化组的误差都更大，SeasonalNaive 的 MAE 由 0.1587 增至 0.5011，反映前一日功率曲线在两日辐照差异较大时较难沿用。高变化组里 AutoRidge 和 DirectRidgeTuned 的 MAE 只差约 0.0060，RMSE 则相差约 0.114。在三个单模型中，全测试集 AutoRidge 的 MAE 为 0.3504，DirectRidgeTuned 的 RMSE 为 0.6026，分别为两项指标的最低值。变化场景与评价指标会影响对方法的判断。

## 高误差窗口

从高变化组中选 SeasonalNaive 的 MAE 最大的一窗。该窗覆盖 2019-05-12 17:45 至 2019-05-13 17:30，变化分数为 0.6172。下图下半部的棕色虚线有明显的短时低谷，目标窗的实测和预报则较平滑，并在竖线标记的 04:15 同时达到辐照峰值 1020 和 933.76 W/m²。上半部可见，SeasonalNaive 在 04:15 后复现了前一日低谷，AutoRidge 削弱了低谷，仍低估了持续高发电时段。DirectRidgeTuned 跟随了目标辐照的大部分变化，三种方法在本窗的 MAE 分别为 0.8485、0.5233 和 0.1462。

![典型高误差窗口的功率和辐照对比](results/high_error_case.png)

这是一个场站、32 个完整测试窗的描述性分析。场景分数衡量的是两段预报曲线的差异。原始示例数据没有预报签发时间或版本字段，评测只能沿用上游关于 `nwp_*` 在起点可用的假设。案例里的目标期实测辐照只用于事后解释。表中的功率误差沿用 CSV 的原始功率量纲。


## 从仓库运行

在克隆后的仓库根目录使用 Python 3.12 执行以下命令。第二条命令会在当前题目的 results 目录生成完整预测和统计表。

```powershell
python -m pip install -r coursework/stochastic-process/problem2/requirements.txt
python coursework/stochastic-process/problem2/compare.py
```

脚本使用 packages/energy-expert/dataset/PVOD/station00.csv。若将单题目录复制到独立作业文件夹中，默认从该作业文件夹同级的 Wanxiang-fork 读取源码和数据。可用 `--repo` 指定其他仓库根目录。


## 指标与场景划分

compare.py 调用原项目的三方法评测并输出预测与统计表。scenarios.py 计算整体 MAE、RMSE、Bias、D 高低变化分组、L—R 二维分层，以及典型窗口的数值摘要。

全部阈值使用原训练前缀估计。D 阈值约为 0.07165571，测试低变化 12 窗、高变化 20 窗。L 的两个三分位阈值约为 134.7356 和 187.1584 W/m²，各均值组再用训练 R 中位数划分波动。代码复用项目的数据清理和模型实现。

若已有第一题或原第二题的逐点预测，可直接复核指标和场景，依赖仅为 NumPy、pandas。在仓库根目录运行：

~~~powershell
python -m pip install numpy pandas
python coursework/stochastic-process/problem2/compare.py --summarize-only --predictions-dir <已有结果目录> --out-dir <新输出目录>
~~~

已有结果目录须包含 selection.json 和 test_comparison_forecasts.csv。可省略 --predictions-dir，改从默认 results 读取。--repo 指定包含 packages/energy-expert 的仓库根目录，默认自动从脚本位置查找。

| 数值文件 | 内容 |
|---|---|
| test_comparison_scores.csv | 整体 MAE、RMSE 和 Bias |
| scenario_scores.csv | D 高低变化场景指标 |
| window_scores.csv | 逐窗误差与 D |
| windows.csv | 训练及测试窗口的 L、R 和标签 |
| strata.csv | 六个 L—R 场景的样本数及 MAE |
| scenario_metadata.json | 数据边界、阈值和输入哈希 |
| case_summary.json、case_errors.csv | 大误差窗口数值明细 |

本目录评测代码只输出数值数据。完整流程会在训练内部重新选择配置，其浮点结果可能随依赖版本变化。复核报告原数值时使用 --summarize-only 和对应的原始预测。三方法和 D 分组沿用组员原第二题实现，本次整理补充 L—R 二维分层与输入一致性检查。
