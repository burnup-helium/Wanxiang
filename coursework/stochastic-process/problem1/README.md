# 路线 B 滚动评测复现

数据来自小组 Fork 的 `packages/energy-expert/dataset/PVOD/station00.csv`，提交为 `065315cc5542dcdc6963332a47c5f21e691dbae8`。原始 28,896 行经上游脚本去重、从最后缺口之后截取，保留 2018-12-31 01:30 至 2019-06-13 15:45 的 15,802 个连续点。时间和功率保留原始口径。

| 区段 | 时间范围 | 点数 |
|---|---|---:|
| 训练 | 2018-12-31 01:30 至 2019-04-08 19:30 | 9481 |
| 验证 | 2019-04-08 19:45 至 2019-05-11 17:30 | 3160 |
| 测试 | 2019-05-11 17:45 至 2019-06-13 15:45 | 3161 |

使用 15 分钟间隔，预测长度、推进步长和日周期均为 96 点。训练内有 91 个完整滚动窗口，验证和测试各有 32 个完整窗口、3072 个预测点，区段末尾不足一窗的点不计分。

`SeasonalNaive` 直接使用前一天对应时刻的功率。 `AutoRidge` 使用起点及之前的实测功率，原生 AutoML 在训练区间内尝试 3 组设置，按训练内 MAE 冻结最佳配置。锁定版本将无特征的一组配置记为无穷损失。胜出配置含 96 点滞后，岭罚项约 4.5620，训练内 MAE 为 0.2137。验证开始前用训练数据拟合系数，按验证 MAE 排名后，在测试开始前用训练和验证数据重拟合。各区段内的模型权重冻结，随滚动起点更新当时已经观测到的功率。预测日实测值只用于评分。两种方法均以功率序列为输入。

| 验证排名 | 方法 | 验证 MAE | 验证 RMSE | 测试 MAE | 测试 RMSE |
|---:|---|---:|---:|---:|---:|
| 1 | AutoRidge | 0.4993 | 0.9614 | 0.3504 | 0.6973 |
| 2 | SeasonalNaive | 0.5082 | 1.0319 | 0.3727 | 0.7758 |

AutoRidge 的测试 MAE 相对下降约 6.0%。下图以 2019-05-13 17:30 为起点，比较随后 96 点。5 月 14 日 06:00 的实测为 1.575，SeasonalNaive 给出 4.187，AutoRidge 给出 2.378。两条预测曲线在这段功率回落时都偏高，AutoRidge 的偏差较小。04:00 则相反，AutoRidge 对 3.983 的实测值低估约 1.158，SeasonalNaive 的绝对误差约 0.598。整窗 MAE 分别为 0.3389 和 0.6259。这一个窗用于说明误差形态，前表使用全部 32 窗。

![测试窗口功率对比](results/power_comparison.png)

## 运行记录

Windows 11、CPython 3.12.14（复核）、MLForecast 1.0.2、StatsForecast 2.0.2、Optuna 4.5.0。Optuna 默认 TPE 种子为 0，图窗抽样种子为 42。仓库内执行的原始命令参数保存在 `results/run.log` 首行，`results/selection.json` 记录区段与配置，`results/test_comparison_forecasts.csv` 保存逐点预测。上游输出还含集成诊断，表中比较题指定的两种单模型。

该脚本在固定提交的 `packages/energy-expert` 内调用原版入口，核心命令为：

```text
python examples/pvod_models_pipeline.py dataset/PVOD/station00.csv --models SeasonalNaive AutoRidge --h 96 --step 96 --season-length 96 --context 672 --num-samples 3 --top-k 2 --plot --plot-windows 1 --plot-seed 42 --plot-context 96
```

路线 B 的候选组合、训练内调参、冻结验证和测试都来自固定提交的官方数值评测。此作业复现使用公开的 PVOD CLI。脚本直接输出程序计算的指标，流程无需调用 LLM 服务。PVOD 示例档含 1 个重复时间戳和缺口，因此沿用官方数据载入函数。


## 从仓库运行

在克隆后的仓库根目录使用 Python 3.12 执行以下命令。第二条命令会在当前题目的 results 目录生成完整预测和统计表。

```powershell
python -m pip install -r coursework/stochastic-process/requirements-pvod.txt
python coursework/stochastic-process/problem1/reproduce.py
```

脚本使用 packages/energy-expert/dataset/PVOD/station00.csv。若将单题目录复制到独立作业文件夹中，默认从该作业文件夹同级的 Wanxiang-fork 读取源码和数据。可用 `--repo` 指定其他仓库根目录。
