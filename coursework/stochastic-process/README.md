# 随机过程期末实验 · 光伏功率预测

**[阅读完整实验报告（PDF）](实验报告lqc-lzh-shq.pdf)**（[Word 版](实验报告lqc-lzh-shq.docx)）　｜　**[下载汇报 PPT](期末汇报lqc-lzh-shq.pptx)**　｜　[返回小组仓库](../../)

小组成员为李知涵、苏海祺、刘启辰。报告第 4 节列出各成员的具体贡献。

| 题目 | 代码入口 | 可核对的结果 |
| --- | --- | --- |
| [第一题 · 复现路线 B](problem1/) | [reproduce.py](problem1/reproduce.py) | [32 个测试窗口的评分](problem1/results/test_comparison_scores.csv) · [功率曲线](problem1/results/power_comparison.png) |
| [第二题 · 比较三种预测方法](problem2/) | [compare.py](problem2/compare.py) · [scenarios.py](problem2/scenarios.py) | [预报变化分组](problem2/results/scenario_scores.csv) · [二维分层](problem2/results/strata.csv) · [严格配对](problem2/results/pairs.csv) |
| [第三题 · HMM 混合回归](problem3/) | [solution.py](problem3/solution.py) · [课程评测程序](problem3/run.py) | [表 5 模型迭代](problem3/results/iterations.csv) · [表 6 同窗比较](problem3/results/comparison.csv) · [表 7 消融](problem3/results/ablation.csv) |

## 复现第三题

在仓库根目录打开终端，使用 Python 3.12 执行以下命令。只运行第三题时，安装 NumPy 和 pandas 即可。

```bash
cd coursework/stochastic-process/problem3
python -m pip install -r requirements.txt
python run.py
```

12 月公开验证包含三个场站各四个预测日。SeasonalNaive 的 nMAE 为 2.4727%，最终模型为 **1.1953%**。在同一目录执行 `python experiments/backtest.py` 可重算表 5 至表 7。公开数据上的模拟回测与教师另行组织的正式盲测分开评价。

## 复现第一题和第二题

两题共用仓库中的 [PVOD 单站数据](../../packages/energy-expert/dataset/PVOD/station00.csv) 和 [路线 B 源码](../../packages/energy-expert/)。请保留完整仓库结构，在**仓库根目录**使用 Python 3.12 执行以下命令。

```bash
python -m pip install -r coursework/stochastic-process/requirements-pvod.txt
python coursework/stochastic-process/problem1/reproduce.py
python coursework/stochastic-process/problem2/compare.py
```

脚本在各题的 `results/` 中写入结果。第一题比较 SeasonalNaive 和 AutoRidge，第二题增加 DirectRidgeTuned。每个测试窗口有 96 个采样点，共 32 窗。两题的 MAE 和 RMSE 采用原始功率单位，第三题使用另一份模拟数据，按装机容量归一化后计算 nMAE。
