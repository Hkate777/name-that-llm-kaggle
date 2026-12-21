# Experiment Protocol — 目标、对照与统计纪律

> 方法论来源：`GF-creator-code/gp-factor-mining`（等预算对照实验、三段切分）与
> `GF-creator-code/twintrace-agentstats`（目标 ≠ 已测结果标注、paired bootstrap CI）。
> 本文档是制度，不是一次性文档：每个新实验立项时过一遍。

## 1. 目标 ≠ 已测结果（Target ≠ Measured）

任何写进 README / 报告的数字，必须标注属于哪一类：

| 标注 | 含义 | 例子 |
|---|---|---|
| **[measured]** | 在真实数据上跑出来的结果 | 成绩表里的 OOF 0.472 |
| **[target]** | 目标值/设计值，从未实测 | "目标 99% 覆盖率"、"预期提升 5pp" |

规则：`[target]` 数字不得出现在结论性表格里；只允许出现在计划、路线图或明确标注目标的段落。README 首屏只放 `[measured]`。

## 2. 三段切分（Train / Validation / Hold-out）

数据必须切成三段并在实验前冻结切分点：

1. **训练** — 模型拟合与超参选择
2. **验证** — 版本迭代与模型选择
3. **样本外（hold-out）** — 只允许最终选定方案碰一次；碰过之后它就不再是 hold-out

任何包含训练/验证区间的全区间指标，必须声明"不可作样本外业绩"。

## 3. 等预算对照实验（Equal-budget Baseline）

声称"方法 A 比方法 B 强"之前，必须跑一次对照：

- A 与 B 使用**完全相同的评估预算**（同次数、同数据、同约束）
- 基线优先选随机搜索 / 现成默认配置，而不是自己上一版
- 报告时给出两个分布（如最优值与平均合格率），不只给最优值

没有对照的"更强"只是顺序迭代的噪声。

## 4. 置信区间与 MDE

小样本上的任何差异，先过 `tools/bootstrap_ci.py`：

```bash
python tools/bootstrap_ci.py --pred oof_preds.csv --ycol y_true --pcol pred_v30 --pcol2 pred_v29
```

- 单模型：报告 point estimate + percentile 95% CI
- 两模型：报告 paired diff CI + bootstrap SE + **MDE（80% 功效下最小可检测差异）**
- 判定规则：CI 包含 0 → 差异不可声称；差异 < MDE → 不可声称

本仓库的历史教训：test 集仅 3 行，公榜差异全部小于任何可检测阈值——这就是为什么 OOF 才是主指标。

## 5. 负结果归档

无效与危险的配置和有效配置归档优先级相同（见"关键结论"一节的格式）。下一个实验者应该能从归档推断出"哪些方向不要再试"。
