# Name That LLM — Kaggle 实战归档

## 统计诚实声明（先读这段）

本比赛的 test 集只有 3 行。公榜分数由这 3 行决定，统计粒度极粗：单行预测变化即可让分数跳动约 0.3。因此：

- 公榜 0.331 → 0.455 是观测值，不是可靠的能力提升证据。它在 3 个样本上不具备统计显著性。
- 真正可信的指标是 OOF（out-of-fold）balanced accuracy，基于 2699 行训练集、5 折 GroupKFold。本仓库的 OOF 为 0.331 → 0.481（V31），但 V31 提交超时未评分；已成功评分的最高 OOF 是 V33 的 0.477。
- 下方成绩表同时列出两者。请优先看 OOF 列；公榜列仅作赛事结果记录。
- 这是一个 Kaggle 练习赛/小型赛事，leaderboard 顶部分数（0.844）同样基于 3 行，不应与常规大数据集比赛横向比较。
- 代码提交有运行时限：V31（15 epoch，约 7.5h）超出限额被拒评；V33（12 epoch，batch 12）成功通过时限并获公榜 0.455。

---

从 TF-IDF 基线到 DeBERTa-v3-large 端到端微调 + 多层特征集成。

## 成绩

OOF = 2699 行 5 折交叉验证（可信）；公榜 = 3 行测试集（仅供参考）。

| 版本 | 方案 | OOF（2699 行） | 公榜（3 行） |
|---|---|---|---|
| V2 | TF-IDF + SVC ensemble | 0.331 | 0.331 |
| V3 | TF-IDF ensemble v3 | 0.339 | 0.330 |
| V15 | DeBERTa-base 特征(128) + LogReg | 0.356 | 0.324 |
| V17 | DeBERTa-base 特征(384) mean-pool | 0.383 | 0.360 |
| V18 | 多层(8/10/12) + SVC | 0.400 | 0.374 |
| V19 | base 全 13 层 + top5 软投票 | 0.432 | 0.400 |
| V23 | DeBERTa-v3-large (AI-text 微调) 全层 | 0.449 | 0.412 |
| V24 | base + large 融合 + MAX_LEN512 | 0.450 | 0.419 |
| V27 | base + large C=0.01 vote5 | 0.459 | 0.426 |
| V29 | 微调(3ep, top4层) + 冻结特征 50:50 | 0.465 | 0.429 |
| V30 | 微调(10ep) + 冻结特征 50:50 | 0.472 | 0.443 |
| V31 | 微调(15ep, batch8) + 冻结特征 50:50 | 0.481 | 超时未评分 |
| V32 | 微调(15ep, batch16) | - | CUDA OOM |
| V33 | 微调(12ep, batch12) + 冻结特征 50:50 | 0.477 | 0.455 |

OOF 与公榜在小样本下走势一致，但不要据此推断 0.455 比 0.331 "好 37%"。OOF 从 0.331 到 0.477（V33，已确认可提交）是 2699 行上的稳定提升。V31 OOF 0.481 更高但提交超时；V33 用 batch 12 压缩运行时间，是 OOF 与运行限额之间的最佳折中，同时刷新公榜最高分。

## 最终可提交方案（V33）

1. 端到端微调：tailen/detect-ai-text-deberta-v3-large（AI 文本检测微调，24层/1024hidden/434M）
   - 冻结 embedding + 前 20 层，解冻顶部 4 层 + 分类头
   - 5 折 GroupKFold，每折 12 epoch，batch 12，fp32，early-stop by val balanced accuracy
   - 学习率：head 2e-4 / encoder 1e-5，warmup 10%，grad clip 1.0
2. 冻结特征：base + large 全 13/25 层 mean-pooling，C=0.01 逻辑回归
3. 集成：微调概率与冻结概率 50:50 加权

代码：solutions/v33_finetune12ep_batch12.py（10 epoch 版见 solutions/v30_final.py；15 epoch 版见 solutions/v31_finetune15ep.py，因超时不可提交）

## 关键结论

- 有效：换更强编码器（base→large）、加长微调 epoch（3→10）、多层特征、概率软投票
- 无效：同模型内调 C/class_weight/scaler、树模型（OOF 0.27-0.29）、ModernBERT/BGE、TF-IDF 拼接
- 危险：挂载模型的分类头是随机初始化的（config 只有 2 类占位）；全模型微调在 fp16 + gradient checkpointing 下会 NaN

## 衍生 Agent

agent/ 目录包含 KaggleMLAgent —— 把本次踩坑经验固化为自动化工具：

- 代码推送 / 日志诊断 / 状态轮询 / code submission / 公榜追踪
- 内置 10+ 常见错误自动识别（NaN、OOM、invalidModelSources、联网提交被拒等）

```bash
python agent/kaggle_ml_agent.py diagnose hoikei757/notebook9d71141a6f
python agent/kaggle_ml_agent.py watch hoikei757/notebook9d71141a6f
python agent/kaggle_ml_agent.py submit hoikei757/notebook9d71141a6f 30 "V30 final"
```

## 环境

- Kaggle API token：~/.kaggle/access_token（OAuth token 格式 KGAT_*）
- Kaggle Notebook：GPU T4×2，排队 1-2 天但计算仅数分钟~数小时
- 比赛禁止联网 kernel 提交（Submission not allowed: Notebook cannot use internet access）
