# Name That LLM — Kaggle 实战归档

从 TF-IDF 基线到 DeBERTa-v3-large 端到端微调 + 多层特征集成，公榜 **0.331 → 0.443**（+0.112）。

## 成绩

| 版本 | 方案 | OOF | 公榜 |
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
| **V30** | **微调(10ep) + 冻结特征 50:50** | **0.472** | **0.443** |

> 注：test 仅 3 行，公榜分数粒度粗（每行 ≈0.33），OOF 更可靠。OOF 与公榜强相关。

## 最终方案（V30）

1. **端到端微调**：`tailen/detect-ai-text-deberta-v3-large`（AI 文本检测微调，24层/1024hidden/434M）
   - 冻结 embedding + 前 20 层，解冻顶部 4 层 + 分类头
   - 5 折 GroupKFold，每折 10 epoch，fp32，early-stop by val balanced accuracy
   - 学习率：head 2e-4 / encoder 1e-5，warmup 10%，grad clip 1.0
2. **冻结特征**：base + large 全 13/25 层 mean-pooling，C=0.01 逻辑回归
3. **集成**：微调概率与冻结概率 50:50 加权

代码：[solutions/v30_final.py](solutions/v30_final.py)

## 关键结论

- **有效**：换更强编码器（base→large）、加长微调 epoch（3→10）、多层特征、概率软投票
- **无效**：同模型内调 C/class_weight/scaler、树模型（OOF 0.27-0.29）、ModernBERT/BGE、TF-IDF 拼接
- **危险**：挂载模型的分类头是随机初始化的（config 只有 2 类占位）；全模型微调在 fp16 + gradient checkpointing 下会 NaN

## 衍生 Agent

[agent/](agent/) 目录包含 `KaggleMLAgent` —— 把本次踩坑经验固化为自动化工具：
- 代码推送 / 日志诊断 / 状态轮询 / code submission / 公榜追踪
- 内置 10+ 常见错误自动识别（NaN、OOM、invalidModelSources、联网提交被拒等）

```bash
python agent/kaggle_ml_agent.py diagnose hoikei757/notebook9d71141a6f
python agent/kaggle_ml_agent.py watch hoikei757/notebook9d71141a6f
python agent/kaggle_ml_agent.py submit hoikei757/notebook9d71141a6f 30 "V30 final"
```

## 环境

- Kaggle API token: `~/.kaggle/access_token`（ OAuth token 格式 `KGAT_*`）
- Kaggle Notebook: GPU T4×2，排队 1-2 天但计算仅数分钟~数小时
- **比赛禁止联网 kernel 提交**（`Submission not allowed: Notebook cannot use internet access`）
