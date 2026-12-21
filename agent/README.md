# KaggleMLAgent

把 Kaggle 比赛「推代码 → 查日志 → 诊断 → 提交 → 追分」全流程自动化。

## 由来

在 Name That LLM 比赛中从 0.331 打到 0.443。踩过的坑（NaN、OOM、GPU 配额、联网提交被拒、模型无分类头等）被固化为诊断规则。

## 安装

```bash
pip install kaggle six pandas pyarrow
# token 放 ~/.kaggle/kaggle.json 或 ~/.kaggle/access_token
```

## 用法

```bash
# 状态 / 日志
python kaggle_ml_agent.py status hoikei757/notebook9d71141a6f
python kaggle_ml_agent.py logs   hoikei757/notebook9d71141a6f --pattern 'OOF=|non-finite'

# 自动诊断（内置规则）
python kaggle_ml_agent.py diagnose hoikei757/notebook9d71141a6f

# 轮询直到完成
python kaggle_ml_agent.py watch hoikei757/notebook9d71141a6f --interval 600

# 从 notebook 输出直接提交（绕开文件直传被拦截）
python kaggle_ml_agent.py submit hoikei757/notebook9d71141a6f 30 "V30 final"

# 公榜追踪
python kaggle_ml_agent.py scores name-that-llm --limit 10

# 推送本地脚本目录
python kaggle_ml_agent.py push ./my_kernel_dir
```

## 内置诊断规则

| 日志特征 | 诊断 | 修复建议 |
|---|---|---|
| `non-finite loss` | NaN loss | fp32、关 checkpointing、冻结底层、降 LR |
| `CUDA out of memory` | 显存爆 | 降 batch/MAX_LEN |
| `Maximum batch GPU session count` | GPU 配额满 | 推 CPU 占位版本释放槽位 |
| `Submission not allowed.*internet` | 联网 kernel 不可提交 | `enable_internet: false` |
| `invalidModelSources` | 模型不可挂载 | 核对 instance 路径 |
| `config id2label.*LABEL_0` | 占位分类头 | 模型当编码器用 |
| 低 OOF | 退化为单类预测 | 检查标签映射/训练动态 |

## 作为库使用

```python
from kaggle_ml_agent import KaggleMLAgent

agent = KaggleMLAgent()
print(agent.status("hoikei757/notebook9d71141a6f"))
for f in agent.diagnose("hoikei757/notebook9d71141a6f"):
    print(f["severity"], f["diagnosis"], "->", f["fix"])
agent.submit("hoikei757/notebook9d71141a6f", 30, "best")
```
