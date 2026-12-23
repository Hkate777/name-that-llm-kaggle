# 踩坑记录（血泪史）

## 统计诚实（最重要）

0. **test 只有 3 行**
   - 公榜分数粒度极粗，单行变化即可让分数跳动约 0.3
   - 公榜 0.331→0.443 是观测值，在 3 个样本上不具统计显著性
   - 可信指标是 OOF（2699 行 × 5 折 GroupKFold）：0.331→0.472
   - 不要宣称"提升 34%"或把公榜分数与大数据集比赛横向比较
   - README 首屏必须置顶此声明

## 数据 / 模型

1. **挂载模型没有比赛分类头**
   - Matterhorn3838/deberta-v3-base 的 config 是 `num_labels=2, id2label={0:'LABEL_0',1:'LABEL_1'}`
   - classifier 权重缺失 → 随机初始化。纯推理 balanced acc 0.06 ≈ 随机
   - 解决：把模型当**编码器**，自己接线性头；或端到端微调

2. **全模型微调 NaN**
   - fp16 autocast + gradient checkpointing 导致 loss 从第一步就 NaN
   - OOF 0.0556（=1/18，退化为单一类预测）
   - GPU 诊断确认环境正常（fp32 loss 2.95、梯度无 NaN）→ 是训练动态问题
   - 解决：fp32 + 只解冻顶部 4 层 + 低 LR + grad clip

3. **过拟合 vs 欠训练**
   - 3 epoch 微调 OOF 0.297（欠训练，loss 仍 1.8）
   - 10 epoch 微调 OOF 0.403（loss 0.98，val 0.37-0.44），集成 OOF 0.472
   - 15 epoch 微调 OOF 0.420（val 最高 0.46），集成 OOF 0.481
   - 冻结特征 + 微调概率 50:50 混合比任一单路都强
   - epoch 增加持续有效：3→10→15 对应集成 OOF 0.465→0.472→0.481

4. **无效尝试**
   - 树模型（ExtraTrees/RF）在高维特征上 OOF 0.27-0.29
   - 逐层标准化、class_weight 平衡、更细 C 网格：无增益
   - ModernBERT-large：缺 tokenizer，从 HF 下载后 OOF 仅 0.40
   - BGE-large：config 缺 `model_type`，无法加载
   - TF-IDF SVD 拼接：稀释强特征

## Kaggle API / 提交

5. **文件直传被网络拦截**
   - `competition_submit()` 上传时 SIGTERM（代理拦截）
   - 解决：`competition_submit_code(file_name, kernel, kernel_version)` 从 notebook 输出提交

6. **比赛禁止联网 kernel 提交**
   - 错误：`Submission not allowed: Your Notebook cannot use internet access`
   - 解决：kernel metadata 设 `enable_internet: False`；tokenizer 从本地挂载的 notebook 源拿

7. **GPU 会话上限**
   - `Maximum batch GPU session count of 2 reached`
   - Kaggle API 无 session 管理接口；内部 endpoint 404
   - 解决：给排队 kernel 推一个 CPU 占位版本释放槽位

8. **notebook 编辑器粘贴失败**
   - 浏览器 Ctrl+A / Ctrl+V 多次无效，代码 diff +0-0
   - 解决：全程用 `kernels_push()` API 推送本地脚本

9. **log 只在完成后可读**
   - `kernels_logs()` 运行中返回空
   - 状态用 `.status` 属性读（`json.dumps` 会报错）

10. **Python 环境会重置**
    - `ModuleNotFoundError: kaggle`
    - 解决：`pip install kaggle six pandas pyarrow`

## 性能

11. **GPU 排队 vs 计算**
    - 排队 1-2 天，GPU 计算 40 秒 ~ 5 小时
    - CPU 不排队但 large 模型提特征要 2-3 小时

12. **Kaggle 单 kernel 12 小时上限**
    - 15 epoch × 5 折 ≈ 7.5h，仍在 kernel 上限内

13. **代码提交有更严格的运行时限**
    - V31（15 epoch，约 7.5h）提交后评分失败：`Your submission notebook exceeded the allowed runtime`，total_bytes=0，无分数
    - V30（10 epoch，约 5h）可正常评分，公榜 0.443
    - 评分时隐藏数据集可能更大/不同，需留足余量；不能只看本地 kernel 不超时
    - 结论：离线 OOF 更高不等于可提交，必须验证提交评分成功
