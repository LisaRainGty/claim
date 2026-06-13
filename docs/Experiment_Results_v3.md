# CLAIMARC 实验结果 v3（进行中）

> 数据集：dataset_v4_full.jsonl（n=2170, tier=claim_cov1）  
> 评测：Grouped 5-fold CV × seed=0, lora16, bs=1, accum=32

## 当前 CV 状态

| 运行 | 状态 | 备注 |
|---|---|---|
| cv_v4_2170.json | 🔄 待完成 | Fold0 ep8 后 baseline 离线崩溃 → 已上传 roberta/bert 模型 |
| 旧 cv_v4 (1972) | ❌ 废弃 | weights_only + 数据集变更 |

## 历史基线（v2, n=1694）

| 方法 | Macro-F1 | AUPRC | wF1 |
|---|---|---|---|
| CLAIMARC_v2 | 0.561 | 0.434 | 0.553 |
| roberta_cls | 0.561 | 0.474 | 0.580 |
| bge_lr | **0.579** | **0.477** | **0.609** |

## 下一轮超参（文献微调，不改架构）

| 配置 | 变更 | 依据 |
|---|---|---|
| tune_a | tau=0.05, Kp=5, Kn=8 | RACL hard-negative 队列 |
| tune_b | gamma_neg=3.0, lambda_cl=0.75 | ASL + CL 强度 |
| tune_c | curriculum: c≥0.3 pairs first 2 ep | 高置信 pair 优先 |

## 成功标准

- Macro-F1 **且** AUPRC 均优于 BGE+LR，bootstrap p<0.05 或 Δ>0.03
- n≥2000, coverage≥1

## B1 流水线（待触发）

B1 550/550 → B2B3 → B4B5+lexical → C5 → join → build_v4 → 新 CV
