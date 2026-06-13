# CLAIMARC 实验结果 v3（进行中）

> 数据集：dataset_v4_full.jsonl（n=**2227**, tier=claim_cov1, pos=165/7.4%）  
> 评测：Grouped 5-fold CV × seeds {0,1,2}, lora16, bs=1, accum=32, HF offline

## v4 分层（2026-06-13 重建）

| Tier | n | pos | 选用 |
|---|---|---|---|
| strict | 1091 | 165 | — |
| claim_cov1_aligned | 1091 | 165 | — |
| claim_cov1 | **2227** | 165 | ✅ |
| 目标 3000 | — | — | ❌ 差 773 |

coverage 分布（claim_cov1）：cov1=1580, cov2=622, cov3=25

## 当前 CV 状态（cv_v4_2227）

| 运行 | 状态 | 备注 |
|---|---|---|
| cv_v4_2227.json | 🔄 Fold 0 训练中 | 3 seeds + 4 baselines |
| cv_v4_2170 | ❌ 废弃 | stale checkpoint shape mismatch |

### 已修复问题

- stale fold checkpoint（test=675 vs 当前 308）→ `cv_eval._ckpt_ok()` 按划分尺寸校验
- duplicate cv_eval 进程 → `scripts/start_cv_v4.sh` 精确 pgrep + 去重

## 历史基线（v2, n=1694）

| 方法 | Macro-F1 | AUPRC | wF1 |
|---|---|---|---|
| CLAIMARC_v2 | 0.561 | 0.434 | 0.553 |
| roberta_cls | 0.561 | 0.474 | 0.580 |
| bge_lr | **0.579** | **0.477** | **0.609** |

## 主实验结果（待 CV 完成）

| 方法 | Macro-F1 | AUPRC | wF1 | bootstrap vs BGE+LR |
|---|---|---|---|---|
| CLAIMARC_v2 | — | — | — | — |
| bge_lr | — | — | — | — |
| roberta_cls | — | — | — | — |
| bert_cls | — | — | — | — |
| esim | — | — | — | — |

## 下一轮超参（若主 CV 未显著领先）

| 配置 | 变更 | 依据 |
|---|---|---|
| tune_a | tau=0.05, Kp=5, Kn=8 | RACL hard-negative 队列 |
| tune_b | gamma_neg=3.0, lambda_cl=0.75 | ASL + CL 强度 |

## 成功标准

- Macro-F1 **且** AUPRC 均优于 BGE+LR，bootstrap p<0.05 或 Δ>0.03
- n≥2000, coverage≥1 ✅（n=2227）
