# CLAIMARC 研究运行状态

> 跟进快照：2026-06-13 04:05 UTC

## 总览

| 组件 | 状态 | 进度 |
|---|---|---|
| **B1 force** | ✅ 完成 | 550/550，has_claim_srt=3525 |
| **post_b1 流水线** | ✅ 完成 | POST_B1_DONE 03:19 UTC |
| **v4 数据集** | ✅ 已重建 | n=**2227**, tier=claim_cov1 |
| **CV2227 (RQ1)** | 🔄 运行中 | pid=31324, Fold0 训练中, 3 seeds + ESIM |
| **本地同步** | ✅ | dataset_v4_full.jsonl 已拉回 |

## v4 分层统计（B1 更新 pair_records 后）

| Tier | n | pos | 说明 |
|---|---|---|---|
| **strict** | 1091 | 165 | has_claim + cov≥1 + aligned≥1 |
| **claim_cov1_aligned** | 1091 | 165 | 同 strict（aligned 非瓶颈） |
| **claim_cov1** | **2227** | 165 | 当前选用；coverage0=0% |
| **目标 3000** | ❌ MISS | 差 773 | 瓶颈：1298 has_claim 但 cov=0 |

### 未达 3000 根因

1. has_claim_srt 上限 3525；claim+cov≥1 仅 2227（62%）
2. 1298 对 has_claim 缺证据（cov=0）— C5 OCR rescue 已跑，需 C2/C5 语义匹配再优化
3. strict/aligned tier 受 n_aligned≥1 限制，仅 1091

## CV 状态（§4.4.1）

- **根因修复**：stale checkpoint（test=675 旧划分）导致 shape mismatch → `cv_eval.py` 增加划分尺寸校验
- **配置**：5-fold × seeds {0,1,2}，lora16, bs=1, accum=32, HF offline
- **基线**：BGE+LR, RoBERTa, BERT, ESIM
- **输出**：`data/final/v4/cv_v4_2227.json`
- **旧 cv2170**：已终止 duplicate 进程，不再使用

## 待完成

1. CV2227 完成 → bootstrap 显著性 → 更新 Experiment_Results_v3.md
2. 若未显著优于 BGE+LR → tune_a/b（tau=0.05, Kn=8, lambda_cl=0.75）
3. 竞争性结果 → ablation suite + boundary 分析
4. RQ3 crossdomain_v2.py LOCO

## 论文就绪度

**进行中**：CV 主实验运行中；数据 n=2227（未达 3000 但 >2000 可发表）；待 CV 结果与显著性检验。
