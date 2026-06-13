# CLAIMARC v4 数据质量报告（Stage C 重建 + C2 LLM）

> 更新：2026-06-12 22:02

## C2 LLM 全量重跑结果

| 指标 | 重跑前 | C2 LLM 后 |
|---|---|---|
| C2 attr-hits | 3,948 (23.7%) | **3,336 (20.0%)** |
| 全局 coverage=0 | 9,296 | **9,614** |
| 全局 cov≥1 | 7,383 | **7,065** |
| has_claim + cov≥1 | 2,045 | **1,972** |
| strict (claim+cov1+aligned) | 1,116 | **983** |

> C2 LLM 对 param 语义匹配偏保守，未达预期提升。OCR 缓存已同步至服务器；C5 OCR substring rescue=**867**。

## dataset_v4_full 统计

| 字段 | 值 |
|---|---|
| **tier** | claim_cov1（未达 3000 目标，取最大 tier） |
| **n_pairs** | **2,227**（B1 后重建，+57 vs 旧 2170） |
| **正类率** | 7.4%（165，经 neg_share+explicit 重标） |
| **coverage=0** | 0%（tier 内） |
| **coverage 分布** | cov1=1580, cov2=622, cov3=25 |
| **strict tier** | 1091（claim+cov1+aligned≥1） |
| **claim_cov1_aligned** | 1091（同 strict） |
| **3000 目标** | **未达成**（差 773；1298 has_claim 缺 cov） |

## 未达 3000 原因

1. `has_claim` 上限仅 3,514；`n_aligned≥1` 上限 1,694
2. strict 交集仅 ~983
3. 需 **B1 claim 重抽** + **B4 对齐优化** + **OCR 缓存同步** 才能扩至 3000+

## B4 lexical rescue（2026-06-12）

- 在已有 LLM 对齐结果上追加 **claim 片段↔评论子串锚定**（≥4 字符，与 C5 rescue 同源）
- 文献依据：Li & Hitt (2008) 在线评论自选择 / 消费者对主播**具体表述**的回应
- 结果：`pairs_with_aligned` 1694→**1713**（+19），strict tier 983→**1097**；v4 n 仍为 2170（claim_cov1 瓶颈在 coverage 非 aligned）

## CV 实验

- 数据集：旧 CV 仍用 n=1972 快照；新 v4 n=2170 待旧 CV 完成后重评
- 配置：5-fold × 1 seed（lora16，bs=1 accum=32，A16 适配）
- 状态：**运行中** Fold 0 ep1（`/root/claimarc/data/final/v4/cv_run.log`），`cv_v4.json` 尚未生成
- v2 基线（n=1694）：Macro-F1 0.561 / AUPRC 0.434（CLAIMARC_v2 vs roberta 0.561/0.474）
- 本地已同步：`data/final/v4/dataset_v4_full.jsonl`、`table1_v4_full.json`

## 下一步

1. 完成 v4 CV 并汇报 vs BGE+LR/RoBERTa/BERT
2. 启动 B1 全量 claim 重抽 → B2B3 → B4B5 → C2-C5
3. 同步 OCR 缓存（1.1G）到服务器启用 C5 rescue
