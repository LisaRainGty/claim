# CLAIMARC 数据质量诊断与 v3 优化（dataset_v3_hq）

> 生成时间：2026-06-12  
> 脚本：`python -m final.diagnose_quality` / `python -m final.build_v3_hq`

---

## 1. 根因诊断摘要

### 1.1 标签噪声

| 噪声源 | 规模 | 说明 |
|---|---|---|
| `n_aligned=0` 未观测 pair | 14,985 / 16,679 (89.8%) | y=0 仅表示"无对齐评论"，非"宣传属实" |
| 单条 neg 翻转 y=1 | 340 / 643 (52.9%) | 原规则"任一 aligned neg → y=1"过于敏感 |
| 无 explicit_fact 的 y=1 | 58.6% | 主观差评被误标为"感知虚假" |
| has_claim 但无对齐 | 1,820 / 3,514 | B4 对齐失败或评论未指向具体 claim |

### 1.2 证据稀疏（coverage=0 占 55.7%）

- 9,296 个 coverage=0 pair **全部**在 Stage C 无 fact_record（非 alias 匹配问题）
- 根因：Stage C 仅对 A_cmt 属性建 fact；大量 pair 属性在商品参数/OCR/VLM 中无对应字段
- y=1 中 41.5% 仍 coverage=0 → 模型只能靠 claim+评论，缺客观核验锚点

### 1.3 Claim 抽取

- 仅 21.0% pair（3,514/16,679）有 SRT claim（LangExtract grounding）
- 无 claim 的 pair 在 B4 强制 y_supportability=0 → 永远 n_aligned=0

### 1.4 类不平衡与可学性

- 全量正类率 3.9%；verify_faithful 38% 系子集选择偏差（仅 n_aligned>0）
- mean c=0.067（全量）→ 加权损失几乎失效

---

## 2. v3 改进逻辑（`build_v3_hq.py`）

**输入**：`dataset_claim.jsonl`（has_claim_srt=True，3,514 pairs）

**过滤与重标**：

1. `n_aligned >= 1`：剔除无 claim-评论对齐的 pair
2. **y=1**：`neg_share >= 0.30`（S_neg / (S_neg + S_pos)），替代"任一 neg"
3. **y=1 额外**：需 `explicit_fact_hit` **或** `n_neg_aligned >= 2`
4. **y=0 剔除**：coverage=0 且 n_aligned<2 的弱负样本
5. **重算 c**：`f_sat × decisive`，floor=0.20
6. **保留原 room_id split**（不重新划分）

**文献依据**：

- neg_share 共识：弱监督 ABSA 聚合（Jiang et al. 2022; Snorkel-style labeling functions）
- explicit_fact_hit：限定"对宣传的印证/反驳"（Methodology §2 原意）
- 多 neg 共识：削减单点标注噪声（Dawid-Skene / majority vote 简化版）

---

## 3. 数据集对比

| 指标 | dataset.jsonl | verify_faithful | **v3_hq** |
|---|---|---|---|
| n | 16,679 | 1,694 | **1,417** |
| 正类率 | 3.9% | 38.0% | **21.3%** |
| coverage=0 | 55.7% | 40.0% | **28.2%** |
| 单 neg 占 y=1 | 52.9% | 52.9% | **31.1%** |
| y=1 含 explicit_fact | 41.4% | 41.4% | **70.9%** |
| mean c | 0.067 | 0.216 | **0.558** |

### Split 分布（v3_hq）

| split | n | y=1 | 正类率 |
|---|---|---|---|
| train | 953 | 188 | 19.7% |
| val | 205 | 63 | 30.7% |
| test | 259 | 51 | 19.7% |

---

## 4. 代码变更

| 文件 | 作用 |
|---|---|
| `src/final/build_claim_subset.py` | 从 dataset.jsonl 筛 has_claim_srt |
| `src/final/build_v3_hq.py` | 构建 dataset_v3_hq.jsonl |
| `src/final/diagnose_quality.py` | 量化诊断 → quality_diagnosis.json |

环境变量可调：`NEG_SHARE_TH`, `MIN_ALIGNED`, `REQUIRE_EXPLICIT_OR_MULTI`, `MIN_COV_FOR_NEG0`

---

## 5. 实验计划与状态

### 5.1 命令

```bash
# 服务器 hz-4.matpool.com:28517, ~/claimarc
source env.sh
cd src
python -m models.cv_eval --dataset ../data/final/dataset_v3_hq.jsonl \
  --folds 5 --cm_seeds 0 1 2 --out ../data/final/v3/cv_v3_hq.json
```

### 5.2 服务器状态（2026-06-12）

- 已同步代码 + `dataset_v3_hq.jsonl` 至 `~/claimarc`
- PyTorch 1.11.0+cu113 + CUDA A16 可用
- BGE 模型已通过 HF 镜像缓存（~1.6GB）
- **阻塞**：A16 16GB 显存下 lora48 双流 + bs=16 OOM；已改 `cv_eval.py` bs=4/accum=8
- 5-fold×3-seed 全 CV 已启动但因僵尸进程占显存中断；需清理后重跑

### 5.3 基线参照（verify_faithful, n=1694）

| 方法 | Macro-F1 | AUPRC | wF1 | vs CLAIMARC p |
|---|---|---|---|---|
| BGE+LR | **0.579** | **0.477** | **0.609** | p≈0.93 |
| CLAIMARC (p_cls) | 0.577 | 0.466 | 0.581 | — |
| RoBERTa | 0.561 | 0.474 | 0.580 | p≈0.85 |
| BERT | 0.566 | 0.461 | 0.561 | p≈0.90 |

**v3 预期**：标签噪声↓（单 neg 52.9%→31.1%）、mean c↑（0.22→0.56）应提升可学信号上限；n 略减（1694→1417）可能降低统计功效，需 CV 验证。
