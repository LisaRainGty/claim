# CLAIMARC 完整实验计划（对齐论文 §4）

> 目标：支撑 AAAI / EMNLP / ACL 投稿的完整实证证据。

## RQ1 主分布对比（§4.4.1）
- **数据集**：`dataset_v4_full.jsonl`（B1 后重建，claim+cov≥1）
- **协议**：分组 5-fold CV（room_id），每样本 OOF 一次
- **种子**：5 seeds 集成（论文主表用 3–5）
- **对照**：ESIM、双编码器余弦、BERT-base、RoBERTa、BERT-NLI、冻结 BGE+LR、冻结 BGE+kNN、LLM 零样本/CoT（待 API）
- **指标**：Macro-F1（主）、wF1、AUPRC、AUROC、ECE
- **显著性**：配对 bootstrap 2000 次

## RQ2 边界样本（§4.4.3）
- **子集**：同属性、claim-evidence 高相似、标签相反
- **对照**：完整 CLAIMARC vs λ=0 vs 全局负采样
- **机制指标**：opposite-label separation（训练前后 cosine 下降）

## RQ3 跨域 / 检索库更新（§4.4.4）
- **协议**：留一品类（LOCO）
- **条件**：零样本 RKC、m=5/10/20 support 注入
- **对照**：冻结 BGE+kNN

## RQ4 消融（§4.4.5）
| 组 | 变体 |
|---|---|
| 骨干与双流 | BGE→BERT；去双流→双编码器 |
| 融合 | 去 cross-attn 单向；去融合 |
| RACL | λ=0；全局负采样；τ/Kn 扫描 |
| 标签 | 去可靠性加权 c；neg_share 阈值敏感性 |

## 稳健性（§4.4.6）
- 超参：n_fusion∈{1,2,4}，τ∈{0.05,0.07,0.10}，Kn∈{3,5,10}
- 划分：固定 split vs 5-fold CV
- 标签：v3 vs v4 数据集

## 脚本映射
| 实验 | 模块 |
|---|---|
| 主对比 CV | `models/cv_eval.py` |
| 固定划分 | `models/run_v2.py` |
| 消融 | `models/run_arch.py`, `train.py --no_cl` 等 |
| 跨域 | `models/crossdomain_v2.py` |
| 融合/检索 | `models/fusion_eval.py` |
| 结果汇总 | `models/compile_results.py` |

## 执行顺序（自动化）
1. post_b1 完成 → `build_v4_full` → `cv_eval` 主表
2. 主结果显著后 → 消融 batch（`scripts/run_ablation_suite.sh`）
3. 边界子集 + separation 分析（`models/analysis.py`）
4. LOCO 跨域
5. 超参稳健性网格（子集）
