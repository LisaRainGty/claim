# CLAIMARC 研究运行状态

> 跟进快照：2026-06-13 03:00 UTC（任务均健康，未中断）

## 总览

| 组件 | 状态 | 进度 |
|---|---|---|
| **B1 force** | ✅ 完成 | 550/550，11,902 claims |
| **post_b1 流水线** | 🔄 运行中 | **B4B5 ~1650/16679（~10%）** |
| **CV2170** | 🔄 运行中 | Fold 0 训练中，GPU ~100% |
| **监控 loop** | ✅ 运行中 | 已修复 B1 完成触发 bug |
| **v4 数据集** | ⏳ 待重建 | 当前 n=2170 |
| **cv_v4_2170.json** | ❌ 未就绪 | — |

## 夜间时间线

| 时间 (UTC) | 事件 |
|---|---|
| 06-12 23:52 | B1 完成 550/550 |
| 06-13 02:48 | 监控发现 B1 完成但未触发 pipeline（脚本 bug） |
| 06-13 02:57 | 手动启动 post_b1 + 修复 CV |
| 06-13 03:00 | patch bge_lr encode（transformers fallback）|

## B1 成果

- 重抽 claims：**11,902**（550 商品）
- has_claim_srt pairs：B2B3 报 **3525**（旧 ~3514）

## CV 状态

- `cv_v4_2170.json`：**尚未生成**
- Fold 0 checkpoint 存在（cv_cm_f0_s0.pt, roberta/bert baseline）
- 修复后从 Fold 0 续跑（跳过已训 checkpoint）

## 待完成

1. B4B5 → C5 → join → build_v4 → 新 n 统计
2. CV2170 完成 → scp → 解析 Macro-F1 / AUPRC
3. 若 CLAIMARC ≈ BGE+LR → 启动 tune_a/b 超参 CV

## 论文就绪度

**尚未 publication-ready**：CV 无最终结果，v4 未扩至 3000+；B1 完成后有望显著扩 has_claim。
