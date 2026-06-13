"""构建 v4 完整数据集 dataset_v4_full.jsonl。

目标：has_claim_srt + coverage>=1 + n_aligned>=1 + 改进标签。
若 n < TARGET_N，按文档顺序逐步放宽约束。

用法：python -m final.build_v4_full
"""
from __future__ import annotations

import json
import math
import os
from collections import Counter

import config
from common.io_utils import read_jsonl, write_json, write_jsonl
from final.build_v3_hq import (
    _compute_c, _load_explicit_neg, MIN_ALIGNED, NEG_SHARE_TH,
    REQUIRE_EXPLICIT_OR_MULTI, K_SAT, C_FLOOR,
)

TARGET_N = int(os.environ.get("TARGET_N", "3000"))
MIN_COVERAGE = int(os.environ.get("MIN_COVERAGE", "1"))
DST = config.FINAL / "dataset_v4_full.jsonl"
STATS = config.FINAL / "table1_v4_full.json"


def _relabel(r, explicit_neg, neg_th=NEG_SHARE_TH, req_exp=REQUIRE_EXPLICIT_OR_MULTI):
    a = r.get("label_audit", {})
    na = int(a.get("n_aligned", 0))
    sn = float(a.get("S_neg", 0.0))
    sp = float(a.get("S_pos", 0.0))
    neg_share = sn / (sn + sp) if (sn + sp) > 0 else 0.0
    n_neg = int(a.get("n_neg_aligned", 0))
    y = 1 if neg_share >= neg_th else 0
    if y == 1 and req_exp:
        if not (explicit_neg.get(r["pair_id"], False) or n_neg >= 2):
            y = 0
    c = _compute_c(y, na, neg_share)
    out = dict(r)
    out["y"] = y
    out["c"] = c
    out["label_audit"] = {**a, "neg_share": round(neg_share, 4), "v4": True}
    return out


def _filter(rows, min_aligned, min_cov, req_claim=True):
    kept = []
    for r in rows:
        if req_claim and not r.get("claim", {}).get("has_claim_srt"):
            continue
        if r.get("label_audit", {}).get("n_aligned", 0) < min_aligned:
            continue
        if r.get("coverage", 0) < min_cov:
            continue
        kept.append(r)
    return kept


def main():
    # 从最新 join 的 dataset.jsonl 或 claim subset
    src = config.DATASET_PATH
    if not src.exists():
        raise SystemExit(f"missing {src}; run final.join_split first")

    rows = list(read_jsonl(src))
    pr = {r["pair_id"]: r for r in read_jsonl(config.STAGE_B / "pair_records.jsonl")}
    explicit_neg = _load_explicit_neg(pr)

    tiers = [
        ("strict", dict(min_aligned=1, min_cov=MIN_COVERAGE, req_claim=True)),
        ("claim_cov1_aligned", dict(min_aligned=1, min_cov=1, req_claim=True)),
        ("claim_cov1", dict(min_aligned=0, min_cov=1, req_claim=True)),
    ]

    tier_results = []
    for name, kw in tiers:
        sub = _filter(rows, **kw)
        relabeled = [_relabel(r, explicit_neg) for r in sub]
        tier_results.append((name, relabeled))
        print(f"  [v4] tier {name}: n={len(relabeled)} pos={sum(r['y'] for r in relabeled)}")

    chosen, tier_name = None, None
    for name, relabeled in tier_results:
        if len(relabeled) >= TARGET_N:
            chosen, tier_name = relabeled, name
            break
    if chosen is None:
        # 未达目标：取样本量最大的 tier（优先 strict 质量）
        name, chosen = max(tier_results, key=lambda x: len(x[1]))
        tier_name = name

    write_jsonl(DST, chosen)
    n = len(chosen)
    pos = sum(1 for r in chosen if r["y"] == 1)
    cov0 = sum(1 for r in chosen if r.get("coverage", 0) == 0)
    stats = {
        "dataset": DST.name,
        "tier": tier_name,
        "target_n": TARGET_N,
        "n_pairs": n,
        "n_pos": pos,
        "pos_rate": round(pos / max(1, n), 4),
        "coverage0_rate": round(cov0 / max(1, n), 4),
        "coverage_dist": dict(sorted(Counter(r.get("coverage", 0) for r in chosen).items())),
        "hit_target": n >= TARGET_N,
    }
    write_json(STATS, stats)
    print(f"[v4] tier={tier_name} n={n} pos={pos} ({stats['pos_rate']:.1%}) "
          f"coverage0={stats['coverage0_rate']:.1%} target={'OK' if stats['hit_target'] else 'MISS'}")
    print(f"  -> {DST}")


if __name__ == "__main__":
    main()
