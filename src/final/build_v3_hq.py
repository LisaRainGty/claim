"""构建高质量 v3 数据集 dataset_v3_hq.jsonl。

在 dataset_claim（has_claim_srt=True）基础上，叠加文献启发的弱监督去噪：
  1. n_aligned >= MIN_ALIGNED：仅保留存在 claim-评论对齐的 pair
  2. y=1 需 neg_share >= NEG_SHARE_TH（默认 0.30），而非"任一 neg 即正"
  3. y=1 额外需 explicit_fact_hit 或 n_neg_aligned >= 2（削减单条弱负翻转）
  4. y=0 且 coverage=0 且 n_aligned<2 剔除（无证据的弱负样本）
  5. 重算样本权重 c（f_sat × decisive，floor=0.2）
  6. 保留原 room_id split（不重新划分，防 p-hacking）

用法：
  python -m final.build_v3_hq
  NEG_SHARE_TH=0.25 MIN_ALIGNED=2 python -m final.build_v3_hq
"""
from __future__ import annotations

import json
import math
import os
from collections import Counter

import config
from common.io_utils import read_jsonl, write_json, write_jsonl

SRC = config.FINAL / "dataset_claim.jsonl"
PAIR_RECORDS = config.STAGE_B / "pair_records.jsonl"
DST = config.FINAL / "dataset_v3_hq.jsonl"
STATS = config.FINAL / "table1_v3_hq.json"

MIN_ALIGNED = int(os.environ.get("MIN_ALIGNED", "1"))
NEG_SHARE_TH = float(os.environ.get("NEG_SHARE_TH", "0.30"))
REQUIRE_EXPLICIT_OR_MULTI = os.environ.get("REQUIRE_EXPLICIT_OR_MULTI", "1") == "1"
MIN_COV_FOR_NEG0 = int(os.environ.get("MIN_COV_FOR_NEG0", "1"))
K_SAT = float(os.environ.get("K_SAT", "3.0"))
C_FLOOR = float(os.environ.get("C_FLOOR", "0.2"))


def _load_explicit_neg(pair_records: dict[str, dict]) -> dict[str, bool]:
    out = {}
    for pid, rec in pair_records.items():
        hit = False
        for c in rec.get("reviews", []):
            if int(c.get("y_supportability", 0)) != 1:
                continue
            if c.get("polarity") == "neg" and c.get("explicit_fact_hit"):
                hit = True
                break
        out[pid] = hit
    return out


def _compute_c(y: int, na: int, neg_share: float) -> float:
    f_sat = 1.0 - math.exp(-na / K_SAT)
    decisive = abs(neg_share - 0.5) * 2.0
    return round(max(C_FLOOR, min(1.0, f_sat * (0.5 + 0.5 * decisive))), 4)


def build_row(r: dict, explicit_neg: dict[str, bool]) -> dict | None:
    a = r.get("label_audit", {})
    na = int(a.get("n_aligned", 0))
    if na < MIN_ALIGNED:
        return None

    sn = float(a.get("S_neg", 0.0))
    sp = float(a.get("S_pos", 0.0))
    neg_share = sn / (sn + sp) if (sn + sp) > 0 else 0.0
    n_neg = int(a.get("n_neg_aligned", 0))

    y = 1 if neg_share >= NEG_SHARE_TH else 0
    if y == 1 and REQUIRE_EXPLICIT_OR_MULTI:
        if not (explicit_neg.get(r["pair_id"], False) or n_neg >= 2):
            y = 0

    cov = int(r.get("coverage", 0))
    if y == 0 and cov < MIN_COV_FOR_NEG0 and na < 2:
        return None

    c = _compute_c(y, na, neg_share)
    out = dict(r)
    out["y"] = y
    out["c"] = c
    out["label_audit"] = {
        **a,
        "neg_share": round(neg_share, 4),
        "v3_filter": {
            "neg_share_th": NEG_SHARE_TH,
            "min_aligned": MIN_ALIGNED,
            "require_explicit_or_multi": REQUIRE_EXPLICIT_OR_MULTI,
            "min_cov_for_neg0": MIN_COV_FOR_NEG0,
        },
    }
    return out


def main():
    if not SRC.exists():
        raise SystemExit(f"missing {SRC}; run final.join_split then filter has_claim_srt")

    pair_records = {r["pair_id"]: r for r in read_jsonl(PAIR_RECORDS)}
    explicit_neg = _load_explicit_neg(pair_records)

    kept, dropped = [], Counter()
    for r in read_jsonl(SRC):
        a = r.get("label_audit", {})
        na = int(a.get("n_aligned", 0))
        if na < MIN_ALIGNED:
            dropped["n_aligned"] += 1
            continue
        o = build_row(r, explicit_neg)
        if o is None:
            dropped["weak_neg_no_evidence"] += 1
        else:
            kept.append(o)

    write_jsonl(DST, kept)

    n = len(kept)
    pos = sum(1 for r in kept if r["y"] == 1)
    cov0 = sum(1 for r in kept if r.get("coverage", 0) == 0)
    splits = Counter(r.get("split", "?") for r in kept)
    split_pos = {s: sum(1 for r in kept if r.get("split") == s and r["y"] == 1)
                 for s in ("train", "val", "test")}

    stats = {
        "dataset": str(DST.name),
        "n_pairs": n,
        "n_pos": pos,
        "pos_rate": round(pos / max(1, n), 4),
        "coverage0_rate": round(cov0 / max(1, n), 4),
        "coverage_dist": dict(sorted(Counter(r.get("coverage", 0) for r in kept).items())),
        "split": {s: {"n": splits[s], "pos": split_pos.get(s, 0),
                      "pos_rate": round(split_pos.get(s, 0) / max(1, splits[s]), 4)}
                  for s in ("train", "val", "test") if splits[s]},
        "filters": {
            "MIN_ALIGNED": MIN_ALIGNED,
            "NEG_SHARE_TH": NEG_SHARE_TH,
            "REQUIRE_EXPLICIT_OR_MULTI": REQUIRE_EXPLICIT_OR_MULTI,
            "MIN_COV_FOR_NEG0": MIN_COV_FOR_NEG0,
        },
        "dropped": dict(dropped),
        "source": str(SRC.name),
    }
    write_json(STATS, stats)

    print(f"[v3_hq] kept={n} pos={pos} ({stats['pos_rate']:.1%}) "
          f"coverage0={stats['coverage0_rate']:.1%}")
    print(f"[v3_hq] dropped={dict(dropped)} -> {DST}")
    for s in ("train", "val", "test"):
        if s in stats["split"]:
            d = stats["split"][s]
            print(f"  {s}: n={d['n']} pos={d['pos']} ({d['pos_rate']:.1%})")


if __name__ == "__main__":
    main()
