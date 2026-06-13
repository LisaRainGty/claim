"""数据质量深度诊断 → data/final/quality_diagnosis.json + docs 用统计。

用法：python -m final.diagnose_quality
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict

import config
from common.io_utils import read_jsonl, write_json


def _explicit_neg(rec: dict) -> bool:
    for c in rec.get("reviews", []):
        if int(c.get("y_supportability", 0)) == 1 and c.get("polarity") == "neg":
            if c.get("explicit_fact_hit"):
                return True
    return False


def diagnose_dataset(path, pair_records: dict | None = None) -> dict:
    rows = list(read_jsonl(path))
    n = len(rows)
    pos = sum(1 for r in rows if r["y"] == 1)
    cov = Counter(r.get("coverage", 0) for r in rows)
    na = [r.get("label_audit", {}).get("n_aligned", 0) for r in rows]
    single_neg_y1 = sum(
        1 for r in rows
        if r["y"] == 1 and r.get("label_audit", {}).get("n_neg_aligned", 0) == 1
    )
    stats = {
        "path": str(path),
        "n": n,
        "pos_rate": round(pos / max(1, n), 4),
        "coverage_dist": dict(sorted(cov.items())),
        "coverage0_pct": round(cov[0] / max(1, n), 4),
        "n_aligned0_pct": round(sum(1 for x in na if x == 0) / max(1, n), 4),
        "single_neg_among_y1": round(single_neg_y1 / max(1, pos), 4),
        "mean_c": round(sum(r.get("c", 0) for r in rows) / max(1, n), 4),
    }
    if pair_records:
        exp = sum(1 for r in rows if r["y"] == 1 and _explicit_neg(pair_records.get(r["pair_id"], {})))
        stats["y1_explicit_fact_pct"] = round(exp / max(1, pos), 4)
    return stats


def main():
    pr = {r["pair_id"]: r for r in read_jsonl(config.STAGE_B / "pair_records.jsonl")}

    # Stage-level stats
    resolved = list(read_jsonl(config.STAGE_A / "resolved_aspects.jsonl"))
    type_c = Counter(r.get("type", "?") for r in resolved)
    pol_c = Counter(r.get("polarity", "?") for r in resolved)
    exp_c = sum(1 for r in resolved if r.get("explicit_fact_hit"))

    pr_stats = {
        "n_pairs": len(pr),
        "has_claim_srt": sum(1 for r in pr.values() if r.get("claim", {}).get("has_claim_srt")),
        "N_aligned0": sum(1 for r in pr.values() if r.get("stats", {}).get("N_aligned", 0) == 0),
        "N_aligned0_among_has_claim": sum(
            1 for r in pr.values()
            if r.get("claim", {}).get("has_claim_srt")
            and r.get("stats", {}).get("N_aligned", 0) == 0
        ),
    }

    datasets = [
        config.DATASET_PATH,
        config.FINAL / "dataset_claim.jsonl",
        config.FINAL / "dataset_verify_faithful.jsonl",
        config.FINAL / "dataset_v3_hq.jsonl",
    ]

    report = {
        "stage_a": {
            "n_aspects": len(resolved),
            "type_dist": dict(type_c),
            "polarity_dist": dict(pol_c),
            "explicit_fact_hit_rate": round(exp_c / max(1, len(resolved)), 4),
        },
        "stage_b": pr_stats,
        "datasets": {},
        "label_noise_sources": {
            "n_aligned0_unobserved": pr_stats["N_aligned0"],
            "single_neg_flip_potential": sum(
                1 for r in pr.values()
                if r.get("stats", {}).get("N_aligned_neg", 0) == 1
                and r.get("stats", {}).get("N_aligned", 0) >= 1
            ),
            "has_claim_no_alignment": pr_stats["N_aligned0_among_has_claim"],
        },
    }

    for p in datasets:
        if p.exists():
            report["datasets"][p.name] = diagnose_dataset(p, pr)

    # Coverage=0 root cause: fact_records missing vs alias mismatch
    facts = {(r["product_id"], r["attribute_id"]): r
             for r in read_jsonl(config.STAGE_C / "fact_records.jsonl")}
    cov0_has_fact = 0
    cov0_no_fact = 0
    for r in read_jsonl(config.DATASET_PATH):
        if r.get("coverage", 0) != 0:
            continue
        k = (r["product_id"], r["attribute_id"])
        if k in facts and facts[k].get("evidence_count", {}).get("params", 0) > 0:
            cov0_has_fact += 1
        else:
            cov0_no_fact += 1
    report["coverage0_root"] = {
        "total_cov0": cov0_no_fact + cov0_has_fact,
        "has_params_but_cov0": cov0_has_fact,
        "no_fact_record": cov0_no_fact,
    }

    out = config.FINAL / "quality_diagnosis.json"
    write_json(out, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\n[diagnose] -> {out}")


if __name__ == "__main__":
    main()
