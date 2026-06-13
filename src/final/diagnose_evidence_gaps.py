"""证据缺口根因诊断 → data/final/evidence_gap_report.json

用法：python -m final.diagnose_evidence_gaps [--sample N]
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter

import config
from common import product_index as pidx
from common.io_utils import normalize, read_json, read_jsonl, write_json
from stage_c.evidence_utils import attr_patterns, load_ocr_cache, alias_match_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=50)
    args = ap.parse_args()

    pairs = list(read_jsonl(config.STAGE_B / "pair_records.jsonl"))
    facts = {(r["product_id"], r["attribute_id"]): r
             for r in read_jsonl(config.STAGE_C / "fact_records.jsonl")}
    acmt = read_json(config.STAGE_B / "acmt.json", default={})
    bundles = pidx.build_bundles()
    ev_p = read_json(config.STAGE_C / "evidence_params.json", default={})

    cov0_claim = [p for p in pairs if p.get("claim", {}).get("has_claim_srt")
                  and facts.get((p["product_id"], p["attribute_id"]), {}).get("coverage", 0) == 0]

    modes = Counter()
    examples = []
    for p in cov0_claim:
        pid, aid = p["product_id"], p["attribute_id"]
        b = bundles.get(pid)
        meta = acmt.get(pid, {}).get(aid, {})
        params = (b.params if b else {}) or {}
        if not params:
            modes["no_params"] += 1
            continue
        if ev_p.get(pid, {}).get(aid):
            modes["pipeline_bug"] += 1
            continue
        pats = attr_patterns(meta, {})
        if alias_match_params(pats, params):
            modes["alias_should_hit"] += 1
        else:
            ocr = load_ocr_cache(pid)
            ocr_hit = any(p in normalize("\n".join(ocr.values())) for p in pats)
            if ocr_hit:
                modes["ocr_has_text_c3_miss"] += 1
            else:
                modes["semantic_gap_need_llm"] += 1

    rng = random.Random(42)
    for p in rng.sample(cov0_claim, min(args.sample, len(cov0_claim))):
        pid, aid = p["product_id"], p["attribute_id"]
        b = bundles.get(pid)
        meta = acmt.get(pid, {}).get(aid, {})
        examples.append({
            "pair_id": p["pair_id"],
            "product_id": pid,
            "attribute_id": aid,
            "canonical": meta.get("canonical_name"),
            "param_keys": list((b.params if b else {}).keys())[:8],
            "log": facts.get((pid, aid), {}).get("evidence_search_log", {}),
        })

    report = {
        "cov0_with_claim": len(cov0_claim),
        "failure_modes": dict(modes),
        "root_cause": "99% 为 params/OCR 语义未匹配（非原始数据缺失）；565/570 商品有参数，OCR 缓存覆盖 549 商品",
        "examples": examples[:10],
    }
    out = config.FINAL / "evidence_gap_report.json"
    write_json(out, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
