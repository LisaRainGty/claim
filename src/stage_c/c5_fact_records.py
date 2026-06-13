"""Stage C5 — 三源证据并列 + 规则 rescue + 调试日志。

在 C2/C3/C4 基础上，对仍无证据的属性执行：
  - param alias/value 子串匹配
  - OCR 缓存子串匹配
产出 fact_records.jsonl，附 evidence_search_log。

用法：python -m stage_c.c5_fact_records
"""
from __future__ import annotations

from collections import Counter

import config
from common import product_index as pidx
from common.io_utils import read_json, read_jsonl, write_jsonl
from stage_c.evidence_utils import load_ocr_cache, rescue_evidence


def main():
    acmt = read_json(config.STAGE_B / "acmt.json", default={})
    ev_params = read_json(config.STAGE_C / "evidence_params.json", default={})
    ev_ocr = read_json(config.STAGE_C / "evidence_ocr.json", default={})
    ev_vlm = read_json(config.STAGE_C / "evidence_vlm.json", default={})
    bundles = pidx.build_bundles()

    cas_cache: dict[str, dict] = {}

    def cas_for(cat: str) -> dict:
        if cat not in cas_cache:
            cas_cache[cat] = {a["attribute_id"]: a for a in read_json(
                config.STAGE_A / f"CAS+_{cat}.json", default={"attributes": []}).get("attributes", [])}
        return cas_cache[cat]

    rows = []
    n_rescued = 0
    for pid, attrs in acmt.items():
        b = bundles.get(pid)
        cat = b.category if b else ""
        cas = cas_for(cat) if cat else {}
        ocr_cache = load_ocr_cache(pid)
        for aid, meta in attrs.items():
            p = list(ev_params.get(pid, {}).get(aid, []) or [])
            o = list(ev_ocr.get(pid, {}).get(aid, []) or [])
            v = list(ev_vlm.get(pid, {}).get(aid, []) or [])
            log = {"sources": ["c2", "c3", "c4"],
                   "c2": len(p), "c3": len(o), "c4": len(v)}

            if not p and not o and not v:
                rp, ro, _, rlog = rescue_evidence(
                    pid, aid, meta, cas.get(aid, {}),
                    b.params if b else {}, ocr_cache,
                )
                if rp:
                    p = rp
                    log["rescue"] = "param"
                    n_rescued += 1
                elif ro:
                    o = ro
                    log["rescue"] = "ocr"
                    n_rescued += 1
                log["rescue_detail"] = rlog

            count = {"params": len(p), "ocr": len(o), "vlm": len(v)}
            coverage = sum(1 for n in count.values() if n > 0)
            rows.append({
                "fact_id": f"f{pid}__{aid}",
                "product_id": pid,
                "category": cat,
                "attribute_id": aid,
                "evidence_params": p,
                "evidence_ocr": o,
                "evidence_vlm": v,
                "evidence_count": count,
                "coverage": coverage,
                "confidence": config.CONFIDENCE_BY_COVERAGE.get(coverage, "absent"),
                "evidence_search_log": log,
            })

    write_jsonl(config.STAGE_C / "fact_records.jsonl", rows)
    cov = Counter(r["coverage"] for r in rows)
    print(f"[C5] fact_records={len(rows)} rescued={n_rescued} "
          f"coverage_dist={dict(sorted(cov.items()))} -> fact_records.jsonl")


if __name__ == "__main__":
    main()
