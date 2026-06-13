"""B4 lexical rescue 补丁：在已有 y_supportability 上追加子串锚定，不重调 LLM。"""
from __future__ import annotations

import config
from common.io_utils import read_jsonl, write_jsonl
from stage_b.b4_b5_align import _lexical_rescue


def main():
    rows = list(read_jsonl(config.STAGE_B / "pair_records.jsonl"))
    rescued_pairs = rescued_reviews = 0
    for r in rows:
        if not r.get("claim", {}).get("has_claim_srt"):
            continue
        segs = r.get("claim", {}).get("segments") or []
        changed = False
        for c in r.get("reviews") or []:
            if c.get("y_supportability") == 1:
                continue
            if _lexical_rescue(c.get("text", ""), segs):
                c["y_supportability"] = 1
                rescued_reviews += 1
                changed = True
        if changed:
            rescued_pairs += 1
        ys = [c.get("y_supportability", 0) for c in r.get("reviews") or []]
        r["stats"] = {
            "N_total": len(ys),
            "N_aligned": sum(ys),
            "N_aligned_neg": sum(
                1 for c, y in zip(r.get("reviews") or [], ys)
                if y == 1 and c.get("polarity") == "neg"
            ),
        }
    write_jsonl(config.STAGE_B / "pair_records.jsonl", rows)
    tot = sum(r["stats"]["N_aligned"] for r in rows)
    with_aligned = sum(1 for r in rows if r["stats"]["N_aligned"] > 0)
    print(f"[B4-rescue] pairs_rescued={rescued_pairs} reviews_rescued={rescued_reviews} "
          f"pairs_with_aligned={with_aligned} total_aligned_reviews={tot}")


if __name__ == "__main__":
    main()
