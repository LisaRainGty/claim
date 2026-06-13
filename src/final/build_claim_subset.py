"""从 dataset.jsonl 筛出 has_claim_srt=True 的子集 → dataset_claim.jsonl。

用法：python -m final.build_claim_subset
"""
from __future__ import annotations

import config
from common.io_utils import read_jsonl, write_jsonl


def main():
    rows = [r for r in read_jsonl(config.DATASET_PATH)
            if r.get("claim", {}).get("has_claim_srt")]
    write_jsonl(config.FINAL / "dataset_claim.jsonl", rows)
    pos = sum(1 for r in rows if r["y"] == 1)
    print(f"[claim_subset] n={len(rows)} pos={pos} ({pos / max(1, len(rows)):.1%})")


if __name__ == "__main__":
    main()
