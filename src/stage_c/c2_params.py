"""Stage C2 — 逐属性 × 产品参数证据抽取（v4 增强版）。

匹配策略（级联）：
  1) CAS+ + acmt alias 反查（key + value 子串）
  2) bigram Jaccard 模糊 key 匹配（阈值 0.45）
  3) LLM 全量 params 语义匹配（对每个仍有空的属性；--force 时全商品重跑 LLM）

用法：python -m stage_c.c2_params [--force] [--no-llm]
"""
from __future__ import annotations

import argparse
import os

import config
from common import llm
from common import product_index as pidx
from common.io_utils import normalize, read_json, write_json
from stage_c.evidence_utils import alias_match_params, attr_patterns, fuzzy_match_params

C2_USE_BGE = os.environ.get("CLAIMARC_C2_BGE", "0") == "1"
C2_BGE_THRESHOLD = float(os.environ.get("CLAIMARC_C2_BGE_TAU", "0.80"))
C2_FUZZY_TAU = float(os.environ.get("CLAIMARC_C2_FUZZY_TAU", "0.45"))
C2_LLM_ALL = os.environ.get("CLAIMARC_C2_LLM_ALL", "1") == "1"  # True=alias 命中后也跑 LLM 补漏

C2_PROMPT = """角色：电商产品参数到属性的语义匹配员。
任务：对下列每个 attribute_id，从 params 字典中挑出语义对应的所有条目（多对一，全部列出）；
没有任何条目能对应的，返回空列表。
硬约束：只允许从下方 params 中取条目，禁止改写或自创取值；attribute_id 必须取自候选列表。

候选属性（attribute_id | 标准名）：
{attrs}

params 字典：
{params}

输出严格 JSON 数组：
[{{"attribute_id": "...", "matches": [{{"param_key": "...", "raw_text": "..."}}]}}]
只输出 JSON 数组。"""


def build_bge_index(pids, acmt, bundles, cas_for):
    strings = set()
    for pid in pids:
        for aid in acmt[pid]:
            meta = cas_for(bundles[pid].category).get(aid, {})
            strings.add(meta.get("canonical_name", aid))
            strings.update(acmt[pid][aid].get("aliases", []))
        for k in (bundles[pid].params or {}):
            strings.add(str(k))
    strings = [s for s in strings if s and s.strip()]
    if not strings:
        return None
    try:
        from common import embedding
        import numpy as np  # noqa: F401
        vecs = embedding.embed(strings)
        return {s: vecs[i] for i, s in enumerate(strings)}
    except Exception as e:  # noqa: BLE001
        print(f"  [C2] BGE 嵌入不可用({type(e).__name__})，跳过语义匹配。")
        return None


def bge_match(missing, acmt_p, params, cas_by_id, vec, threshold):
    import numpy as np
    res = {a: [] for a in missing}
    param_keys = [str(k) for k in params if str(k) in vec]
    if not param_keys:
        return res
    PK = np.stack([vec[k] for k in param_keys])
    for aid in missing:
        name = acmt_p[aid].get("canonical_name") or cas_by_id.get(aid, {}).get("canonical_name", aid)
        if name not in vec:
            continue
        sims = PK @ vec[name]
        best = int(sims.argmax())
        if float(sims[best]) >= threshold:
            pk = param_keys[best]
            res[aid].append({"param_key": pk, "raw_text": str(params[pk]),
                             "match": "bge", "score": round(float(sims[best]), 3)})
    return res


def llm_match(target_aids, acmt_p, params):
    if not target_aids or not params:
        return {a: [] for a in target_aids}
    attrs_block = "\n".join(
        f"- {a} | {acmt_p[a].get('canonical_name', a)}" for a in target_aids
    )
    params_block = "\n".join(f"{k}: {v}" for k, v in params.items())
    try:
        arr = llm.chat_json(
            C2_PROMPT.format(attrs=attrs_block, params=params_block),
            namespace="c2", max_tokens=2048,
        )
    except Exception:
        return {a: [] for a in target_aids}
    res = {a: [] for a in target_aids}
    valid_keys = set(params.keys())
    if isinstance(arr, list):
        for item in arr:
            if not isinstance(item, dict):
                continue
            aid = item.get("attribute_id")
            if aid not in res:
                continue
            for m in item.get("matches", []) or []:
                pk = m.get("param_key")
                if pk in valid_keys:
                    res[aid].append({"param_key": pk, "raw_text": str(params[pk]), "match": "llm"})
    return res


def match_product(pid, acmt_p, params, cas_by_id, vec, use_llm, force_llm):
    ev = {aid: [] for aid in acmt_p}
    for aid in acmt_p:
        patterns = attr_patterns(acmt_p[aid], cas_by_id.get(aid, {}))
        if not patterns:
            continue
        hits = alias_match_params(patterns, params)
        if not hits:
            hits = fuzzy_match_params(patterns, params, C2_FUZZY_TAU)
        ev[aid] = hits

    missing = [a for a, lst in ev.items() if not lst]
    if missing and vec is not None and C2_USE_BGE:
        bm = bge_match(missing, acmt_p, params, cas_by_id, vec, C2_BGE_THRESHOLD)
        for a, lst in bm.items():
            if lst:
                ev[a] = lst
        missing = [a for a, lst in ev.items() if not lst]

    if use_llm:
        llm_aids = list(acmt_p.keys()) if (force_llm or C2_LLM_ALL) else missing
        if force_llm:
            llm_aids = [a for a in llm_aids if not ev[a]] if not C2_LLM_ALL else llm_aids
        elif C2_LLM_ALL:
            llm_aids = missing
        if llm_aids:
            fb = llm_match(llm_aids, acmt_p, params)
            for a, lst in fb.items():
                if lst and (not ev[a] or force_llm):
                    # merge dedup by param_key
                    seen = {h["param_key"] for h in ev[a]}
                    for h in lst:
                        if h["param_key"] not in seen:
                            ev[a].append(h)
                            seen.add(h["param_key"])
    return ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default=None)
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--force", action="store_true", help="忽略已有 evidence_params，全量重跑")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    acmt = read_json(config.STAGE_B / "acmt.json", default={})
    bundles = pidx.build_bundles()
    cas_cache: dict[str, dict] = {}

    def cas_for(cat: str) -> dict:
        if cat not in cas_cache:
            cas_cache[cat] = {a["attribute_id"]: a for a in read_json(
                config.STAGE_A / f"CAS+_{cat}.json", default={"attributes": []}).get("attributes", [])}
        return cas_cache[cat]

    pids = [p for p in acmt if p in bundles]
    if args.category:
        pids = [p for p in pids if bundles[p].category == args.category]
    if args.limit:
        pids = pids[:args.limit]

    prev = {} if args.force else read_json(config.STAGE_C / "evidence_params.json", default={})
    vec = build_bge_index(pids, acmt, bundles, cas_for) if (C2_USE_BGE and not args.no_llm) else None

    out = dict(prev)
    n_llm = 0
    for i, pid in enumerate(pids):
        if not args.force and pid in out and all(out[pid].values()):
            continue
        b = bundles[pid]
        params = b.params or {}
        if not params:
            out[pid] = {aid: [] for aid in acmt[pid]}
            continue
        ev = match_product(pid, acmt[pid], params, cas_for(b.category), vec,
                           use_llm=not args.no_llm, force_llm=args.force)
        out[pid] = ev
        if not args.no_llm:
            n_llm += 1
        if (i + 1) % 50 == 0:
            print(f"  [C2] {i + 1}/{len(pids)}", flush=True)

    write_json(config.STAGE_C / "evidence_params.json", out)
    hit = sum(1 for p in out.values() for lst in p.values() if lst)
    total = sum(len(p) for p in out.values())
    print(f"[C2] products={len(out)} attr-hits={hit}/{total} ({hit/max(1,total):.1%}) "
          f"llm_products={n_llm} -> evidence_params.json")


if __name__ == "__main__":
    main()
