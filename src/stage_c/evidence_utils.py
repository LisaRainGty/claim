"""Stage C 共享证据匹配与 rescue 工具。"""
from __future__ import annotations

import json
from pathlib import Path

import config
from common.io_utils import bigram_jaccard, normalize, read_json


def attr_patterns(meta: dict, cas_meta: dict | None = None) -> set[str]:
    """收集属性全部可匹配字符串（归一化）。"""
    pats: set[str] = set()
    for src in (meta, cas_meta or {}):
        for s in [src.get("canonical_name", "")] + list(src.get("aliases", [])):
            n = normalize(s)
            if len(n) >= 2:
                pats.add(n)
    return pats


def alias_match_params(patterns: set[str], params: dict) -> list[dict]:
    """alias / 子串匹配 param key（及 key+value 组合）。"""
    hits: list[dict] = []
    seen: set[str] = set()
    for k, v in (params or {}).items():
        nk = normalize(str(k))
        nv = normalize(str(v))
        blob = nk + nv
        matched = nk in patterns or any(p and (p in nk or nk in p) for p in patterns)
        if not matched:
            matched = any(p in nv or p in blob for p in patterns)
        if matched and k not in seen:
            seen.add(k)
            hits.append({"param_key": k, "raw_text": str(v), "match": "alias"})
    return hits


def fuzzy_match_params(patterns: set[str], params: dict, threshold: float = 0.45) -> list[dict]:
    """bigram Jaccard 模糊匹配 param key。"""
    if not patterns:
        return []
    hits: list[dict] = []
    seen: set[str] = set()
    for k, v in (params or {}).items():
        nk = normalize(str(k))
        if not nk or k in seen:
            continue
        best = max((bigram_jaccard(nk, p), p) for p in patterns)
        if best[0] >= threshold:
            seen.add(k)
            hits.append({"param_key": k, "raw_text": str(v),
                          "match": "fuzzy", "score": round(best[0], 3)})
    return hits


def ocr_substring_match(patterns: set[str], ocr_texts: dict[str, str]) -> list[dict]:
    """在 OCR 缓存中子串搜索属性名。"""
    hits: list[dict] = []
    for ip, txt in (ocr_texts or {}).items():
        if not txt.strip():
            continue
        norm = normalize(txt)
        for p in patterns:
            if p in norm:
                # 取含关键词的一行
                for line in txt.splitlines():
                    if p in normalize(line):
                        hits.append({"raw_text": line.strip()[:200], "image_path": ip,
                                     "match": "ocr_substr"})
                        break
                break
    return hits


def load_ocr_cache(pid: str) -> dict[str, str]:
    p = config.STAGE_C / "ocr_text" / f"{pid}.json"
    return read_json(p, default={}) or {}


def rescue_evidence(pid: str, aid: str, meta: dict, cas_meta: dict,
                    params: dict, ocr_texts: dict[str, str] | None = None) -> tuple[list, list, list, dict]:
    """对 C2/C3/C4 均未命中的属性做规则 rescue。返回 (params, ocr, vlm_empty, log)。"""
    patterns = attr_patterns(meta, cas_meta)
    log = {"patterns": list(patterns)[:5], "steps": []}
    if not patterns:
        log["steps"].append("no_patterns")
        return [], [], [], log

    p_hits = alias_match_params(patterns, params)
    if p_hits:
        log["steps"].append(f"param_alias:{len(p_hits)}")
    else:
        p_hits = fuzzy_match_params(patterns, params)
        if p_hits:
            log["steps"].append(f"param_fuzzy:{len(p_hits)}")

    ocr_texts = ocr_texts if ocr_texts is not None else load_ocr_cache(pid)
    o_hits = ocr_substring_match(patterns, ocr_texts)
    if o_hits:
        log["steps"].append(f"ocr_substr:{len(o_hits)}")

    if not p_hits and not o_hits:
        log["steps"].append("miss")

    return p_hits, o_hits, [], log
