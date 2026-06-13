"""CLAIMARC 模型输入：双流 tokenization（§3.3 / §3.4）。

读取 data/final/dataset.jsonl，按 §3 把每条 (product, attribute) pair 切成两条 token 流：
  Claim Flow  X^c : [CLS][ATTR]{attr} [CLM]{seg} [SEP_C] ... [SEP]
  Evidence Flow X^e: [CLS][ATTR]{attr}[EVD] [PARAM]{..}[SEP_E].. [OCR]{..} [VLM]{..}
新增 6 类 special token，随机初始化随训练更新。

提供 build_tokenizer()、ClaimDataset、collate、make_loaders（按 room_id grouped split）。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset

SPECIAL_TOKENS = [
    "[ATTR]", "[CLM]", "[CLM_NULL]", "[EVD]",
    "[PARAM]", "[OCR]", "[VLM]", "[SEP_C]", "[SEP_E]",
]

L_C = 384
L_E = 384


def resolve_bge_path(name: str = "BAAI/bge-large-zh-v1.5") -> str:
    """优先 ModelScope 本地缓存（embed_worker 已下载），否则 HF 名。"""
    try:
        from modelscope import snapshot_download
        return snapshot_download(name.replace("BAAI/", "AI-ModelScope/"))
    except Exception:
        return name


def build_tokenizer(bge_path: str):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(bge_path)
    tok.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
    return tok


def _ids(tok, text: str) -> list[int]:
    return tok.encode(text or "", add_special_tokens=False)


def build_claim_ids(tok, rec: dict) -> list[int]:
    sp = tok.convert_tokens_to_ids
    cls, sep = tok.cls_token_id, tok.sep_token_id
    out = [cls, sp("[ATTR]")] + _ids(tok, rec.get("attribute_name", ""))
    claim = rec.get("claim", {}) or {}
    segs = claim.get("segments", []) or []
    if not claim.get("has_claim_srt") or not segs:
        out += [sp("[CLM_NULL]"), sep]
        return out[:L_C]
    for s in segs:
        out += [sp("[CLM]")] + _ids(tok, s.get("text", "")) + [sp("[SEP_C]")]
        if len(out) > L_C:
            break
    out += [sep]
    return out[:L_C]


def build_evidence_ids(tok, rec: dict) -> list[int]:
    sp = tok.convert_tokens_to_ids
    cls, sep = tok.cls_token_id, tok.sep_token_id
    out = [cls, sp("[ATTR]")] + _ids(tok, rec.get("attribute_name", "")) + [sp("[EVD]")]
    for src_tok, key, field in (
        ("[PARAM]", "evidence_params", "raw_text"),
        ("[OCR]", "evidence_ocr", "raw_text"),
        ("[VLM]", "evidence_vlm", "raw_quote"),
    ):
        items = rec.get(key, []) or []
        if not items:
            continue
        out += [sp(src_tok)]
        for it in items:
            out += _ids(tok, it.get(field, "")) + [sp("[SEP_E]")]
            if len(out) > L_E:
                break
        if len(out) > L_E:
            break
    out += [sep]
    return out[:L_E]


@dataclass
class Batch:
    c_ids: torch.Tensor
    c_mask: torch.Tensor
    e_ids: torch.Tensor
    e_mask: torch.Tensor
    y: torch.Tensor
    c: torch.Tensor
    attr: list
    pair_id: list


class ClaimDataset(Dataset):
    def __init__(self, records: list[dict], tok):
        self.recs = records
        self.tok = tok

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        r = self.recs[i]
        return {
            "c_ids": build_claim_ids(self.tok, r),
            "e_ids": build_evidence_ids(self.tok, r),
            "y": float(r.get("y", 0)),
            "c": float(r.get("c", 0.05)),
            "attr": r.get("attribute_id", ""),
            "pair_id": r.get("pair_id", ""),
        }


def make_collate(pad_id: int):
    def collate(items) -> Batch:
        def pad(key):
            seqs = [it[key] for it in items]
            m = max(len(s) for s in seqs)
            ids = torch.full((len(seqs), m), pad_id, dtype=torch.long)
            mask = torch.zeros((len(seqs), m), dtype=torch.long)
            for j, s in enumerate(seqs):
                ids[j, :len(s)] = torch.tensor(s, dtype=torch.long)
                mask[j, :len(s)] = 1
            return ids, mask
        c_ids, c_mask = pad("c_ids")
        e_ids, e_mask = pad("e_ids")
        return Batch(
            c_ids=c_ids, c_mask=c_mask, e_ids=e_ids, e_mask=e_mask,
            y=torch.tensor([it["y"] for it in items], dtype=torch.float),
            c=torch.tensor([it["c"] for it in items], dtype=torch.float),
            attr=[it["attr"] for it in items],
            pair_id=[it["pair_id"] for it in items],
        )
    return collate


def load_split(dataset_path: str) -> dict[str, list[dict]]:
    by = {"train": [], "val": [], "test": []}
    with open(dataset_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            by.get(r.get("split", "train"), by["train"]).append(r)
    return by
