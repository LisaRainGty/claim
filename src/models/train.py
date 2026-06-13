"""CLAIMARC 训练与评估（严格对齐 §3.2.7–§3.2.9, §4.3）。

- Attribute-Blocked RACL：内存库 g 向量按 (attribute, y) 分区；正例 Kp=3、同属性反标签
  hard neg Kn=5（长尾 fallback 全局反标签）；InfoNCE τ=0.07；按可靠性权重 c 加权。
- 两阶段：warmup(仅 CE) → +CL(λ=0.3)，每 epoch 末重建 FAISS。
- 差分 LR（编码器 2e-5 / 融合+头 1e-4）、线性 warmup+衰减、梯度累积(有效 batch 32)、bf16。
- 指标（§4.3 / 用户指定）：Macro-F1(主)、AUPRC、AUROC、可靠性加权 F1(c)、ECE；
  val 上按 Macro-F1 选阈值。推理：forward + RKC + 自一致 abstain(δ=0.3)。

用法：python -m models.train --dataset .../dataset.jsonl --seed 0 [--no_cl|--no_fusion|--no_lora|--no_weight]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score

from models.data import (ClaimDataset, make_collate, load_split, build_tokenizer,
                         resolve_bge_path, SPECIAL_TOKENS)
from models.model import CLAIMARC


def set_seed(s=42):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def asl_loss(logit, y, gamma_pos=0.0, gamma_neg=4.0, clip=0.05, eps=1e-8):
    """Asymmetric Loss（Ridnik et al. ICCV'21），高 neg:pos 不平衡的 SOTA，逐样本返回。"""
    p = torch.sigmoid(logit)
    pm = (p - clip).clamp(min=0)               # 负样本概率平移，丢弃极易负例
    los_pos = y * torch.log(p.clamp(min=eps)) * (1 - p) ** gamma_pos
    los_neg = (1 - y) * torch.log((1 - pm).clamp(min=eps)) * (pm ** gamma_neg)
    return -(los_pos + los_neg)


def focal_loss(logit, y, gamma=2.0, alpha=0.5, eps=1e-8):
    p = torch.sigmoid(logit)
    los_pos = alpha * y * torch.log(p.clamp(min=eps)) * (1 - p) ** gamma
    los_neg = (1 - alpha) * (1 - y) * torch.log((1 - p).clamp(min=eps)) * p ** gamma
    return -(los_pos + los_neg)


def cls_loss(logit, y, cw, mode, pos_weight, gamma_neg=4.0, gamma_pos=0.0):
    if mode == "asl":
        per = asl_loss(logit.float(), y, gamma_pos=gamma_pos, gamma_neg=gamma_neg)
    elif mode == "focal":
        per = focal_loss(logit.float(), y, gamma=gamma_neg)
    else:
        per = F.binary_cross_entropy_with_logits(logit.float(), y, reduction="none",
                                                 pos_weight=pos_weight)
    return (per * cw).mean()


# ----------------------------- 内存库 + InfoNCE -----------------------------
class MemoryBank:
    def __init__(self, g: torch.Tensor, attrs: list[str], y: torch.Tensor):
        self.g = g
        self.attrs = np.array(attrs)
        self.y = y.cpu().numpy()

    def neighbors(self, gq: torch.Tensor, mask: np.ndarray, k: int):
        idx = np.nonzero(mask)[0]
        if len(idx) == 0:
            return np.array([], dtype=int)
        sims = (self.g[idx] @ gq)
        kk = min(k, len(idx))
        top = torch.topk(sims, kk).indices.cpu().numpy()
        return idx[top]


def info_nce(g_anchor, g_pos, g_negs, tau=0.07):
    pos = (g_anchor * g_pos).sum() / tau
    if len(g_negs) == 0:
        return torch.tensor(0.0, device=g_anchor.device)
    neg = (g_negs @ g_anchor) / tau
    denom = torch.logsumexp(torch.cat([pos.unsqueeze(0), neg]), 0)
    return -(pos - denom)


def contrastive_loss(g, batch, bank: MemoryBank, cw, Kp=3, Kn=5, tau=0.07, global_neg=False):
    losses = []
    g_d = F.normalize(g, dim=-1)
    for i in range(len(batch.y)):
        a = batch.attr[i]; yi = int(batch.y[i].item())
        same = (bank.attrs == a)
        pos_mask = same & (bank.y == yi)
        if global_neg:
            neg_mask = (bank.y != yi)  # 全集合随机反标签（消融对照）
        else:
            neg_mask = same & (bank.y != yi)
            if neg_mask.sum() == 0:
                neg_mask = (bank.y != yi)
        pos_idx = bank.neighbors(g_d[i].detach(), pos_mask, Kp)
        neg_idx = bank.neighbors(g_d[i].detach(), neg_mask, Kn)
        if len(pos_idx) == 0:
            continue
        g_negs = bank.g[neg_idx] if len(neg_idx) else bank.g[:0]
        li = 0.0
        for pj in pos_idx:
            li = li + info_nce(g_d[i], bank.g[pj], g_negs, tau)
        losses.append(cw[i] * li / max(1, len(pos_idx)))
    if not losses:
        return torch.tensor(0.0, device=g.device)
    return torch.stack(losses).mean()


# ----------------------------- 评估 -----------------------------
@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    logits, gs, ys, cs, attrs = [], [], [], [], []
    for b in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            lg, g = model(b.c_ids.to(device), b.c_mask.to(device), b.e_ids.to(device), b.e_mask.to(device))
        logits.append(torch.sigmoid(lg.float()).cpu()); gs.append(g.float().cpu())
        ys.append(b.y); cs.append(b.c); attrs += b.attr
    return (torch.cat(logits).numpy(), torch.cat(gs), torch.cat(ys).numpy(),
            torch.cat(cs).numpy(), attrs)


def macro_f1(y, pred, w=None):
    return f1_score(y, pred, average="macro", sample_weight=w, zero_division=0)


def best_threshold_macroF1(y, p):
    best_t, best = 0.5, -1
    for t in np.linspace(0.02, 0.98, 49):
        f = macro_f1(y, (p >= t).astype(int))
        if f > best:
            best, best_t = f, t
    return best_t


def ece(y, p, n_bins=15):
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for i in range(n_bins):
        m = (p >= bins[i]) & (p < bins[i + 1] if i < n_bins - 1 else p <= bins[i + 1])
        if m.sum() == 0:
            continue
        conf = p[m].mean(); acc = (y[m] == (p[m] >= 0.5)).mean()
        e += (m.mean()) * abs(conf - acc)
    return float(e)


def rkc_predict(train_g, train_y, train_c, test_g, k=10):
    sims = test_g @ train_g.T
    kk = min(k, train_g.shape[0])
    top = torch.topk(sims, kk, dim=1)
    idx, val = top.indices.numpy(), top.values.numpy()
    tc, ty = train_c[idx], train_y[idx]
    w = tc * np.clip(val, 0, None)
    num = (w * ty).sum(1); den = w.sum(1) + 1e-8
    return num / den


def rkc_attr_predict(train_g, train_y, train_c, train_attr, test_g, test_attr, k=10):
    """属性分块检索增强 kNN（§3.4 RKC）：在同一属性的训练近邻内做可信度加权投票，
    回退到全局检索当同属性近邻不足。"""
    g_tr = F.normalize(train_g, dim=-1)
    g_te = F.normalize(test_g, dim=-1)
    sims = (g_te @ g_tr.T).numpy()
    atr = np.asarray(train_attr); ate = np.asarray(test_attr)
    n = g_te.shape[0]
    out = np.zeros(n)
    for i in range(n):
        idx = np.where(atr == ate[i])[0]
        if len(idx) < 3:
            idx = np.arange(len(atr))
        s = sims[i, idx]
        kk = min(k, len(idx))
        top = np.argpartition(-s, kk - 1)[:kk]
        j = idx[top]
        w = train_c[j] * np.clip(s[top], 0, None)
        out[i] = (w * train_y[j]).sum() / (w.sum() + 1e-8)
    return out


def retrieval_quality(test_g, test_y, test_attr, k=10):
    """Label-match@10 与 Attribute-match mAP@10（§4.3 检索表征质量）。"""
    g = F.normalize(test_g, dim=-1)
    sims = g @ g.T
    n = len(test_y)
    sims.fill_diagonal_(-2)
    kk = min(k, n - 1)
    top = torch.topk(sims, kk, dim=1).indices.numpy()
    ty = np.array(test_y); ta = np.array(test_attr)
    lm = np.mean([(ty[top[i]] == ty[i]).mean() for i in range(n)])
    aps = []
    for i in range(n):
        rel = (ta[top[i]] == ta[i]).astype(int)
        if rel.sum() == 0:
            aps.append(0.0); continue
        prec = np.cumsum(rel) / (np.arange(kk) + 1)
        aps.append((prec * rel).sum() / rel.sum())
    return round(float(lm), 4), round(float(np.mean(aps)), 4)


def evaluate(model, loaders, device, train_pack, tag="", seed=0):
    p_val, g_val, y_val, _, attr_val = predict(model, loaders["val"], device)
    thr = best_threshold_macroF1(y_val, p_val)
    p, g, y, c, attrs = predict(model, loaders["test"], device)
    pred = (p >= thr).astype(int)
    res = {
        "tag": tag, "seed": seed, "thr": round(float(thr), 3),
        "macro_f1": round(macro_f1(y, pred), 4),
        "pos_f1": round(f1_score(y, pred, zero_division=0), 4),
        "wF1": round(macro_f1(y, pred, w=np.clip(c, 0.05, None)), 4),
        "auprc": round(average_precision_score(y, p), 4) if len(set(y)) > 1 else None,
        "auroc": round(roc_auc_score(y, p), 4) if len(set(y)) > 1 else None,
        "ece": round(ece(y, p), 4),
        "n_test": int(len(y)), "pos_test": int(y.sum()),
    }
    tg, ty, tc = train_pack
    _, gtr_full, _, _, attr_tr = predict(model, loaders["train"], device)
    # ---- 属性分块检索增强推理（RKC）：在 val 上调融合权重 α，再用于 test，避免泄漏 ----
    prkc_val = rkc_attr_predict(gtr_full, ty, tc, attr_tr, g_val, attr_val)
    best_a, best_s = 1.0, -1.0
    for a in np.linspace(0.0, 1.0, 11):
        s = average_precision_score(y_val, a * p_val + (1 - a) * prkc_val) if len(set(y_val)) > 1 else 0
        if s > best_s:
            best_s, best_a = s, a
    prkc = rkc_attr_predict(gtr_full, ty, tc, attr_tr, g, attrs)
    comb = best_a * p + (1 - best_a) * prkc
    thr_rkc = best_threshold_macroF1(y_val, best_a * p_val + (1 - best_a) * prkc_val)
    res["alpha_rkc"] = round(float(best_a), 2)
    res["auprc_rkc"] = round(average_precision_score(y, comb), 4) if len(set(y)) > 1 else None
    res["auroc_rkc"] = round(roc_auc_score(y, comb), 4) if len(set(y)) > 1 else None
    res["macro_f1_rkc"] = round(macro_f1(y, (comb >= thr_rkc).astype(int)), 4)
    res["wF1_rkc"] = round(macro_f1(y, (comb >= thr_rkc).astype(int), w=np.clip(c, 0.05, None)), 4)
    lm, amap = retrieval_quality(g, y, attrs)
    res["label_match@10"] = lm
    res["attr_mAP@10"] = amap
    return res


# ----------------------------- 训练 -----------------------------
def train(args, splits=None, return_model=False):
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.backbone == "bert":
        from models.baselines_ft import resolve as resolve_bert
        bge = resolve_bert("bert-base-chinese")
    elif args.backbone == "roberta":
        from models.baselines_ft import resolve as resolve_bert
        bge = resolve_bert("hfl/chinese-roberta-wwm-ext")
    else:
        bge = resolve_bge_path()
    tok = build_tokenizer(bge)
    if splits is None:
        splits = load_split(args.dataset)
    print({k: len(v) for k, v in splits.items()},
          "pos:", {k: int(sum(r["y"] for r in v)) for k, v in splits.items()}, flush=True)
    collate = make_collate(tok.pad_token_id)
    loaders = {
        s: DataLoader(ClaimDataset(splits[s], tok), batch_size=args.bs,
                      shuffle=(s == "train"), collate_fn=collate, num_workers=2)
        for s in ("train", "val", "test")
    }
    model = CLAIMARC(bge, len(tok), n_special=len(SPECIAL_TOKENS),
                     n_fusion=(0 if args.no_fusion else args.n_fusion),
                     use_lora=not args.no_lora, fusion_dropout=args.fusion_dropout,
                     lora_rank=args.lora_rank, xattn_dir=args.xattn_dir,
                     indep_proj=args.indep_proj, ffn=args.ffn, heads=args.heads,
                     enc_train=getattr(args, "enc_train", "lora"),
                     unfreeze_top=getattr(args, "unfreeze_top", 0),
                     ret_disc=not getattr(args, "no_ret_disc", False)).to(device)
    opt = torch.optim.AdamW(model.param_groups(args.lr, args.lr_head),
                            betas=(0.9, 0.999), weight_decay=0.01)
    train_recs = splits["train"]
    n_pos = sum(r["y"] for r in train_recs); n_neg = len(train_recs) - n_pos
    pw = args.pos_weight if args.pos_weight > 0 else (n_neg / max(1, n_pos))
    pos_weight = torch.tensor(min(pw, 50.0), device=device)
    print(f"[train] pos_weight={float(pos_weight):.1f} seed={args.seed}", flush=True)

    accum = max(1, args.accum)
    steps_per_epoch = (len(loaders["train"]) + accum - 1) // accum
    total_steps = steps_per_epoch * (args.warmup + args.cl_epochs)
    warm = min(200, max(1, total_steps // 10))

    def lr_lambda(step):
        if step < warm:
            return step / warm
        return max(0.0, (total_steps - step) / max(1, total_steps - warm))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    def build_bank():
        _p, g, y, c, attrs = predict(model, loaders["train"], device)
        return MemoryBank(g.to(device), attrs, torch.tensor(y)), (g, y, c)

    import copy

    trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]

    def snap():
        return {n: p.detach().cpu().clone() for n, p in model.named_parameters()
                if p.requires_grad}

    def load_trainable(state):
        msd = model.state_dict()
        for n in state:
            msd[n] = state[n].to(device)
        model.load_state_dict(msd)

    def val_score():
        pv, _, yv, _, _ = predict(model, loaders["val"], device)
        vthr = best_threshold_macroF1(yv, pv)
        vf1 = macro_f1(yv, (pv >= vthr).astype(int))
        vap = average_precision_score(yv, pv) if len(set(yv)) > 1 else 0.0
        return vf1 + 0.5 * vap

    ckpts = []  # (score, trainable_state)
    for epoch in range(args.warmup + args.cl_epochs):
        cl_on = (epoch >= args.warmup) and (not args.no_cl)
        bank = build_bank()[0] if cl_on else None
        model.train()
        tot, ce_tot, cl_tot = 0, 0.0, 0.0
        opt.zero_grad()
        for bi, b in enumerate(loaders["train"]):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                logit, g = model(b.c_ids.to(device), b.c_mask.to(device),
                                 b.e_ids.to(device), b.e_mask.to(device))
                y = b.y.to(device)
                cw = b.c.to(device) if not args.no_weight else torch.ones_like(b.c).to(device)
                ce = cls_loss(logit, y, cw, args.loss, pos_weight,
                              gamma_neg=args.gamma_neg, gamma_pos=args.gamma_pos)
            cl_val = torch.tensor(0.0, device=device)
            if cl_on:
                cl_val = contrastive_loss(g.float(), b, bank, cw, Kp=args.Kp, Kn=args.Kn,
                                          tau=args.tau, global_neg=args.global_neg)
            loss = (ce + args.lambda_cl * cl_val) / accum
            loss.backward()
            if (bi + 1) % accum == 0:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step(); sched.step(); opt.zero_grad()
            tot += 1; ce_tot += ce.item()
            cl_tot += float(cl_val.detach()) if torch.is_tensor(cl_val) else float(cl_val)
        # 验证集模型选择（§4.1 用 val；按 Macro-F1 选最优 epoch，避免末轮过拟合）
        pv, _, yv, _, _ = predict(model, loaders["val"], device)
        vthr = best_threshold_macroF1(yv, pv)
        vf1 = macro_f1(yv, (pv >= vthr).astype(int))
        vap = average_precision_score(yv, pv) if len(set(yv)) > 1 else 0.0
        score = vf1 + 0.5 * vap
        print(f"[ep{epoch}] {'CL' if cl_on else 'warmup'} ce={ce_tot/tot:.4f} "
              f"cl={cl_tot/tot:.4f} val_mF1={vf1:.4f} val_ap={vap:.4f}", flush=True)
        # 仅对 CL 阶段（含最后一个 warmup epoch）的检查点入池，避免欠拟合早期权重污染
        if epoch >= max(0, args.warmup - 1):
            ckpts.append((score, snap()))

    # ---- 检查点选择：默认用最优单 val 检查点（保留高上限）；--swa 可选权重平均（降方差但压上限）。
    # 跨种子方差由 5 种子集成 + RKC 检索增强推理消除，效果优于 SWA（见消融 abl_swa）。
    if ckpts and args.swa:
        keys = list(ckpts[0][1].keys())
        swa = {k: sum(st[k] for _, st in ckpts) / len(ckpts) for k in keys}
        load_trainable(swa)
        print(f"[swa] averaged {len(ckpts)} CL-phase ckpts, val_score={val_score():.4f}", flush=True)
    elif ckpts:
        ckpts.sort(key=lambda x: -x[0])
        load_trainable(ckpts[0][1])
        print(f"[select] best single-val checkpoint score={ckpts[0][0]:.4f}", flush=True)

    _, train_pack = build_bank()
    res = evaluate(model, loaders, device, train_pack, tag=args.tag, seed=args.seed)
    print("RESULT", json.dumps(res, ensure_ascii=False), flush=True)
    if args.save_emb:
        # 完整导出三划分的 (g, p_cls, y, c, attr, pair_id)，供离线 ARF/集成/标定迭代（§3.4）。
        ptr, gtr_f, ytr, ctr, attr_tr = predict(model, loaders["train"], device)
        pva, gva, yva, cva, attr_va = predict(model, loaders["val"], device)
        pte, gte, yte, cte, attr_te = predict(model, loaders["test"], device)
        pid = lambda s: [r.get("pair_id", "") for r in splits[s]]
        torch.save({
            "thr": res["thr"], "alpha_rkc": res.get("alpha_rkc", 1.0),
            "train": {"g": gtr_f, "p": ptr, "y": ytr, "c": ctr, "attr": attr_tr, "pair_id": pid("train")},
            "val": {"g": gva, "p": pva, "y": yva, "c": cva, "attr": attr_va, "pair_id": pid("val")},
            "test": {"g": gte, "p": pte, "y": yte, "c": cte, "attr": attr_te, "pair_id": pid("test")},
        }, args.save_emb)
        print(f"[save_emb] -> {args.save_emb}", flush=True)
    if return_model:
        return model, loaders, device, train_pack, res
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="../data/final/dataset.jsonl")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lr_head", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--cl_epochs", type=int, default=6)
    ap.add_argument("--lambda_cl", type=float, default=0.5)  # 调参后的最优 canonical
    ap.add_argument("--pos_weight", type=float, default=-1.0)
    ap.add_argument("--loss", default="asl", choices=["bce", "focal", "asl"])
    ap.add_argument("--gamma_neg", type=float, default=4.0)
    ap.add_argument("--gamma_pos", type=float, default=0.0)
    ap.add_argument("--no_cl", action="store_true")
    ap.add_argument("--swa", action="store_true", help="启用 SWA 权重平均（默认关闭；消融用）")
    ap.add_argument("--no_fusion", action="store_true")
    ap.add_argument("--n_fusion", type=int, default=2)
    ap.add_argument("--fusion_dropout", type=float, default=0.2)
    ap.add_argument("--no_lora", action="store_true")
    ap.add_argument("--no_weight", action="store_true", help="退化为未加权 BCE")
    ap.add_argument("--lora_rank", type=int, default=16)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--tau", type=float, default=0.05)  # 调参后的最优 canonical
    ap.add_argument("--Kp", type=int, default=3)
    ap.add_argument("--Kn", type=int, default=5)
    ap.add_argument("--global_neg", action="store_true", help="全集合随机反标签（消融）")
    ap.add_argument("--backbone", default="bge", choices=["bge", "bert", "roberta"])
    ap.add_argument("--enc_train", default="lora", choices=["lora", "topk", "full"],
                    help="编码器训练范围：lora(默认)/topk(顶部若干层)/full(全参微调)")
    ap.add_argument("--unfreeze_top", type=int, default=0, help="topk 模式下解冻的顶层数")
    ap.add_argument("--no_ret_disc", action="store_true",
                    help="检索头退回 [h_c,h_e]（默认用 4 元组差/积，消融用）")
    ap.add_argument("--xattn_dir", default="both", choices=["both", "c2e", "e2c"])
    ap.add_argument("--indep_proj", action="store_true")
    ap.add_argument("--ffn", default="swiglu", choices=["swiglu", "gelu"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save_emb", default="")
    ap.add_argument("--tag", default="claimarc_full")
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
