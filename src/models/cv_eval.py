"""分组 K 折交叉验证主对比（提升统计功效）。

固定划分 n_test=337 域内噪声受限，强方法统计打平。本脚本按 room_id 分组做
StratifiedGroupKFold(5)，每个样本恰被预测一次 → 汇集 OOF 预测 n≈1694，
CI 收窄 ~2.2×，更可能让 CLAIMARC 在主指标(Macro-F1/wF1/AUPRC)上达到显著。

每折：test=该折；从其余折按 room 切 val（阈值/标定/模型选择）；其余为 train。
- CLAIMARC：n_seeds 个 lora48 canonical → blend2(2特征检索融合)+Platt（与主方法一致）。
- 基线：roberta_cls / bert_cls / bge_lr（最强三个对手），同 val 选阈值。
汇集 OOF → 指标 + 配对 bootstrap。

用法：python -m models.cv_eval --dataset ../data/final/dataset_verify_faithful.jsonl \
        --folds 5 --cm_seeds 0 1 2 --out ../data/final/v2/cv.json
"""
from __future__ import annotations

import argparse
import json
import os
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold

from models.data import load_split
from models.train import train
from models import baselines_ft, baselines_extra
from models.fusion_eval import (load_bundles, build_split_features, fit_blend2,
                                apply_blend2, fit_platt, apply_platt, best_thr,
                                metric_row, paired_bootstrap, macro)

CANON = dict(no_cl=False, no_fusion=False, n_fusion=2, fusion_dropout=0.2, no_lora=False,
             no_weight=False, lora_rank=16, heads=8, tau=0.07, lambda_cl=0.5, Kp=3, Kn=5,
             global_neg=False, backbone="bge", xattn_dir="both", indep_proj=False,
             ffn="swiglu", swa=False, loss="asl", gamma_neg=4.0, gamma_pos=0.0,
             enc_train="lora", unfreeze_top=0, no_ret_disc=False,
             bs=1, accum=32, lr=2e-5, lr_head=1e-4, warmup=3, cl_epochs=6, pos_weight=-1.0)


def _load_ckpt(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _ckpt_sizes(path, keys):
    d = _load_ckpt(path)
    return {k: len(d[k]["y"]) for k in keys}


def _ckpt_ok(path, splits, keys=("train", "val", "test")):
    """折内划分变化时旧 checkpoint 会导致 shape mismatch，需重训。"""
    if not os.path.exists(path):
        return False
    try:
        got = _ckpt_sizes(path, keys)
    except (KeyError, TypeError) as e:
        print(f"[cv] invalid checkpoint {path}: {e}", flush=True)
        return False
    for k in keys:
        exp = len(splits[k])
        if got[k] != exp:
            print(f"[cv] stale {path}: {k} {got[k]} != {exp}", flush=True)
            return False
    return True


def make_folds(recs, n_folds, seed=0):
    y = np.array([int(r["y"]) for r in recs])
    g = np.array([r.get("room_id", r.get("product_id", i)) for i, r in enumerate(recs)])
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(sgkf.split(np.zeros(len(recs)), y, g)), y, g


def val_carve(train_idx, recs, g, frac=0.15, seed=0):
    """从 train 折按 room 切出 val（无泄漏）。"""
    rng = np.random.RandomState(seed)
    rooms = list({g[i] for i in train_idx}); rng.shuffle(rooms)
    nval = max(1, int(len(rooms) * frac))
    val_rooms = set(rooms[:nval])
    val = [i for i in train_idx if g[i] in val_rooms]
    tr = [i for i in train_idx if g[i] not in val_rooms]
    return tr, val


def claimarc_fold(splits, seeds, tmpdir, fold):
    """训练 n 种子 lora48 → blend2+Platt，返回 (val_prob, test_prob, val_thr 用 fold-val)。"""
    import gc
    paths = []
    for s in seeds:
        out = f"{tmpdir}/cv_cm_f{fold}_s{s}.pt"
        if not _ckpt_ok(out, splits):
            if os.path.exists(out):
                os.remove(out)
            args = SimpleNamespace(seed=s, tag=f"cv_f{fold}", dataset="", save_emb=out, **CANON)
            train(args, splits=splits, return_model=False)
            gc.collect(); torch.cuda.empty_cache()
        paths.append(out)
    bundles = load_bundles(paths)
    Xv, pcls_v, yv, cv, _ = build_split_features(bundles, "val")
    Xt, pcls_t, yt, ct, _ = build_split_features(bundles, "test")
    pknn_v, pknn_t = Xv[:, 1], Xt[:, 1]
    b2 = fit_blend2(pcls_v, pknn_v, yv, cv)
    bv, bt = apply_blend2(b2, pcls_v, pknn_v), apply_blend2(b2, pcls_t, pknn_t)
    platt = fit_platt(bv, yv, cv)
    return apply_platt(platt, bv), apply_platt(platt, bt), yv, yt, ct


def baseline_fold(kind, splits, seed, tmpdir, fold):
    out = f"{tmpdir}/cv_{kind}_f{fold}.pt"
    bkeys = ("val", "test")
    if not _ckpt_ok(out, splits, keys=bkeys):
        if os.path.exists(out):
            os.remove(out)
        if kind in ("bge_lr",):
            a = SimpleNamespace(dataset="", kind=kind, seed=seed, save_pred=out)
            _run_extra(a, splits, out)
        else:
            a = SimpleNamespace(dataset="", kind=kind, seed=seed, save_pred=out,
                                bs=16, lr=2e-5, epochs=4, loss="asl", gamma_neg=4.0)
            baselines_ft.run(a, splits=splits)
    d = _load_ckpt(out)
    return d["val"]["p"], d["val"]["y"], d["test"]["p"], d["test"]["y"], d["test"]["c"]


def _run_extra(args, splits, out):
    """bge_lr：复用 baselines_extra 的编码+LR，但喂自定义 splits。"""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    device = "cuda" if torch.cuda.is_available() else "cpu"
    feats = {s: baselines_extra.encode(splits[s], device) for s in ("train", "val", "test")}
    Y = {s: np.array([int(r.get("y", 0)) for r in splits[s]]) for s in splits}
    C = {s: np.array([float(r.get("c", 0.05)) for r in splits[s]]) for s in splits}
    ct, et = feats["train"]
    Xtr = np.concatenate([ct, et, ct - et, ct * et], 1)
    clf = LogisticRegression(C=1.0, max_iter=3000)
    clf.fit(Xtr, Y["train"], sample_weight=np.clip(C["train"], 0.05, None))
    pr = {}
    for s in ("val", "test"):
        cs, es = feats[s]
        pr[s] = clf.predict_proba(np.concatenate([cs, es, cs - es, cs * es], 1))[:, 1]
    torch.save({"val": {"p": pr["val"], "y": Y["val"]},
                "test": {"p": pr["test"], "y": Y["test"], "c": C["test"]}}, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="../data/final/dataset_verify_faithful.jsonl")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--cm_seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--baselines", nargs="+",
                    default=["roberta_cls", "bert_cls", "bge_lr", "esim"])
    ap.add_argument("--tmpdir", default="../data/final/v2/cv_tmp")
    ap.add_argument("--out", default="../data/final/v2/cv.json")
    args = ap.parse_args()
    os.makedirs(args.tmpdir, exist_ok=True)

    full = load_split(args.dataset)
    recs = full["train"] + full["val"] + full["test"]
    folds, y_all, g_all = make_folds(recs, args.folds)

    methods = ["CLAIMARC_v2"] + args.baselines
    oof = {m: {"p": np.full(len(recs), np.nan), "yhat": np.full(len(recs), np.nan)} for m in methods}
    y_oof = np.array([int(r["y"]) for r in recs], float)
    c_oof = np.array([float(r.get("c", 0.05)) for r in recs], float)

    for fi, (tr_full, te_idx) in enumerate(folds):
        tr_idx, va_idx = val_carve(tr_full, recs, g_all, seed=fi)
        splits = {"train": [recs[i] for i in tr_idx],
                  "val": [recs[i] for i in va_idx],
                  "test": [recs[i] for i in te_idx]}
        print(f"\n==== FOLD {fi}: train={len(tr_idx)} val={len(va_idx)} test={len(te_idx)} "
              f"test_pos={int(y_all[te_idx].sum())} ====", flush=True)

        pv, pt, yv, yt, ct = claimarc_fold(splits, args.cm_seeds, args.tmpdir, fi)
        thr = best_thr(yv, pv)
        oof["CLAIMARC_v2"]["p"][te_idx] = pt
        oof["CLAIMARC_v2"]["yhat"][te_idx] = (pt >= thr).astype(int)

        import gc
        for kind in args.baselines:
            bpv, byv, bpt, byt, bct = baseline_fold(kind, splits, 0, args.tmpdir, fi)
            bthr = best_thr(byv, bpv)
            oof[kind]["p"][te_idx] = bpt
            oof[kind]["yhat"][te_idx] = (bpt >= bthr).astype(int)
            gc.collect(); torch.cuda.empty_cache()
        # 每折落盘进度
        json.dump({"fold_done": fi}, open(args.out + ".progress", "w"))

    # === 汇集 OOF 指标 + 配对 bootstrap ===
    from sklearn.metrics import average_precision_score, roc_auc_score
    rows = {}
    for m in methods:
        p = oof[m]["p"]; yhat = oof[m]["yhat"]
        ok = ~np.isnan(p)
        rows[m] = {
            "auprc": round(float(average_precision_score(y_oof[ok], p[ok])), 4),
            "auroc": round(float(roc_auc_score(y_oof[ok], p[ok])), 4),
            "macro_f1": round(macro(y_oof[ok], yhat[ok]), 4),
            "wF1": round(macro(y_oof[ok], yhat[ok], w=np.clip(c_oof[ok], 0.05, None)), 4),
            "n": int(ok.sum()),
        }
        print(f"  {m:16s} AP={rows[m]['auprc']} AUROC={rows[m]['auroc']} "
              f"mF1={rows[m]['macro_f1']} wF1={rows[m]['wF1']} n={rows[m]['n']}", flush=True)

    sig = {}
    pa = oof["CLAIMARC_v2"]["p"]
    print("=== Paired bootstrap on pooled OOF (CLAIMARC_v2 vs baseline) ===", flush=True)
    for m in args.baselines:
        pb = oof[m]["p"]
        ok = (~np.isnan(pa)) & (~np.isnan(pb))
        s = paired_bootstrap(y_oof[ok], pa[ok], pb[ok], c_oof[ok])
        sig[m] = s
        print(f"  vs {m:14s} dAP={s['dAP']['mean_delta']:+.4f}(p={s['dAP']['p_a_gt_b']}) "
              f"dAUROC={s['dAUROC']['mean_delta']:+.4f}(p={s['dAUROC']['p_a_gt_b']}) "
              f"dMacroF1={s['dMacroF1']['mean_delta']:+.4f}(p={s['dMacroF1']['p_a_gt_b']})", flush=True)

    json.dump({"folds": args.folds, "cm_seeds": args.cm_seeds, "rows": rows, "significance": sig},
              open(args.out, "w"), ensure_ascii=False, indent=2)
    print(f"[cv] -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
