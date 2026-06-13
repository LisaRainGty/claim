# 新服务器恢复指南（在当前实验基础上续跑）

> 本地快照已包含：**全部代码**（`src/`）、**数据集**（`data/final/*.jsonl`）、
> **实验产物/检查点**（`data/final/v2/`，73 个 `.pt` + 23 个 `.json`）、
> **模型缓存**（`_server_snapshot/modelscope/`，BGE/RoBERTa/BERT/NLI）、
> **环境锁**（`requirements_lock.txt`）。换服务器后按下列步骤即可无缝续跑。

本地工作区根目录：`/Volumes/My Passport/claimarc`

---

## 1. 配置 SSH 别名（可选，便于 rsync）

把新服务器写入 `~/.ssh/config`（替换 host/port/密码或密钥）：

```
Host claimarc-gpu
    HostName <新服务器IP>
    Port <端口>
    User root
```

> 旧服务器 MOTD 会破坏 rsync 流，新服务器若有横幅，请把 MOTD 限制为交互式 shell
> （在 `~/.bashrc` 顶部加 `case $- in *i*) ;; *) return;; esac` 之前再打印横幅）。

## 2. 上传代码 + 数据 + 检查点

```bash
cd "/Volumes/My Passport/claimarc"
# 代码
rsync -az src/ claimarc-gpu:~/claimarc/src/
# 数据集
rsync -az data/final/dataset*.jsonl claimarc-gpu:~/claimarc/data/final/
# 实验产物与训练好的检查点（续跑/复评的基础）
rsync -az data/final/v2/ claimarc-gpu:~/claimarc/data/final/v2/
```

## 3. 还原模型缓存（免重新下载，约 4.4G）

```bash
rsync -az "_server_snapshot/modelscope/" claimarc-gpu:~/.cache/modelscope/
```

> 包含：`AI-ModelScope/bge-large-zh-v1.5`、`dienstag/chinese-roberta-wwm-ext`、
> `tiansz/bert-base-chinese`、`Fengshenbang/Erlangshen-Roberta-110M-NLI`。
> 若跳过此步，`modelscope` 会在首次用到时自动联网下载（较慢）。

## 4. 重建 Python 环境（Python 3.13）

```bash
conda create -n myconda python=3.13 -y
conda activate myconda
# GPU 版 torch（CUDA 12.8）：
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0
# 其余依赖一次装齐：
pip install -r ~/claimarc/requirements_lock.txt
```

关键包（已验证）：`torch 2.8.0 (cu128)`、`transformers 5.10.2`、`peft 0.19.1`、
`sentence-transformers 5.5.1`、`scikit-learn 1.9.0`、`scipy 1.17.1`、`modelscope 1.37.1`、`numpy 2.1.2`。

## 5. 环境变量

```bash
export PYTHONPATH=~/claimarc/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# LLM 类基线需要（当前缺失，补跑 §4.2 C 类基线时设置）：
export MATPOOL_API_KEY=<你的key>
export MATPOOL_BASE_URL=https://token.matpool.com/v1
```

## 6. 验证环境就绪

```bash
cd ~/claimarc/src && export PYTHONPATH=~/claimarc/src
python -c "import torch,transformers,peft,sentence_transformers,sklearn; print('ok', torch.cuda.is_available())"
python -c "import models.cv_eval, models.fusion_eval, models.train; print('imports ok')"
```

---

## 7. 续跑各实验（命令速查）

所有训练脚本**可断点续跑**（`os.path.exists` 跳过已完成的 `.pt`）。

```bash
cd ~/claimarc/src && export PYTHONPATH=~/claimarc/src

# (A) 锁定的最优配置 = BGE + LoRA(48) + 双流 + RACL，canonical 单次训练：
python -m models.train --dataset ../data/final/dataset_verify_faithful.jsonl \
  --seed 0 --tag mymodel --warmup 3 --cl_epochs 6 --tau 0.07 --lambda_cl 0.5 \
  --loss asl --gamma_neg 4 --fusion_dropout 0.2 --lora_rank 48 --enc_train lora \
  --save_emb ../data/final/v2/mymodel_s0.pt

# (B) 架构/消融扫描编排（含 lora32/48/64、骨干对比、消融）：
python -m models.run_arch --seeds 0 1 2 --configs lora48 abl_nocl abl_gneg

# (C) 主对比 + 配对 bootstrap 显著性（固定划分，5 种子）：
python -m models.fusion_eval --dataset ../data/final/dataset_verify_faithful.jsonl \
  --cm $(ls ../data/final/v2/arch_lora48_s*.pt) --boundary \
  --baseline "roberta_cls=$(ls ../data/final/v2/roberta_cls_s*.pt|tr '\n' ','|sed 's/,$//');bge_lr=../data/final/v2/bge_lr_s0.pt" \
  --out ../data/final/v2/cmp_main.json

# (D) 严格评测：分组 5 折交叉验证（n=1694，最可靠）：
python -m models.cv_eval --dataset ../data/final/dataset_verify_faithful.jsonl \
  --folds 5 --cm_seeds 0 1 --baselines roberta_cls bge_lr bert_cls \
  --out ../data/final/v2/cv.json

# (E) 跨域 RQ3 / 补充基线：
python -m models.crossdomain_v2 --dataset ../data/final/dataset_verify_faithful.jsonl \
  --holdouts apparel_and_underwear baby_kids_and_pets --seeds 0 1 2 --out ../data/final/v2/xdom.json
python -m models.baselines_extra --kind bge_lr --seed 0 --save_pred ../data/final/v2/bge_lr_s0.pt
```

> ⚠️ 已知问题：`crossdomain_v2`/`cv_eval` 循环内显存累积，最大品类上可能 OOM；
> 已在 `cv_eval` 加 `gc.collect()+empty_cache()`；若仍 OOM，重跑即可（已完成折会跳过）。

---

## 8. 当前结论速记（详见 `docs/Experiment_Results_v2.md`）

- 架构已穷尽并锁定：**BGE + LoRA(48) + 双流 + RACL** 最优；全量微调/RoBERTa-BERT 骨干/更强对比均更差。
- 严格 CV（n=1694）下 CLAIMARC **未稳健显著优于基线**；冻结 BGE+LR 最稳健。
- 待办：① 提供 `MATPOOL_API_KEY` 补 LLM 类基线；② 选定贡献叙事/数据侧改进方向。
