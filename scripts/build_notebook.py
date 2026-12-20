"""Build and execute the end-to-end Jupyter notebook.

The notebook demonstrates the complete pipeline on the real data with a short
training run, then loads the full 30-epoch experiment artifacts for reporting.
Run from the repository root:
    python scripts/build_notebook.py
"""

from __future__ import annotations

import os
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "movielens_sequential_recommendation.ipynb"

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

cells = []
cells.append(md("""# MovieLens 评分序列个性化推荐：完整实验 Notebook

**任务**：根据用户历史评分序列预测下一部感兴趣的电影，为每位用户生成 Top-10 列表。  
**协议**：每位用户按时间留一，最后一条为测试、倒数第二条为验证；验证/测试共用每用户 1 正 + 99 负的固定候选集。  
**指标**：AUC、MAP@10、NDCG@10、HR@10。

本 Notebook 依次演示数据加载与探索、划分与候选构造、指标核验、模型构建、短程训练演示，以及完整 30 轮实验（`scripts/run_models.py` 等）的结果汇总。为避免 Notebook 运行过久，演示训练只跑少量轮次并在最后清理；报告中的全部数字来自仓库 `results/` 下的完整实验产物。
"""))

cells.append(code("""import sys, json, time
from pathlib import Path

ROOT = Path.cwd().resolve()
while not (ROOT / "src" / "seqrec").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import torch
from IPython.display import display, Markdown

def show_fig(name, width=640):
    display(Markdown(f'<img src="../figures/{name}" width="{width}">'))

from seqrec import config
from seqrec.data import build_dataset, build_side_features, load_raw
from seqrec.metrics import evaluate_candidates
from seqrec.models import (MLPRecommender, CNN1DRecommender, LSTMRecommender,
                           SASRecRecommender, count_parameters)
from seqrec.trainer import train_mlp, train_sequence_model, get_device

print("repository :", ROOT.name)
print("torch      :", torch.__version__)
print("device     :", get_device())
print("seed       :", config.SEED)"""))

cells.append(md("""## 1. 数据加载与探索性分析

MovieLens-Small 含 `ratings.csv`、`movies.csv`、`tags.csv`。评分共 100,836 条、610 位用户、9,724 部有评分电影，矩阵密度仅 1.70%。物品流行度呈明显长尾：62.5% 的电影评分不足 5 条。"""))

cells.append(code("""ratings, movies, tags = load_raw()
print(f"ratings: {ratings.shape}, movies: {movies.shape}, tags: {tags.shape}")
print(ratings.head(3))

ds = build_dataset()
side = build_side_features(ds)
stats = json.loads((config.RESULTS_DIR / "eda_stats.json").read_text())
print({k: stats[k] for k in ["n_ratings", "n_users", "n_items_rated", "rating_mean",
                             "matrix_density", "ratings_per_item_median",
                             "items_with_lt5_share", "tied_last_two_users"]})
print("split sizes:", ds.split_df["split"].value_counts().to_dict())
print("next-item training samples:", len(ds.sample_target))
print("candidate rows per split:", ds.candidates.groupby("split").size().to_dict())
print("side matrix:", side["side_matrix"].shape, "| genres:", len(side["genre_names"]))

for name in ["eda_activity_longtail.png", "eda_rating_dist.png"]:
    show_fig(name, 620)"""))

cells.append(md("""## 2. 时间留一划分与共享候选集

对每个用户按 `timestamp` 升序排序（同一时间戳保留原始行顺序）。最后一条为测试目标，倒数第二条为验证目标，其余用于训练。MovieLens 的时间戳精度有限，610 位用户中有 94 位的最后两条评分时间戳相同，因此固定使用原始行序打破平局，保证划分可复现。"""))

cells.append(code("""split = ds.split_df
user = 0
cols = ["userId", "movieId", "rating", "timestamp", "split"]
display(split[split["user_idx"] == user].tail(4)[cols])

cand_test = ds.candidates[(ds.candidates["split"] == "test") & (ds.candidates["user_idx"] == user)]
cand_val = ds.candidates[(ds.candidates["split"] == "val") & (ds.candidates["user_idx"] == user)]
train_items = set(ds.train_seq[user].tolist())
print("test candidate size:", len(cand_test), "positives:", int(cand_test.label.sum()))
print("val  candidate size:", len(cand_val), "positives:", int(cand_val.label.sum()))
neg_items = set(cand_test.loc[cand_test.label == 0, "item_idx"].tolist())
print("test negative overlap with train:", len(neg_items & train_items))
print("test positive is user's last train-adjacent item:", int(cand_test.loc[cand_test.label == 1, "item_idx"].iloc[0]) == int(ds.test_target[user]))"""))

cells.append(md("""## 3. 评价指标与口径

- **AUC**：对每个用户的 100 个候选（1 正 + 99 负）计算 ROC-AUC，再对 610 位用户取平均（macro）。同时记录把 61,000 行合并后的 global AUC。
- **MAP@10 / NDCG@10**：按模型打分降序排列候选，取前 10；只有 1 个相关物品时，AP = 1/rank、NDCG = 1/log2(rank+1)（rank ≤ 10）。最后对用户取平均。
- 所有模型共享同一份候选集与负样本，测试指标只在验证集选定最佳轮次后计算一次。"""))

cells.append(code("""from sklearn.metrics import roc_auc_score
from seqrec.baselines import popularity_scores

# sanity check on a tiny toy example
y = np.array([1, 0, 0, 0, 0]); s = np.array([0.9, 0.2, 0.4, 0.1, 0.3])
print("toy AUC:", roc_auc_score(y, s))

test_cand = ds.candidates[ds.candidates["split"] == "test"].reset_index(drop=True)
pop_scores = popularity_scores(ds, test_cand)
m_pop = evaluate_candidates(test_cand, pop_scores)
print("MostPop test:", {k: round(v, 4) for k, v in m_pop.items() if isinstance(v, float)})
display(pd.read_csv(config.RESULTS_DIR / "baseline_metrics.csv")[["model", "split", "auc", "map@10", "ndcg@10", "hr@10"]])"""))

cells.append(md("""## 4. 模型构建

实现四种课程范围内的模型（详见 `src/seqrec/models.py`）：

1. **MLP**：用户/电影 ID 嵌入拼接后接 2 层感知机，非序列基线。
2. **1D-CNN**：对最近 50 条（电影嵌入 + 评分嵌入）做 k=2,3,5 多尺度一维卷积，掩码均值池化得到用户向量。
3. **LSTM**：同输入经 LSTM 编码，取最后一个有效隐状态。
4. **SASRec-lite**：位置嵌入 + 2 层因果自注意力（2 头）+ 前馈网络，取最后有效位置。

四个模型共享物品嵌入表作为输出层，以点积给候选电影打分；训练目标为 1 正 + 4 负的二元交叉熵。侧信息融合（`src/seqrec/fusion.py`）与 GAN 序列增强（`src/seqrec/gan.py`）在完整实验中评估。"""))

cells.append(code("""for name, model in [
    ("MLP", MLPRecommender(ds.n_users, ds.n_items)),
    ("CNN1D", CNN1DRecommender(ds.n_items)),
    ("LSTM", LSTMRecommender(ds.n_items)),
    ("SASRec", SASRecRecommender(ds.n_items)),
]:
    print(f"{name:8s} params = {count_parameters(model):,}")

show_fig("architecture.png", 720)"""))

cells.append(md("""## 5. 训练与评估演示（短程）

下面用与正式实验完全相同的训练函数做一次短程演示（轮数减少，只为展示训练循环、验证选模与测试评估链路）。正式实验训练 30 轮：序列模型按验证集 NDCG@10 早停（patience=5），MLP 的验证曲线前 9 轮处于平台，固定训练 30 轮取验证最优。结果见第 6 节与 `results/model_comparison.csv`。"""))

cells.append(code("""t0 = time.time()
demo = {}
demo["MLP"] = train_mlp(ds, epochs=5, patience=3, tag="notebook_demo_MLP", verbose=False)
for name, ep in [("CNN1D", 2), ("LSTM", 3), ("SASRec", 2)]:
    demo[name] = train_sequence_model(name, ds, epochs=ep, patience=2,
                                      tag=f"notebook_demo_{name}", verbose=False)
rows = [{"model": k, "epochs": v["epochs_run"], "best_epoch": v["best_epoch"],
         "val_auc": round(v["val"]["auc"], 4), "test_auc": round(v["test"]["auc"], 4),
         "test_map@10": round(v["test"]["map@10"], 4),
         "test_ndcg@10": round(v["test"]["ndcg@10"], 4)} for k, v in demo.items()]
display(pd.DataFrame(rows))
print("demo elapsed: %.1fs" % (time.time() - t0))"""))

cells.append(code("""# Remove short-demo artifacts so results/ only contains the full experiments.
for p in (config.RESULTS_DIR / "logs").glob("notebook_demo_*"):
    p.unlink()
for p in (config.RESULTS_DIR / "models").glob("notebook_demo_*"):
    p.unlink()
for p in (config.RESULTS_DIR / "per_user").glob("notebook_demo_*"):
    p.unlink()
for p in (config.RESULTS_DIR / "scores").glob("notebook_demo_*"):
    p.unlink()
for p in config.RESULTS_DIR.glob("metrics_notebook_demo_*.json"):
    p.unlink()
print("demo artifacts cleaned")"""))

cells.append(md("""## 6. 完整实验结果汇总

以下内容读取自 `results/` 下的完整实验产物：主对比、侧信息融合与冷启动分桶、配对 bootstrap、GAN 质量与增强效果。"""))

cells.append(code("""summary = pd.read_csv(config.RESULTS_DIR / "analysis_summary.csv")
display(summary)

for name in ["model_comparison.png", "training_curves.png"]:
    if (ROOT / "figures" / name).exists():
        show_fig(name, 660)"""))

cells.append(code("""slices = pd.read_csv(config.RESULTS_DIR / "slice_metrics.csv")
display(slices[slices["bucket"].isin(["0", "1-4", "5-19", "20+", "all"])])
if (ROOT / "figures" / "cold_start_slice.png").exists():
    show_fig("cold_start_slice.png", 600)

boot = json.loads((config.RESULTS_DIR / "bootstrap.json").read_text())
print(json.dumps(boot, indent=2)[:1500])"""))

cells.append(code("""gan = json.loads((config.RESULTS_DIR / "gan_summary.json").read_text())
print({k: v for k, v in gan.items() if isinstance(v, (int, float, list)) and not isinstance(v, bool)})
for name in ["gan_training.png", "gan_distributions.png", "gan_augmentation.png"]:
    if (ROOT / "figures" / name).exists():
        show_fig(name, 660)
aug = config.RESULTS_DIR / "gan_aug_LSTM.csv"
if aug.exists():
    display(pd.read_csv(aug))
for tag in ["LSTM+GAN+FT", "LSTM+Rand+FT"]:
    p = config.RESULTS_DIR / f"metrics_{tag}.json"
    if p.exists():
        m = json.loads(p.read_text())
        print(tag, {k: round(m["test"][k], 4) for k in ["auc", "map@10", "ndcg@10", "hr@10"]})"""))

cells.append(md("""## 7. 复现方式

完整流水线可一步运行（设备自动选择 CUDA / MPS / CPU，可用 `SEQREC_DEVICE=cpu` 强制 CPU）：

```bash
pip install -r requirements.txt
bash scripts/run_all.sh
```

`scripts/run_all.sh` 依次执行以下步骤，也可单独运行：

```bash
export PYTHONPATH=src
python scripts/explore_data.py
python scripts/run_baseline.py
python scripts/run_models.py --models MLP --epochs 30 --patience 30
python scripts/run_models.py --models CNN1D,LSTM,SASRec --epochs 30 --patience 5
python scripts/run_gan.py --steps 1500 --n-synth 2000 --lr 3e-4 --d-steps 5
python scripts/run_models.py --models FusionLSTM --epochs 30 --patience 5
python scripts/run_gan_augmentation.py --base-model LSTM --mode both --n-synth 1000 --epochs 30
python scripts/finetune_checkpoint.py --base-model LSTM --init LSTM+GAN --tag LSTM+GAN+FT --epochs 10 --lr 3e-4
python scripts/finetune_checkpoint.py --base-model LSTM --init LSTM+Rand --tag LSTM+Rand+FT --epochs 10 --lr 3e-4
python scripts/analyze_results.py --reference MLP
python scripts/extra_stats.py
python scripts/full_catalog_eval.py
python scripts/gan_equal_count.py
python scripts/make_result_figures.py
python scripts/make_architecture.py
```

完整设置、结果表与误差分析见 `report/` 中的课程报告。"""))

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["language_info"] = {"name": "python"}
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, OUT)
print("written", OUT)

if os.environ.get("EXECUTE_NOTEBOOK", "1") == "1":
    client = NotebookClient(nb, timeout=1800, kernel_name="python3",
                            resources={"metadata": {"path": str(ROOT)}})
    client.execute()
    nbf.write(nb, OUT)
    print("executed", OUT)
