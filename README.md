# MovieLens Sequential Recommendation

Course final project for Deep Learning, Software Engineering class 2. The task is to predict the next movie a user will rate and return a Top-10 list from the user's rating history. Four PyTorch models are compared under one protocol, followed by two extensions: side-information fusion and GAN-based synthetic sequence augmentation.

All models use the same temporal leave-one-out split and the same 1-positive/99-negative candidate lists. Every test number is reported once, from the checkpoint with the best validation NDCG@10.

## Results

Test set: 610 users, one held-out last rating per user, 100 candidates per user. AUC is macro-averaged over users. MAP@10 and NDCG@10 average the per-user values.

| Model | Params | Val NDCG@10 | Test AUC | MAP@10 | NDCG@10 | HR@10 |
|---|---:|---:|---:|---:|---:|---:|
| MostPop | - | - | 0.8317 | 0.2690 | 0.3483 | 0.6066 |
| MLP | 347,329 | 0.4577 | 0.8867 | 0.3842 | 0.4652 | 0.7246 |
| 1D-CNN | 651,832 | 0.4703 | 0.8867 | 0.3734 | 0.4567 | 0.7246 |
| LSTM | 662,104 | 0.5239 | 0.8951 | 0.4129 | 0.4974 | 0.7656 |
| SASRec-lite | 697,560 | 0.4855 | 0.8907 | 0.3950 | 0.4747 | 0.7279 |
| Fusion-LSTM | 673,368 | 0.5537 | **0.9123** | **0.4384** | **0.5222** | **0.7869** |
| LSTM + GAN pretrain + real fine-tune | 662,104 | 0.5319 | 0.8946 | 0.4214 | 0.5000 | 0.7508 |

The popularity baseline illustrates why ranking metrics matter. Its AUC is 0.8317 because many held-out movies are popular, yet NDCG@10 is only 0.3483. Moving the right movie from rank 3 to rank 1 changes NDCG a lot and leaves AUC unchanged.

Side information gives the clearest gain. Fusion-LSTM improves NDCG@10 by 0.0249 over LSTM (paired bootstrap 95% CI [0.0046, 0.0465], p = 0.018). The gain is concentrated on items with 1-4 training ratings: NDCG@10 rises from 0.131 to 0.174, and AUC from 0.670 to 0.763. Items with no training ratings are still not rescued: both models have NDCG@10 = 0 in that bucket.

The GAN result is smaller and needs a caveat. Mixing 1,000 synthetic sequences into training hurts every ranking metric (LSTM NDCG@10 drops from 0.4974 to 0.4779). Training on synthetic plus real data for 30 epochs and then fine-tuning on real data for 10 epochs recovers the loss and ends slightly above the baseline: validation NDCG@10 0.5319 vs 0.5239, test MAP@10 +0.0086, test NDCG@10 +0.0027. Paired bootstrap confidence intervals cross zero (p = 0.46 for MAP@10, p = 0.79 for NDCG@10), so this is a weak positive signal, not a stable win. A control run with random token sequences at the same count drops to NDCG@10 0.4912, which suggests the small gain is tied to the GAN distribution rather than to adding any synthetic data.

### Full-catalogue check

The main protocol ranks 100 candidates. As a sanity check, every model also ranks all 9,724 movies with items seen in training or validation masked.

| Model | HR@10 | MAP@10 | NDCG@10 | Median rank of target |
|---|---:|---:|---:|---:|
| MLP | 0.0590 | 0.0123 | 0.0228 | 278 |
| 1D-CNN | 0.0426 | 0.0143 | 0.0208 | 300 |
| LSTM | 0.0656 | 0.0187 | 0.0294 | 240 |
| SASRec-lite | 0.0541 | 0.0176 | 0.0260 | 266 |
| Fusion-LSTM | 0.0541 | 0.0147 | 0.0238 | 203 |
| LSTM + GAN pretrain + real fine-tune | **0.0689** | **0.0235** | **0.0338** | 233 |

The ranking changes. Fusion-LSTM has a better median rank than LSTM (203 vs 240) but fewer targets reach the top 10, and the augmented LSTM is best under this setting. The MLP baseline also moves up: its HR@10 of 0.0590 is above 1D-CNN, SASRec and Fusion-LSTM, while its NDCG@10 of 0.0228 shows that its hits sit further down the list. The side-information gain therefore depends on the candidate pool; it helps among short candidate lists with many rare items and is less reliable when all cold items compete at once.

## Models

- **MLP**: 32-d user and item embeddings concatenated into a 64-128-64-1 MLP. No history. Baseline.
- **1D-CNN**: events = 64-d item embedding + 8-d rating embedding. Three Conv1d branches (kernels 2, 3, 5, 32 channels each), masked mean pooling, linear projection to a 64-d user vector.
- **LSTM**: same event embeddings, one 64-d LSTM layer, last valid hidden state, LayerNorm + GELU + dropout.
- **SASRec-lite**: linear projection to 64-d, learned position embedding, two causal self-attention layers (2 heads, FFN 128, pre-LN), last valid position.
- **Fusion-LSTM**: adds 24-d item side features (20 genre flags, log train count, mean rating, rating std, normalized year) through a 24-64-64 MLP to the item embedding, and a rating-weighted history genre profile through a 20-64-64 MLP to the user vector. Both side projections are zero-initialised at the last layer.
- **Sequence GAN**: movies are clustered into 64 K-Means groups on train-only SVD factors plus genre and popularity features. A rating event is a token `cluster * 10 + rating_level` (640 tokens). A noise-conditioned LSTM generator with Gumbel-Softmax outputs competes with a GRU critic (masked mean + last state, spectral norm, BCE loss, 5 critic updates per generator step, 1,500 steps). Output bias is initialised from real token log-frequencies and a 0.5-weighted differentiable marginal term keeps token frequencies stable. Decoded sequences use popularity-weighted sampling inside each cluster.

## Figures

![Test metrics](figures/model_comparison.svg)

The report in `report/` uses four of them (the activity/long-tail plot, the model architecture, training curves and GAN diagnostics) together with five tables. The remaining charts, including the model comparison above, cold-start slices and the GAN augmentation comparison, live in `figures/` as PNG and SVG.

## Repository layout

```
data/raw/                 MovieLens-Small CSVs (ratings, movies, tags)
data/processed/           Generated split, shared candidates and index tables
src/seqrec/
  config.py               Paths, seed, shared constants
  data.py                 Temporal split, candidates, side features
  metrics.py              AUC, MAP@10, NDCG@10, HR@10
  baselines.py            Random and MostPop
  models.py               MLP, 1D-CNN, LSTM, SASRec
  fusion.py               Side-information fusion variants
  gan.py                  Token space, generator, critic, decoding, diagnostics
  trainer.py              Shared training and evaluation loops
scripts/                  Experiment, analysis and figure scripts
notebooks/                Executed end-to-end notebook
results/                  Metrics, logs, bootstrap results, case study CSVs
figures/                  PNG and SVG figures
report/                   Course report (DOCX/PDF), team form and build scripts
```

## Quick start

The raw MovieLens CSVs are not committed here. Download the public MovieLens-Small archive and place its three CSVs in `data/raw/`:

```bash
mkdir -p data/raw
curl -LO https://files.grouplens.org/datasets/movielens/ml-latest-small.zip
unzip -o ml-latest-small.zip -d /tmp/ml-small
cp /tmp/ml-small/ml-latest-small/{ratings,movies,tags}.csv data/raw/
```

Then install and run:

```bash
pip install -r requirements.txt
export PYTHONPATH=src
python scripts/explore_data.py
python scripts/run_baseline.py
bash scripts/run_all.sh
```

The expected files are 100,836 ratings, 610 users and 9,724 rated movies with 3,683 tags. `scripts/explore_data.py` prints these counts together with the split sizes and writes `results/eda_stats.json`.

The full pipeline takes about an hour on an Apple M3 with MPS: four core models (about 10 minutes each, MLP is under a minute), GAN training (about 8 minutes), Fusion-LSTM (about 5 minutes), two augmentation runs (about 6 to 12 minutes each), and short two-stage fine-tuning runs (about 2 minutes each). All seeds are fixed to 42. On MPS a few kernels are non-deterministic, so a fresh run can differ in the third decimal of NDCG@10; the files in `results/` are the reported run.

To inspect the workflow without rerunning everything, open `notebooks/movielens_sequential_recommendation.ipynb`. It loads the data, shows the split and candidate construction, checks the metrics, builds all four models, runs a short training demo, then shows the full experiment tables and figures. Demo artifacts are cleaned up at the end so `results/` keeps only the reported runs.

The written report and team form are in `report/` (DOCX and PDF, Chinese), matching the course submission format.

## Protocol details

1. Sort each user's ratings by timestamp. Ties keep the original CSV row order. Last rating = test, second last = validation, the rest = training.
2. Each user gets 100 candidates for validation and another 100 for test: 1 positive plus 99 negatives sampled without replacement from items the user never rated in train, validation or test. All models share these rows.
3. Item index and user index are 0-based internally; `userId - 1` maps users to 0..609.
4. Training uses Adam (lr 1e-3, weight decay 1e-5), batch 256 (1024 for MLP), 4 negatives per positive, max sequence length 50, and early stopping on validation NDCG@10 with patience 5. The MLP is the one exception: its validation curve sits on a plateau for the first nine epochs, so it is trained for the full 30 epochs and the best validation checkpoint is kept.
5. AUC is the mean of per-user ROC-AUC over the 100 candidates. With one positive per user, if the positive sits at rank r <= 10 then AP = 1/r and NDCG = 1/log2(r+1); otherwise both are 0.

Two data quirks are reported in the paper: 94 of 610 users have their last two ratings in the same second (ties are broken by CSV row order), and these users score higher than the rest (LSTM NDCG@10 0.608 vs 0.477). Results on the 516 tie-free users keep the same model order.

## Notes and limitations

- The 99 negatives are drawn uniformly from all items. Popular positives are therefore easy to rank and the 100-candidate metrics are optimistic compared with full-catalogue ranking.
- Only 610 active users, at least 20 ratings each. Results do not transfer directly to cold users.
- Side features help rare items with a few training ratings, not items with zero ratings. Those need a content-only path with missing-feature handling.
- The GAN has 64 coarse item clusters. It matches rating, genre and popularity marginals well, but adjacent-token conditionals still differ from real sequences. That is the likely reason direct mixing hurts and only two-stage fine-tuning gives a small gain.
- Tags and movie titles are not used in the main models. Text encodings of 1,589 tags or titles are an obvious next step for the cold-start bucket.

## Team

| Role | Name | Student ID |
|---|---|---|
| Leader | 潘佳威 | 121052024042 |
| Member | 吴香炬 | 121052024061 |
| Member | 周志泽 | 121052024055 |
| Member | 刘泽军 | 121052024062 |
| Member | 陈孝游 | 121052024044 |
| Member | 刘广 | 121052024065 |

## Data and license

Code is released under the MIT License. MovieLens-Small is provided by GroupLens (Harper and Konstan, 2015) for research use; see the original dataset page for its terms.
