#!/usr/bin/env bash
# Reproduce the full experiment pipeline from the raw MovieLens-Small CSVs.
# Usage: bash scripts/run_all.sh   (from the repository root)
# Device is auto-detected (CUDA -> MPS -> CPU); override with SEQREC_DEVICE=cpu.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src

python scripts/explore_data.py
python scripts/run_baseline.py

# Four course-scope models. Sequence models stop early on validation NDCG@10
# (patience 5); the MLP plateaus for its first nine epochs, so it is trained
# for all 30 epochs and the best validation checkpoint is kept.
python scripts/run_models.py --models MLP --epochs 30 --patience 30
python scripts/run_models.py --models CNN1D,LSTM,SASRec --epochs 30 --patience 5

# Sequence GAN (1,500 steps, 5 critic updates per generator step, 2,000 sequences)
python scripts/run_gan.py --steps 1500 --n-synth 2000 --lr 3e-4 --d-steps 5

# Side-information fusion on the best sequential backbone (LSTM)
python scripts/run_models.py --models FusionLSTM --epochs 30 --patience 5

# GAN augmentation and unigram-random control, 1,000 synthetic sequences each
python scripts/run_gan_augmentation.py --base-model LSTM --mode both --n-synth 1000 --epochs 30

# Two-stage training: fine-tune both augmented checkpoints on real data only
python scripts/finetune_checkpoint.py --base-model LSTM --init LSTM+GAN --tag LSTM+GAN+FT --epochs 10 --lr 3e-4
python scripts/finetune_checkpoint.py --base-model LSTM --init LSTM+Rand --tag LSTM+Rand+FT --epochs 10 --lr 3e-4

# Metrics, slices, paired bootstrap, full-catalogue check and figures
python scripts/analyze_results.py --reference MLP
python scripts/extra_stats.py
python scripts/full_catalog_eval.py
python scripts/gan_equal_count.py
python scripts/make_result_figures.py
python scripts/make_architecture.py

# Execute the end-to-end notebook (short demo run + full result tables)
python scripts/build_notebook.py

echo "All experiments finished."
