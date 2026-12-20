#!/usr/bin/env bash
# Reproduce the full experiment pipeline from the raw MovieLens-Small CSVs.
# Usage: bash scripts/run_all.sh   (from the repository root)
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src

python scripts/explore_data.py
python scripts/run_baseline.py

# Four course-scope models (30 epochs, early stopping on validation NDCG@10)
python scripts/run_models.py --models MLP,CNN1D,LSTM,SASRec --epochs 30 --patience 5

# Sequence GAN (1500 steps, 5 critic updates per generator step)
python scripts/run_gan.py --steps 1500 --n-synth 2000 --lr 3e-4 --d-steps 5 --device mps

# Side-information fusion on the best sequential backbone (LSTM)
python scripts/run_models.py --models FusionLSTM --epochs 30 --patience 5

# GAN augmentation and unigram-random control on the same backbone
python scripts/run_gan_augmentation.py --base-model LSTM --mode both --n-synth 2000 --epochs 30

# Metrics, slices, paired bootstrap and figures
python scripts/analyze_results.py --reference MLP
python scripts/make_result_figures.py
python scripts/make_architecture.py

# Execute the end-to-end notebook (short demo run + full result tables)
python scripts/build_notebook.py

echo "All experiments finished."
