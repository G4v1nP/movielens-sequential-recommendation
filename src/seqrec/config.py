"""Central configuration: paths, seeds and shared hyper-parameters."""

from pathlib import Path

# Repository root: .../movielens-sequential-recommendation
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
LOG_DIR = RESULTS_DIR / "logs"
MODEL_DIR = RESULTS_DIR / "models"
FIG_DIR = ROOT / "figures"
REPORT_DIR = ROOT / "report"

for _d in (PROCESSED_DIR, RESULTS_DIR, LOG_DIR, MODEL_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Reproducibility
SEED = 42

# Evaluation protocol: one positive plus 99 sampled negatives per user
N_NEG_EVAL = 99
CANDIDATE_SIZE = N_NEG_EVAL + 1

# Sequence modelling
MAX_SEQ_LEN = 50
N_NEG_TRAIN = 4          # negatives per positive during training
RATING_LEVELS = 10       # ratings 0.5, 1.0, ..., 5.0
