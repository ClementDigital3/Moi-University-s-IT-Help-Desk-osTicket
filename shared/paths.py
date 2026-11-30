"""Canonical paths and experiment constants. Import these; never hard-code a path."""
import os
from sklearn.model_selection import StratifiedKFold

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))

DATA_RAW = os.path.join(ROOT, "data", "raw")
DATA_PROC = os.path.join(ROOT, "data", "processed")

RESULTS = os.path.join(ROOT, "results")
TABLES = os.path.join(RESULTS, "tables")
FIGURES = os.path.join(RESULTS, "figures")
PREDICTIONS = os.path.join(RESULTS, "predictions")
ARTIFACTS = os.path.join(RESULTS, "artifacts")     # inter-model handoff
CACHE = os.path.join(RESULTS, "cache")             # expensive intermediates

DOCS = os.path.join(ROOT, "docs")

# A sentence-transformer model sitting beside the project is used in place of
# the one in the home directory, and nothing is allowed to reach the network
# to look for it.
#
# This is for the presentation drive, where model-cache/ travels with the code.
# START.sh sets the same variables, but anything run directly -- the seeding
# tool, `make export`, a one-off script -- would otherwise try to download a
# model that is already two directories away, and on a network that lets
# nothing out it does not fail, it hangs. Setting it here means every entry
# point gets it, because everything imports this module.
#
# Set deliberately before the run? Then that wins; this only fills a gap.
MODEL_CACHE = os.path.join(ROOT, "model-cache")
if os.path.isdir(MODEL_CACHE) and "HF_HOME" not in os.environ:
    os.environ["HF_HOME"] = MODEL_CACHE
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# Fixed across every model so that all comparisons are paired and reproducible.
SEED = 42
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def ensure_dirs():
    for d in (TABLES, FIGURES, PREDICTIONS, ARTIFACTS, CACHE, DOCS):
        os.makedirs(d, exist_ok=True)
