"""Held-out test scores for the dashboard's evaluation page.

evaluation/r8_scores.csv is the per-clip output of the R8 training run
(kaggle_pipeline/out/r8/scores.csv): every validation and test clip scored by
both the new crowd model ("new") and the old v3 model ("v3").  The dashboard
turns it into a confusion matrix, ROC curve and per-dataset breakdown at any
threshold.

Clip thumbnails come from the indexing step's thumbs.zip, which is too large
for git: set SAFESPACE_EVAL_THUMBS to its path, or keep it at
kaggle_pipeline/out/index/thumbs.zip.
"""

from __future__ import annotations

import csv
import os
import re
import threading
import zipfile
from functools import lru_cache
from typing import Any, Dict, List, Optional

SCORES_CSV = os.path.join("evaluation", "r8_scores.csv")
THUMBS_ENV = "SAFESPACE_EVAL_THUMBS"
THUMBS_DEFAULT = os.path.join("kaggle_pipeline", "out", "index", "thumbs.zip")

# Dashboard model id -> column in the CSV.
MODEL_COLUMN = {"v3": "v3", "crowd": "new", "crowd_relaxed": "new"}

SETS = {
    "val": "Validation: used to pick the best epoch and the threshold",
    "test": "Test: never used for any choice; the headline numbers",
    "test_unseen_source": "Unseen datasets (Bus Violence, Violent Flows): never seen in training at all",
    "test_scvd_only": "Test clips from SCVD only (the old model's training source)",
}
BINS = {
    "S": "Sparse (up to 4 people)",
    "M": "Medium (5 to 15 people)",
    "C": "Crowded (16 to 40 people)",
    "D": "Dense (over 40 people)",
}

_CLIP_ID = re.compile(r"^[A-Za-z0-9_.\-]{1,120}$")
_zip_lock = threading.Lock()


@lru_cache(maxsize=1)
def _rows() -> List[Dict[str, str]]:
    with open(SCORES_CSV, newline="") as f:
        return list(csv.DictReader(f))


def available() -> bool:
    return os.path.isfile(SCORES_CSV)


def evaluation_data(model_id: str) -> Optional[Dict[str, Any]]:
    """None when there are no held-out scores for this model."""
    column = MODEL_COLUMN.get(model_id)
    if column is None or not available():
        return None
    rows = [
        [r["set"], r["clip_id"], 1 if r["label"] == "dangerous" else 0, r["bin"], r["source"], float(r["p"])]
        for r in _rows()
        if r["model"] == column
    ]
    return {
        "model_id": model_id,
        "training_run": "R8",
        "columns": ["set", "clip_id", "label", "bin", "source", "p"],
        "rows": rows,
        "sets": [{"id": k, "label": v} for k, v in SETS.items() if any(r[0] == k for r in rows)],
        "bins": BINS,
        "thumbnails": _thumbs_path() is not None,
    }


def _thumbs_path() -> Optional[str]:
    path = os.environ.get(THUMBS_ENV) or THUMBS_DEFAULT
    return path if os.path.isfile(path) else None


@lru_cache(maxsize=1)
def _zip(path: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(path)


@lru_cache(maxsize=1)
def _known_ids() -> frozenset:
    return frozenset(r["clip_id"] for r in _rows())


def thumbnail(clip_id: str) -> Optional[bytes]:
    """JPEG still of an evaluated clip, or None."""
    path = _thumbs_path()
    if path is None or not _CLIP_ID.match(clip_id) or clip_id not in _known_ids():
        return None
    with _zip_lock:  # ZipFile reads are not thread-safe
        try:
            return _zip(path).read(f"{clip_id}.jpg")
        except KeyError:
            return None
