"""The models the operator can choose between, all loaded once at startup.

One of them is "active": live cameras are scored with it.  Uploads and
calibration runs name a model explicitly (default: the active one).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from inference_core import MODEL_ENV, load_model

log = logging.getLogger("safespace.models")

# (id, label shown in the dashboard, weights file[, threshold overrides])
MODEL_CHOICES: List[Tuple] = [
    ("v3", "Current model (v3)", "safespace_bullying_model_v3_weaponized.pth"),
    ("crowd", "New crowd model", "safespace_crowd_r3d_20261128.pth"),
    # Same weights; a window may open an alert when 25% of its frames are well framed.
    (
        "crowd_relaxed",
        "New crowd model + relaxed framing",
        "safespace_crowd_r3d_20261128.pth",
        {"suitable_fraction": 0.25},
    ),
]

# Active at startup when SAFESPACE_MODEL does not say otherwise.
DEFAULT_MODEL_ID = "crowd_relaxed"


@dataclass(frozen=True)
class ModelEntry:
    id: str
    label: str
    model: Any
    info: Dict[str, Any]

    @property
    def version(self) -> str:
        return self.info["version"]

    @property
    def thresholds(self) -> Dict[str, Any]:
        return self.info["thresholds"]


class ModelRegistry:
    def __init__(
        self,
        device: Any = None,
        choices: Optional[List[Tuple]] = None,
        loader: Callable = load_model,
    ):
        self.choices = list(MODEL_CHOICES if choices is None else choices)
        self.entries: Dict[str, ModelEntry] = {}
        env = os.environ.get(MODEL_ENV, "").strip()
        default_id: Optional[str] = None

        loaded: Dict[str, Tuple[Any, Dict[str, Any]]] = {}  # choices may share weights
        for model_id, label, path, *extra in self.choices:
            if not os.path.isfile(path):
                log.warning("Model '%s' unavailable: %s not found.", model_id, path)
                continue
            if path not in loaded:
                loaded[path] = loader(path, device=device)
            model, info = loaded[path]
            if extra:
                # The version is stamped on alerts, so it must say a rule differs.
                info = {
                    **info,
                    "version": f"{info['version']}+{model_id}",
                    "thresholds": {**info["thresholds"], **extra[0]},
                }
            self.entries[model_id] = ModelEntry(model_id, label, model, info)
            if default_id is None and env and os.path.abspath(env) == os.path.abspath(path):
                default_id = model_id

        # SAFESPACE_MODEL pointing at some other file, or neither listed file
        # present: keep the old single-model behaviour as an extra choice.
        if (env and default_id is None) or not self.entries:
            model, info = loader(env or None, device=device)
            self.choices.append(("custom", info["name"], info["path"]))
            self.entries["custom"] = ModelEntry("custom", info["name"], model, info)
            default_id = "custom"

        if default_id is None and DEFAULT_MODEL_ID in self.entries:
            default_id = DEFAULT_MODEL_ID
        self.active_id: str = default_id or next(iter(self.entries))

    @property
    def active(self) -> ModelEntry:
        return self.entries[self.active_id]

    def get(self, model_id: Optional[str] = None) -> ModelEntry:
        """Raises KeyError for an unknown or unavailable model."""
        return self.entries[model_id] if model_id else self.active

    def set_active(self, model_id: str) -> ModelEntry:
        entry = self.entries[model_id]
        self.active_id = model_id
        return entry

    def describe(self) -> Dict[str, Any]:
        out = []
        for model_id, label, path, *_ in self.choices:
            e = self.entries.get(model_id)
            item: Dict[str, Any] = {"id": model_id, "label": label, "available": e is not None}
            if e is None:
                item["file"] = os.path.basename(path)
            else:
                t = e.thresholds
                item.update(
                    version=e.version,
                    alert_threshold=t["alert_threshold"],
                    spike_threshold=t["spike_threshold"],
                    history_len=t["score_history_len"],
                    suitable_fraction=t.get("suitable_fraction", 0.5),
                )
            out.append(item)
        return {"active": self.active_id, "models": out}
