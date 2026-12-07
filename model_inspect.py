"""Looking inside the model for one window of 16 frames.

Three tools, all run on the exact frames the model scored:

Grad-CAM (Selvaraju et al. 2017)
    Take a layer's feature maps A_k (k = channel).  Compute how much the
    "dangerous minus normal" logit would change if each map got stronger
    (its gradient), average that over time and space to get one weight per
    channel, and add the maps up with those weights.  Positive parts are
    places whose features pushed the score towards "dangerous"; the negative
    parts, flipped, pushed it towards "normal".  Layer 4 is the last
    convolution (2 time slots x 7 x 7 cells, coarse but closest to the
    decision); layer 3 is one step earlier (4 x 14 x 14, sharper).

Frame importance (temporal occlusion)
    For each frame i, replace it with the frame before it (so nothing moves
    at that instant) and score again.  A big drop means the movement at that
    instant mattered.

What-if tests
    Score edited copies of the window: no motion at all, played backwards,
    mirrored, without colour, slowed down.  Each answers a plain question
    about what the score depends on.
"""

from __future__ import annotations

import base64
import time
from typing import Any, Callable, Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from inference_core import FORWARD_LOCK, predict_violence, preprocess_clip

CHUNK = 4  # clips per forward pass, so live cameras are not held up for long
LAYERS = ("layer3", "layer4")


def _device(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


def _scores(model: nn.Module, clips: List[List[np.ndarray]]) -> List[float]:
    dev = _device(model)
    out: List[float] = []
    for i in range(0, len(clips), CHUNK):
        batch = torch.stack([preprocess_clip(c) for c in clips[i : i + CHUNK]]).to(dev)
        out.extend(float(p) for p in predict_violence(model, batch))
    return out


def grad_cam(model: nn.Module, frames: List[np.ndarray]) -> Tuple[float, Dict[str, Dict[str, np.ndarray]]]:
    """Returns (probability dangerous, {layer: {"for": (T,H,W), "against": (T,H,W)}}),
    maps upsampled to the input size and scaled to [0, 1] by one shared maximum
    per layer (so a weak "against" map also looks weak)."""
    x = preprocess_clip(frames).unsqueeze(0).to(_device(model))
    x.requires_grad_(True)  # gradients reach the activations even if weights are frozen
    acts: Dict[str, torch.Tensor] = {}
    hooks = [
        getattr(model, name).register_forward_hook(lambda _m, _i, out, name=name: acts.__setitem__(name, out))
        for name in LAYERS
    ]
    try:
        with FORWARD_LOCK, torch.enable_grad():
            was_training = model.training
            model.eval()
            logits = model(x)
            target = logits[0, 1] - logits[0, 0]  # log-odds of "dangerous"
            grads = torch.autograd.grad(target, [acts[n] for n in LAYERS])
            if was_training:
                model.train()
    finally:
        for h in hooks:
            h.remove()

    prob = float(F.softmax(logits.detach(), dim=1)[0, 1])
    T, H, W = x.shape[2:]
    maps: Dict[str, Dict[str, np.ndarray]] = {}
    for name, g in zip(LAYERS, grads):
        a = acts[name].detach()[0]  # (C, t, h, w)
        weights = g[0].mean(dim=(1, 2, 3))  # (C,)
        cam = torch.einsum("c,cthw->thw", weights, a)[None, None]
        cam = F.interpolate(cam, size=(T, H, W), mode="trilinear", align_corners=False)[0, 0]
        pos, neg = cam.clamp(min=0), (-cam).clamp(min=0)
        top = float(max(pos.max(), neg.max(), 1e-8))
        maps[name] = {
            "for": (pos / top).cpu().numpy(),
            "against": (neg / top).cpu().numpy(),
            "grid": tuple(a.shape[1:]),
        }
    return prob, maps


TOWARDS_DANGEROUS = (214, 47, 59)  # dashboard red
TOWARDS_NORMAL = (27, 92, 240)  # dashboard blue


def overlay_strip(frames: List[np.ndarray], heat: np.ndarray, rgb: Tuple[int, int, int]) -> bytes:
    """16 frames side by side, tinted with one colour whose strength follows the heat
    (single-hue scale: no tint = no influence, solid = the strongest place in the window)."""
    colour = np.array(rgb, np.float32)
    tiles = []
    for f, h in zip(frames, heat):
        alpha = (0.8 * h)[..., None]
        tiles.append((f * (1 - alpha) + colour * alpha).astype(np.uint8))
    strip = np.concatenate(tiles, axis=1)
    ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(strip, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise RuntimeError("Could not encode heatmap.")
    return jpg.tobytes()


def _data_url(jpg: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpg).decode("ascii")


def _freeze(frames: List[np.ndarray], i: int) -> List[np.ndarray]:
    out = list(frames)
    out[i] = frames[i - 1] if i > 0 else frames[1]
    return out


def _grey(f: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
    return np.repeat(g[..., None], 3, axis=2)


PROBES: List[Tuple[str, str, str, Callable[[List[np.ndarray]], List[np.ndarray]]]] = [
    (
        "still",
        "No motion",
        "All 16 frames replaced by the middle one. If the score stays high, the model is reacting to how the scene looks, not to movement.",
        lambda fr: [fr[len(fr) // 2]] * len(fr),
    ),
    (
        "reversed",
        "Played backwards",
        "Same frames in reverse order. A big change means the direction of movement matters (a push looks different from a recoil).",
        lambda fr: fr[::-1],
    ),
    (
        "slow",
        "Half speed",
        "The first 8 frames, each shown twice, so movement looks half as fast. A drop means speed of movement is part of the evidence.",
        lambda fr: [fr[i // 2] for i in range(len(fr))],
    ),
    (
        "mirrored",
        "Mirrored",
        "Flipped left to right. Should barely change: violence looks the same in a mirror. A big change hints at a fragile, position-specific cue.",
        lambda fr: [np.ascontiguousarray(f[:, ::-1]) for f in fr],
    ),
    (
        "grey",
        "No colour",
        "Converted to black and white. A big drop means colour (e.g. clothing, lighting, a red object) is carrying the score.",
        lambda fr: [_grey(f) for f in fr],
    ),
]


def explain_window(model: nn.Module, frames: List[np.ndarray]) -> Dict[str, Any]:
    if len(frames) < 2:
        raise ValueError("Need a full window of frames.")
    started = time.monotonic()
    prob, maps = grad_cam(model, frames)

    gradcam = {}
    for name, m in maps.items():
        gradcam[name] = {
            "grid": "×".join(str(v) for v in m["grid"]),
            "for_url": _data_url(overlay_strip(frames, m["for"], TOWARDS_DANGEROUS)),
            "against_url": _data_url(overlay_strip(frames, m["against"], TOWARDS_NORMAL)),
            # How strongly each frame's area pushed each way (mean heat, 0..1).
            "for_per_frame": [round(float(h.mean()), 4) for h in m["for"]],
            "against_per_frame": [round(float(h.mean()), 4) for h in m["against"]],
        }

    variants = [_freeze(frames, i) for i in range(len(frames))] + [fn(frames) for *_, fn in PROBES]
    scores = _scores(model, variants)
    n = len(frames)
    return {
        "score": round(prob, 4),
        "gradcam": gradcam,
        "importance": [
            {"frame": i + 1, "score": round(s, 4), "drop": round(prob - s, 4)} for i, s in enumerate(scores[:n])
        ],
        "probes": [
            {"id": pid, "label": label, "description": desc, "score": round(s, 4), "change": round(s - prob, 4)}
            for (pid, label, desc, _), s in zip(PROBES, scores[n:])
        ],
        "elapsed_s": round(time.monotonic() - started, 2),
    }
