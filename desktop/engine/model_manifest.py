"""Signed model manifest: verify it, then load weights without pickle.

The desktop app ships three things in its models folder:

    models.manifest.json   which models exist, their SHA-256 and thresholds
    models.manifest.sig    Ed25519 signature over the exact bytes of the JSON
    *.safetensors          the weights (no pickle, so loading cannot run code)

The engine refuses to start if the signature or any hash is wrong.  The
public key that checks the signature is compiled into the engine
(trusted_key.py); the private key never leaves the team.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

log = logging.getLogger("safespace.desktop.models")

MANIFEST_NAME = "models.manifest.json"
SIGNATURE_NAME = "models.manifest.sig"


class ModelIntegrityError(RuntimeError):
    """The models folder does not match the signed manifest."""


@dataclass(frozen=True)
class ManifestModel:
    id: str
    label: str
    file: str              # absolute path to the .safetensors file
    sha256: str
    version: str
    thresholds: Dict[str, Any] = field(default_factory=dict)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_signature(manifest_bytes: bytes, signature_hex: str, public_key_hex: str) -> None:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    try:
        key = Ed25519PublicKey.from_public_bytes(bytes.fromhex(public_key_hex))
        key.verify(bytes.fromhex(signature_hex.strip()), manifest_bytes)
    except (InvalidSignature, ValueError) as e:
        raise ModelIntegrityError("models.manifest.json signature is invalid") from e


def load_verified_manifest(models_dir: str, public_key_hex: str) -> List[ManifestModel]:
    """Check signature, then every file's SHA-256.  Returns the model list."""
    if not public_key_hex or set(public_key_hex) == {"0"}:
        raise ModelIntegrityError(
            "No trusted public key is set in engine/trusted_key.py. "
            "Run tools/prepare_models.py keygen and paste the public key there."
        )
    manifest_path = os.path.join(models_dir, MANIFEST_NAME)
    sig_path = os.path.join(models_dir, SIGNATURE_NAME)
    if not (os.path.isfile(manifest_path) and os.path.isfile(sig_path)):
        raise ModelIntegrityError(f"Missing {MANIFEST_NAME} or {SIGNATURE_NAME} in {models_dir}")

    with open(manifest_path, "rb") as f:
        raw = f.read()
    with open(sig_path, "r", encoding="ascii") as f:
        sig = f.read()
    _verify_signature(raw, sig, public_key_hex)

    data = json.loads(raw.decode("utf-8"))
    out: List[ManifestModel] = []
    for m in data.get("models", []):
        name = os.path.basename(m["file"])  # never follow a path out of models_dir
        path = os.path.join(models_dir, name)
        if not name.endswith(".safetensors"):
            raise ModelIntegrityError(f"{name}: only .safetensors files are accepted")
        if not os.path.isfile(path):
            raise ModelIntegrityError(f"{name} is listed in the manifest but missing")
        actual = sha256_file(path)
        if actual != m["sha256"].lower():
            raise ModelIntegrityError(f"{name} does not match its signed SHA-256")
        out.append(
            ManifestModel(
                id=m["id"],
                label=m.get("label", m["id"]),
                file=path,
                sha256=actual,
                version=m.get("version") or f"{os.path.splitext(name)[0]}@{actual[:12]}",
                thresholds=dict(m.get("thresholds") or {}),
            )
        )
    if not out:
        raise ModelIntegrityError("The signed manifest lists no models")
    log.info("Model manifest verified: %s", ", ".join(m.id for m in out))
    return out


def make_secure_loader(models: List[ManifestModel]):
    """A drop-in for inference_core.load_model(path, device) that only loads
    files from the verified manifest, with safetensors and strict shapes."""
    by_path: Dict[str, ManifestModel] = {}
    for m in models:  # first entry for a file owns its base thresholds
        by_path.setdefault(os.path.abspath(m.file), m)

    def secure_load(path: Optional[str] = None, device: Any = None) -> Tuple[Any, Dict[str, Any]]:
        import torch
        from safetensors.torch import load_file

        import inference_core as core

        entry = by_path.get(os.path.abspath(path or ""))
        if entry is None:
            raise ModelIntegrityError(f"Refusing to load {path!r}: not in the signed manifest")
        # Re-hash right before loading so a file swapped after startup is caught.
        if sha256_file(entry.file) != entry.sha256:
            raise ModelIntegrityError(f"{entry.file} changed after verification")

        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = core.build_model()
        state = load_file(entry.file, device=str(device))
        model.load_state_dict(state, strict=True)
        model = model.to(device).eval()

        allowed = core.default_thresholds()
        thresholds = {**allowed, **{k: v for k, v in entry.thresholds.items() if k in allowed}}
        info = {
            "path": entry.file,
            "name": os.path.splitext(os.path.basename(entry.file))[0],
            "sha256_12": entry.sha256[:12],
            "version": entry.version,
            "sidecar": None,
            "thresholds": thresholds,
            "thresholds_from_sidecar": bool(entry.thresholds),
            "device": str(device),
        }
        log.info("Loaded signed model %s on %s", entry.version, device)
        return model, info

    return secure_load
