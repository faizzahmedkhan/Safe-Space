"""Turn the team's .pth weights into the signed model bundle the desktop app ships.

Run on a team machine, from the Safe-Space folder, with the backend venv active
(needs torch, torchvision, safetensors, cryptography):

  1. Once per team, make the signing key pair:
       python desktop/tools/prepare_models.py keygen --out ~/safespace-signing.key
     Paste the printed public key into desktop/engine/trusted_key.py.
     Keep the .key file private: anyone who has it can sign models your app trusts.

  2. Every time the models change:
       python desktop/tools/prepare_models.py build \
           --spec desktop/tools/models.spec.json \
           --key ~/safespace-signing.key \
           --out desktop/models

     This converts each .pth to .safetensors (checking the outputs match),
     writes models.manifest.json with SHA-256 and thresholds, and signs it.

  3. Check a bundle without the private key:
       python desktop/tools/prepare_models.py verify --models-dir desktop/models
"""

from __future__ import annotations

import argparse
import json
import os
import stat
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DESKTOP = os.path.abspath(os.path.join(HERE, ".."))
BACKEND = os.path.abspath(os.path.join(DESKTOP, ".."))
sys.path.insert(0, os.path.join(DESKTOP, "engine"))
sys.path.insert(0, BACKEND)

from model_manifest import (  # noqa: E402
    MANIFEST_NAME,
    SIGNATURE_NAME,
    load_verified_manifest,
    sha256_file,
)


def cmd_keygen(args) -> None:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    out = os.path.expanduser(args.out)
    if os.path.exists(out):
        sys.exit(f"{out} already exists; refusing to overwrite a signing key")
    key = Ed25519PrivateKey.generate()
    priv = key.private_bytes(
        serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption()
    ).hex()
    pub = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, stat.S_IRUSR | stat.S_IWUSR)
    with os.fdopen(fd, "w") as f:
        f.write(priv + "\n")
    print(f"Private key written to {out} (keep it secret, back it up).")
    print("Public key (paste into desktop/engine/trusted_key.py):")
    print(pub)


def _load_private_key(path: str):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    with open(os.path.expanduser(path), "r") as f:
        return Ed25519PrivateKey.from_private_bytes(bytes.fromhex(f.read().strip()))


def convert_pth(src: str, dst: str) -> str:
    """.pth -> .safetensors, checked by comparing model outputs.  Returns the
    version string the backend used for the .pth (stem@sha12), so alerts keep
    naming the same model."""
    import torch
    from safetensors.torch import save_file

    import inference_core as core

    state = torch.load(src, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and isinstance(state.get("state_dict"), dict):
        state = state["state_dict"]
    state = {k: v.detach().contiguous() for k, v in state.items()}
    save_file(state, dst, metadata={"source": os.path.basename(src), "arch": "torchvision.r3d_18+fc2"})

    from safetensors.torch import load_file

    a, b = core.build_model().eval(), core.build_model().eval()
    a.load_state_dict(state, strict=True)
    b.load_state_dict(load_file(dst), strict=True)
    x = torch.rand(1, 3, core.CLIP_LENGTH, 112, 112, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        if not torch.equal(a(x), b(x)):
            raise SystemExit(f"Converted weights for {src} give different outputs")
    stem = os.path.splitext(os.path.basename(src))[0]
    return f"{stem}@{core.file_sha256_12(src)}"


def cmd_build(args) -> None:
    with open(args.spec, "r", encoding="utf-8") as f:
        spec = json.load(f)
    spec_dir = os.path.dirname(os.path.abspath(args.spec))
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    key = _load_private_key(args.key)

    converted: dict = {}
    models = []
    for m in spec["models"]:
        src = os.path.abspath(os.path.join(spec_dir, m["source"]))
        if src not in converted:
            if not os.path.isfile(src):
                if m.get("optional"):
                    print(f"skip {m['id']}: {src} not found (optional)")
                    continue
                sys.exit(f"{m['id']}: {src} not found")
            name = os.path.splitext(os.path.basename(src))[0] + ".safetensors"
            dst = os.path.join(out_dir, name)
            print(f"convert {os.path.basename(src)} -> {name}")
            version = convert_pth(src, dst)
            converted[src] = (name, sha256_file(dst), version)
        name, digest, version = converted[src]
        models.append({
            "id": m["id"],
            "label": m.get("label", m["id"]),
            "file": name,
            "sha256": digest,
            "version": version + m.get("version_suffix", ""),
            "thresholds": m.get("thresholds", {}),
        })
    if not models:
        sys.exit("No models were built")

    manifest = json.dumps({"format": 1, "models": models}, indent=2).encode("utf-8")
    with open(os.path.join(out_dir, MANIFEST_NAME), "wb") as f:
        f.write(manifest)
    with open(os.path.join(out_dir, SIGNATURE_NAME), "w", encoding="ascii") as f:
        f.write(key.sign(manifest).hex() + "\n")
    print(f"Signed manifest with {len(models)} models written to {out_dir}")
    from cryptography.hazmat.primitives import serialization
    from trusted_key import PUBLIC_KEY_HEX

    pub = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()
    _verify(out_dir, pub)
    if PUBLIC_KEY_HEX.lower() != pub:
        print("WARNING: desktop/engine/trusted_key.py does not hold this key's public half.")
        print(f"         The engine will refuse these models until it says: {pub}")


def _verify(models_dir: str, public_key_hex: str = "") -> None:
    if not public_key_hex:
        from trusted_key import PUBLIC_KEY_HEX as public_key_hex

    models = load_verified_manifest(models_dir, public_key_hex)
    for m in models:
        print(f"  ok  {m.id:<16} {os.path.basename(m.file)}  {m.version}")


def cmd_verify(args) -> None:
    _verify(os.path.abspath(args.models_dir))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("keygen")
    k.add_argument("--out", required=True)
    b = sub.add_parser("build")
    b.add_argument("--spec", required=True)
    b.add_argument("--key", required=True)
    b.add_argument("--out", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--models-dir", required=True)
    args = p.parse_args()
    {"keygen": cmd_keygen, "build": cmd_build, "verify": cmd_verify}[args.cmd](args)


if __name__ == "__main__":
    main()
