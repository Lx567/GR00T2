"""Download and verify official GR00T 2 pretrained weights from HuggingFace Hub.

Downloads:
  1. Wan-AI/Wan2.1-T2V-1.3B -> Wan2.1_VAE.pth (0.47 GB)
  2. nvidia/Cosmos-Predict2.5-2B -> base/post-trained/81edfebe-bd6a-4039-8c1d-737df1a790bf_ema_bf16.pt (3.84 GB)
  3. nvidia/Cosmos-Reason1-7B -> full model snapshot (15.45 GB)

Saves resolved local paths to `weights/manifest.json` and verifies:
  - Wan21VAEModel(z_dim=16) strict key load (194/194 keys)
  - GR00T2DiTBackbone(GR00T2Config.standard_2b()) exact Cosmos-Predict2.5-2B load (572/572 keys)
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import gc
import json
from pathlib import Path
from typing import Dict

from huggingface_hub import hf_hub_download, snapshot_download
import torch

from groot2.configs.model_config import GR00T2Config
from groot2.models.dit import GR00T2DiTBackbone
from groot2.models.vae import Wan21VAEModel


COSMOS_REPO = "nvidia/Cosmos-Predict2.5-2B"
COSMOS_POST_FILE = "base/post-trained/81edfebe-bd6a-4039-8c1d-737df1a790bf_ema_bf16.pt"
WAN21_REPO = "Wan-AI/Wan2.1-T2V-1.3B"
WAN21_FILE = "Wan2.1_VAE.pth"
REASON1_REPO = "nvidia/Cosmos-Reason1-7B"


def verify_vae_weights(wan_vae_path: Path) -> Dict[str, int]:
    """Verify strict 194/194 key match against Wan21VAEModel."""
    print(f"[verify] Checking Wan 2.1 VAE keys from {wan_vae_path} ...", flush=True)
    vae = Wan21VAEModel(z_dim=16).to(dtype=torch.bfloat16)
    incompat = vae.load_pretrained_checkpoint(str(wan_vae_path), strict=True)
    n_keys = len(vae.state_dict())
    print(
        f"[verify] Wan21VAEModel strict=True OK! keys={n_keys}, "
        f"missing={len(incompat.missing_keys)}, unexpected={len(incompat.unexpected_keys)}",
        flush=True,
    )
    del vae
    gc.collect()
    return {"total_keys": n_keys, "missing": len(incompat.missing_keys), "unexpected": len(incompat.unexpected_keys)}


def verify_dit_weights(cosmos_ckpt_path: Path) -> Dict[str, int]:
    """Verify exact 572/572 Cosmos-Predict2.5-2B key parity in BF16 (safe for 32 GB RAM)."""
    print(f"[verify] Checking Cosmos-Predict2.5-2B DiT keys from {cosmos_ckpt_path} ...", flush=True)
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        cfg = GR00T2Config.standard_2b()
        dit = GR00T2DiTBackbone(cfg)
    finally:
        torch.set_default_dtype(prev_dtype)

    res = dit.load_cosmos_predict25_checkpoint(str(cosmos_ckpt_path), strict=False, map_location="cpu")
    matched = len(res["matched"])
    missing = len(res["missing"])
    unexpected = len(res["unexpected"])
    mismatched = len(res["shape_mismatched"])
    print(
        f"[verify] GR00T2DiTBackbone load result: matched={matched}, missing={missing}, "
        f"unexpected={unexpected}, shape_mismatched={mismatched}",
        flush=True,
    )
    if missing > 0:
        print(f"  sample missing: {res['missing'][:10]}", flush=True)
    if mismatched > 0:
        print(f"  sample shape_mismatched: {res['shape_mismatched'][:10]}", flush=True)
    if matched != 572 or missing != 0 or mismatched != 0:
        raise RuntimeError(
            f"Expected exact 572/572 Cosmos-Predict2.5-2B match with 0 missing/mismatched, "
            f"got matched={matched}, missing={missing}, mismatched={mismatched}"
        )
    del dit
    gc.collect()
    return {
        "matched": matched,
        "missing": missing,
        "unexpected": unexpected,
        "shape_mismatched": mismatched,
    }


def download_all(
    manifest_path: Path,
    skip_verify: bool = False,
    skip_reason1: bool = False,
) -> Dict[str, object]:
    """Download all three official repositories and write `weights/manifest.json`."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[download 1/3] Downloading {WAN21_REPO}/{WAN21_FILE} ...", flush=True)
    wan_path = Path(hf_hub_download(repo_id=WAN21_REPO, filename=WAN21_FILE))
    print(f"[download 1/3] Saved -> {wan_path}", flush=True)

    print(f"[download 2/3] Downloading {COSMOS_REPO}/{COSMOS_POST_FILE} ...", flush=True)
    cosmos_path = Path(hf_hub_download(repo_id=COSMOS_REPO, filename=COSMOS_POST_FILE))
    print(f"[download 2/3] Saved -> {cosmos_path}", flush=True)

    reason1_dir: str = ""
    if not skip_reason1:
        print(f"[download 3/3] Downloading {REASON1_REPO} snapshot (15.45 GB) ...", flush=True)
        reason1_dir = snapshot_download(repo_id=REASON1_REPO)
        print(f"[download 3/3] Saved -> {reason1_dir}", flush=True)

    vae_verify = {} if skip_verify else verify_vae_weights(wan_path)
    dit_verify = {} if skip_verify else verify_dit_weights(cosmos_path)

    manifest: Dict[str, object] = {
        "cosmos_predict25_2b_ckpt": str(cosmos_path),
        "cosmos_repo": COSMOS_REPO,
        "cosmos_filename": COSMOS_POST_FILE,
        "wan21_vae_ckpt": str(wan_path),
        "wan21_repo": WAN21_REPO,
        "cosmos_reason1_7b_dir": str(reason1_dir),
        "cosmos_reason1_repo": REASON1_REPO,
        "verification": {
            "wan21_vae": vae_verify,
            "cosmos_dit": dit_verify,
        },
    }
    tmp_path = manifest_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, manifest_path)
    print(f"[done] Wrote manifest -> {manifest_path}", flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and verify official GR00T 2 weights.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(r"C:\Users\pc\Desktop\future\gr00t\weights\manifest.json"),
        help="Path to write resolved local weight manifest JSON.",
    )
    parser.add_argument("--skip-verify", action="store_true")
    parser.add_argument("--skip-reason1", action="store_true")
    args = parser.parse_args()
    download_all(args.manifest, skip_verify=args.skip_verify, skip_reason1=args.skip_reason1)


if __name__ == "__main__":
    main()
