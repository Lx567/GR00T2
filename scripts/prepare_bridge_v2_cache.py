"""Offline two-stage pre-encoding cache builder for BridgeV2 (Wan 2.1 VAE + Cosmos-Reason1-7B).

Stage A: Sequentially decodes BridgeV2 primary-camera MP4 shards, resizes to 224x320, encodes
         episodes with official frozen Wan2.1_VAE.pth on GPU (BF16), aligns 7-D state/action
         trajectories, and atomically writes `shard_XXX.pt`.
Stage B: Loads frozen 4-bit NF4 Cosmos-Reason1-7B + official `crossattn_proj` weights from
         Cosmos-Predict2.5-2B, encodes every unique instruction (+ empty CFG string) into compact
         `[N_inst, L_max, 1024]` BF16 tensors + boolean masks, and atomically writes
         `text_embeddings.pt`.
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import av
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

from groot2.models.encoders.text_encoder import (
    COSMOS_REASON1_SYSTEM_PROMPT,
    CosmosReason1TextEncoder,
)
from groot2.models.vae import Wan21VAEModel


DEFAULT_DATA_ROOT = Path(r"C:\Users\pc\Desktop\future\flowwam\data\raw\bridge_v2_640x480")
DEFAULT_CACHE_DIR = Path(r"C:\Users\pc\Desktop\future\gr00t\cache\bridge_v2_20shards")
DEFAULT_MANIFEST = Path(r"C:\Users\pc\Desktop\future\gr00t\weights\manifest.json")


def _atomic_torch_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _compute_psnr(gt_m1_1: torch.Tensor, pred_m1_1: torch.Tensor) -> float:
    """PSNR (dB) between two RGB tensors in [-1, 1]."""
    gt_01 = ((gt_m1_1.float() + 1.0) * 0.5).clamp(0.0, 1.0)
    pr_01 = ((pred_m1_1.float() + 1.0) * 0.5).clamp(0.0, 1.0)
    mse = float(F.mse_loss(pr_01, gt_01).item())
    if mse <= 1e-12:
        return 99.0
    return 10.0 * math.log10(1.0 / mse)


def _load_bridge_metadata(
    data_root: Path,
    shard_ids: Sequence[int],
) -> Tuple[Dict[int, List[Dict[str, Any]]], Dict[Tuple[int, int], Dict[str, Any]]]:
    """Load episode index records and state/action/language arrays for requested shards."""
    ep_cols = [
        "episode_index",
        "tasks",
        "length",
        "data/chunk_index",
        "data/file_index",
        "dataset_from_index",
        "dataset_to_index",
        "videos/observation.images.primary/chunk_index",
        "videos/observation.images.primary/file_index",
    ]
    shard_set = set(int(s) for s in shard_ids)
    episodes_by_shard: Dict[int, List[Dict[str, Any]]] = {s: [] for s in shard_set}
    needed_data_files: set[Tuple[int, int]] = set()

    for pf in sorted((data_root / "meta" / "episodes").rglob("*.parquet")):
        rows = pq.read_table(pf, columns=ep_cols).to_pylist()
        for r in rows:
            ci = int(r["videos/observation.images.primary/chunk_index"])
            fi = int(r["videos/observation.images.primary/file_index"])
            if ci == 0 and fi in shard_set:
                episodes_by_shard[fi].append(r)
                needed_data_files.add((int(r["data/chunk_index"]), int(r["data/file_index"])))

    for fi in episodes_by_shard:
        episodes_by_shard[fi].sort(key=lambda r: int(r["episode_index"]))

    data_tables: Dict[Tuple[int, int], Dict[str, Any]] = {}
    data_cols = ["observation.state", "action", "language_instruction"]
    for dci, dfi in sorted(needed_data_files):
        p = data_root / "data" / f"chunk-{dci:03d}" / f"file-{dfi:03d}.parquet"
        tbl = pq.read_table(p, columns=data_cols)
        data_tables[(dci, dfi)] = {
            "states": np.asarray(tbl["observation.state"].to_pylist(), dtype=np.float32),
            "actions": np.asarray(tbl["action"].to_pylist(), dtype=np.float32),
            "instructions": tbl["language_instruction"].to_pylist(),
        }
    return episodes_by_shard, data_tables


def _preprocess_episode_frames_gpu(
    frames_uint8: np.ndarray,
    device: torch.device,
    target_h: int = 224,
    target_w: int = 320,
) -> torch.Tensor:
    """Convert `[T, H, W, 3]` uint8 RGB -> `[3, T, target_h, target_w]` BF16 in `[-1, 1]`."""
    t_tensor = torch.from_numpy(frames_uint8).to(device=device, dtype=torch.float32)
    t_tensor = t_tensor.permute(0, 3, 1, 2) / 127.5 - 1.0  # [T, 3, H, W]
    if t_tensor.shape[-2] != target_h or t_tensor.shape[-1] != target_w:
        t_tensor = F.interpolate(
            t_tensor, size=(target_h, target_w), mode="bilinear", align_corners=False
        )
    # Return [3, T, target_h, target_w] bfloat16
    return t_tensor.permute(1, 0, 2, 3).contiguous().to(dtype=torch.bfloat16)


@torch.no_grad()
def run_stage_a_vae_cache(
    data_root: Path,
    cache_dir: Path,
    wan21_ckpt: Path,
    shard_ids: Sequence[int],
    batch_size: int = 4,
    max_eps_per_shard: Optional[int] = None,
    overwrite: bool = False,
    verify_vae_psnr: bool = True,
) -> None:
    """Stage A: Pre-encode BridgeV2 RGB shards into Wan 2.1 BF16 latents `[T_lat, 16, 28, 40]`."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    missing_shards = [
        int(sid)
        for sid in shard_ids
        if overwrite or not (cache_dir / f"shard_{int(sid):03d}.pt").exists()
    ]
    if not missing_shards:
        print("[Stage A] All requested shard caches already exist; skipping VAE encoding.", flush=True)
        return

    print(f"[Stage A] Loading metadata for shards {missing_shards} ...", flush=True)
    episodes_by_shard, data_tables = _load_bridge_metadata(data_root, missing_shards)

    print(f"[Stage A] Loading official Wan2.1_VAE.pth from {wan21_ckpt} ...", flush=True)
    vae = Wan21VAEModel(z_dim=16).to(device=device, dtype=torch.bfloat16).eval()
    vae.load_pretrained_checkpoint(str(wan21_ckpt), strict=True)

    psnr_verified = not verify_vae_psnr
    t_stage0 = time.perf_counter()

    for idx_s, sid in enumerate(missing_shards):
        eps_meta = episodes_by_shard[sid]
        mp4_path = data_root / "videos" / "observation.images.primary" / "chunk-000" / f"file-{sid:03d}.mp4"
        if not mp4_path.exists():
            raise FileNotFoundError(f"Missing BridgeV2 MP4: {mp4_path}")

        t_shard0 = time.perf_counter()
        ep_items: List[Dict[str, Any]] = []
        valid_pool: List[Tuple[int, torch.Tensor, int]] = []  # (pool_idx, [3, T_enc, 224, 320], t_lat)

        def _flush_vae_pool() -> None:
            if not valid_pool:
                return
            valid_pool.sort(key=lambda x: x[1].shape[1])
            for start in range(0, len(valid_pool), batch_size):
                batch = valid_pool[start : start + batch_size]
                max_t = max(item[1].shape[1] for item in batch)
                vid_b = torch.zeros((len(batch), 3, max_t, 224, 320), device=device, dtype=torch.bfloat16)
                for bi, (_, v_cpu, _) in enumerate(batch):
                    t_cur = v_cpu.shape[1]
                    vid_b[bi, :, :t_cur] = v_cpu.to(device=device)
                    if t_cur < max_t:
                        vid_b[bi, :, t_cur:] = vid_b[bi, :, t_cur - 1 : t_cur]
                z_b = vae.encode(vid_b, clear_encoder_cache=True)
                for bi, (pool_idx, _, t_lat) in enumerate(batch):
                    ep_items[pool_idx]["latents"] = (
                        z_b[bi, :, :t_lat].permute(1, 0, 2, 3).contiguous().cpu()
                    )
                del vid_b, z_b
            valid_pool.clear()

        with av.open(str(mp4_path)) as container:
            frame_iter = container.decode(video=0)
            for ep_pos, ep in enumerate(eps_meta):
                if max_eps_per_shard is not None and ep_pos >= max_eps_per_shard:
                    break
                ep_len = int(ep["length"])
                frames_np: List[np.ndarray] = []
                for _ in range(ep_len):
                    try:
                        frame = next(frame_iter)
                    except StopIteration:
                        break
                    frames_np.append(frame.to_ndarray(format="rgb24"))

                if len(frames_np) < 17 or ep_len < 17:
                    continue

                arr_u8 = np.stack(frames_np, axis=0)
                t_pix = int(arr_u8.shape[0])
                t_enc = 1 + 4 * ((t_pix - 1) // 4)
                if t_enc < 17:
                    continue
                t_lat = 1 + (t_enc - 1) // 4

                vid_gpu = _preprocess_episode_frames_gpu(arr_u8[:t_enc], device=device)

                if not psnr_verified:
                    z_check = vae.encode(vid_gpu.unsqueeze(0), clear_encoder_cache=True)
                    recon = vae.decode(z_check, clear_decoder_cache=True).clamp(-1.0, 1.0)
                    psnr_val = _compute_psnr(vid_gpu.unsqueeze(0), recon)
                    print(
                        f"[Stage A][Sanity] Episode {ep['episode_index']} Wan2.1 round-trip PSNR = {psnr_val:.2f} dB",
                        flush=True,
                    )
                    if psnr_val < 24.0:
                        raise RuntimeError(
                            f"Wan 2.1 VAE round-trip PSNR too low ({psnr_val:.2f} dB < 24.0 dB)! Aborting."
                        )
                    psnr_verified = True
                    del z_check, recon

                dkey = (int(ep["data/chunk_index"]), int(ep["data/file_index"]))
                dtbl = data_tables[dkey]
                s_idx = int(ep["dataset_from_index"])
                ep_states = torch.from_numpy(dtbl["states"][s_idx : s_idx + t_enc].copy())
                ep_actions = torch.from_numpy(dtbl["actions"][s_idx : s_idx + t_enc].copy())
                inst = str(dtbl["instructions"][s_idx] or "").strip()
                if not inst and ep.get("tasks"):
                    inst = str(ep["tasks"][0]).strip()

                pool_idx = len(ep_items)
                ep_items.append(
                    {
                        "episode_index": int(ep["episode_index"]),
                        "shard_id": sid,
                        "states": ep_states,
                        "actions": ep_actions,
                        "instruction": inst,
                        "num_pix_frames": t_enc,
                        "latents": None,
                    }
                )
                valid_pool.append((pool_idx, vid_gpu.cpu(), t_lat))
                del vid_gpu
                if len(valid_pool) >= 32:
                    _flush_vae_pool()

        _flush_vae_pool()

        out_path = cache_dir / f"shard_{sid:03d}.pt"
        _atomic_torch_save(ep_items, out_path)
        dt_s = time.perf_counter() - t_shard0
        elapsed = time.perf_counter() - t_stage0
        eta_min = (elapsed / (idx_s + 1)) * (len(missing_shards) - idx_s - 1) / 60.0
        print(
            f"[Stage A] Shard {sid:03d} ({idx_s + 1}/{len(missing_shards)}): "
            f"encoded {len(ep_items)} eps in {dt_s:.1f}s -> {out_path.name} (ETA: {eta_min:.1f} min)",
            flush=True,
        )

    del vae
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_official_crossattn_proj(cosmos_ckpt: Path, device: torch.device) -> nn.Module:
    """Load ONLY `crossattn_proj` (100352 -> 1024 + GELU) from official Cosmos-Predict2.5-2B checkpoint."""
    raw = torch.load(str(cosmos_ckpt), map_location="cpu", weights_only=False)
    if isinstance(raw, dict):
        for wk in ("state_dict", "model", "net_ema", "net"):
            if wk in raw and isinstance(raw[wk], dict):
                raw = raw[wk]
                break

    w_key = next(
        (k for k in raw.keys() if k.endswith("crossattn_proj.0.weight") and k.startswith("net_ema.")),
        None,
    ) or next((k for k in raw.keys() if k.endswith("crossattn_proj.0.weight")), None)
    b_key = next(
        (k for k in raw.keys() if k.endswith("crossattn_proj.0.bias") and k.startswith("net_ema.")),
        None,
    ) or next((k for k in raw.keys() if k.endswith("crossattn_proj.0.bias")), None)

    if w_key is None or b_key is None:
        raise KeyError("Could not locate crossattn_proj.0.weight/bias in Cosmos-Predict2.5-2B checkpoint")

    proj = nn.Sequential(nn.Linear(100352, 1024, bias=True), nn.GELU())
    proj[0].weight.data.copy_(raw[w_key].to(dtype=torch.float32))
    proj[0].bias.data.copy_(raw[b_key].to(dtype=torch.float32))
    proj = proj.to(device=device, dtype=torch.bfloat16).eval()
    for p in proj.parameters():
        p.requires_grad = False
    del raw
    gc.collect()
    return proj


@torch.no_grad()
def run_stage_b_text_cache(
    cache_dir: Path,
    reason1_dir: Path,
    cosmos_ckpt: Path,
    shard_ids: Sequence[int],
    batch_size: int = 64,
    max_text_len: int = 64,
    overwrite: bool = False,
) -> None:
    """Stage B: Encode all unique instructions with pure-BF16 Cosmos-Reason1-7B + official crossattn_proj."""
    out_path = cache_dir / "text_embeddings.pt"
    if out_path.exists() and not overwrite:
        print(f"[Stage B] {out_path} already exists; skipping text encoding.", flush=True)
        return

    unique_set = {""}
    for sid in shard_ids:
        sf = cache_dir / f"shard_{int(sid):03d}.pt"
        if not sf.exists():
            continue
        eps = torch.load(sf, map_location="cpu", weights_only=False)
        for ep in eps:
            unique_set.add(str(ep.get("instruction", "")).strip())

    # Guarantee index 0 is always empty string ""
    unique_texts = [""] + sorted(t for t in unique_set if t != "")
    print(f"[Stage B] Encoding {len(unique_texts)} unique instructions (pure BF16, batch_size={batch_size}) ...", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proj = _load_official_crossattn_proj(cosmos_ckpt, device=device)

    from transformers import AutoModel, AutoTokenizer

    try:
        from transformers import Qwen2_5_VLForConditionalGeneration
    except ImportError:
        Qwen2_5_VLForConditionalGeneration = None

    tokenizer = AutoTokenizer.from_pretrained(str(reason1_dir))
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"

    model_cls = Qwen2_5_VLForConditionalGeneration or AutoModel
    vlm = model_cls.from_pretrained(
        str(reason1_dir),
        dtype=torch.bfloat16,
        device_map="auto" if torch.cuda.is_available() else "cpu",
        max_memory={0: "5.2GiB", "cpu": "20GiB"} if torch.cuda.is_available() else None,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    vlm.eval()
    text_backbone = getattr(getattr(vlm, "model", vlm), "language_model", vlm)
    vlm_device = next(text_backbone.parameters()).device

    all_embs = torch.zeros((len(unique_texts), max_text_len, 1024), dtype=torch.bfloat16)
    all_masks = torch.zeros((len(unique_texts), max_text_len), dtype=torch.bool)

    t0 = time.perf_counter()
    for start in range(0, len(unique_texts), batch_size):
        batch_texts = unique_texts[start : start + batch_size]
        formatted_prompts: List[str] = []
        for txt in batch_texts:
            conv = [
                {"role": "system", "content": [{"type": "text", "text": COSMOS_REASON1_SYSTEM_PROMPT}]},
                {"role": "user", "content": [{"type": "text", "text": txt}]},
            ]
            if hasattr(tokenizer, "apply_chat_template"):
                try:
                    formatted_prompts.append(
                        tokenizer.apply_chat_template(
                            conv,
                            tokenize=False,
                            add_generation_prompt=False,
                            add_vision_id=False,
                        )
                    )
                    continue
                except Exception:
                    pass
            formatted_prompts.append(f"{COSMOS_REASON1_SYSTEM_PROMPT}\n{txt}")

        tok = tokenizer(
            formatted_prompts,
            padding="max_length",
            truncation=True,
            max_length=max_text_len,
            return_tensors="pt",
        )
        input_ids = tok["input_ids"].to(vlm_device)
        attn_mask = tok["attention_mask"].to(vlm_device)

        outputs = text_backbone(
            input_ids=input_ids,
            attention_mask=attn_mask,
            output_hidden_states=True,
            return_dict=True,
            use_cache=False,
        )
        hidden_layers = outputs.hidden_states[1:]  # 28 transformer layers
        mask_cpu = attn_mask.to(device="cpu", dtype=torch.bool)

        # Project in small slices of 8 to keep [slice, 64, 100352] VRAM tiny (<120 MB)
        b_len = len(batch_texts)
        for sub_s in range(0, b_len, 8):
            sub_e = min(b_len, sub_s + 8)
            normalized = [
                CosmosReason1TextEncoder.mean_normalize(h[sub_s:sub_e].float()).to(device=device, dtype=torch.bfloat16)
                for h in hidden_layers
            ]
            full_concat = torch.cat(normalized, dim=-1)  # [sub, L, 100352]
            mask_sub = mask_cpu[sub_s:sub_e].to(device=device)
            full_concat = full_concat * mask_sub.unsqueeze(-1).to(torch.bfloat16)
            projected = proj(full_concat) * mask_sub.unsqueeze(-1).to(torch.bfloat16)
            all_embs[start + sub_s : start + sub_e] = projected.cpu()
            all_masks[start + sub_s : start + sub_e] = mask_cpu[sub_s:sub_e]
            del normalized, full_concat, projected

        del outputs, hidden_layers
        if ((start // batch_size) + 1) % 5 == 0 or (start + b_len) >= len(unique_texts):
            done = start + b_len
            dt = time.perf_counter() - t0
            eta_min = (dt / max(done, 1)) * (len(unique_texts) - done) / 60.0
            print(
                f"[Stage B] Text encoded {done}/{len(unique_texts)} "
                f"({done / max(dt, 1e-6):.2f} prompts/s, ETA: {eta_min:.1f} min)",
                flush=True,
            )

    text_to_idx = {t: i for i, t in enumerate(unique_texts)}
    _atomic_torch_save(
        {
            "embeddings": all_embs,
            "masks": all_masks,
            "text_to_idx": text_to_idx,
            "max_text_len": max_text_len,
        },
        out_path,
    )
    print(f"[Stage B] Saved {out_path} ({all_embs.shape}, {all_embs.nbytes / 1024**2:.1f} MB)", flush=True)

    del vlm, text_backbone, proj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-encode BridgeV2 shards for GR00T 2.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--num-shards", type=int, default=20)
    parser.add_argument("--shard-ids", type=str, default=None, help="Comma-separated shard IDs (e.g. '0,18')")
    parser.add_argument("--max-eps-per-shard", type=int, default=None)
    parser.add_argument("--batch-size-vae", type=int, default=4)
    parser.add_argument("--batch-size-text", type=int, default=64)
    parser.add_argument("--max-text-len", type=int, default=64)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-verify-psnr", action="store_true")
    parser.add_argument("--stage", type=str, default="all", choices=("all", "a", "b"))
    parser.add_argument("--wan21-ckpt", type=Path, default=None)
    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.90)

    manifest: Dict[str, Any] = {}
    if args.manifest.exists():
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))

    wan21_ckpt = args.wan21_ckpt or Path(manifest["wan21_vae_ckpt"])
    cosmos_ckpt = Path(manifest["cosmos_predict25_2b_ckpt"]) if "cosmos_predict25_2b_ckpt" in manifest else None
    reason1_dir = Path(manifest["cosmos_reason1_7b_dir"]) if "cosmos_reason1_7b_dir" in manifest else None

    if args.shard_ids:
        shard_ids = [int(s.strip()) for s in args.shard_ids.split(",") if s.strip()]
    else:
        shard_ids = list(range(args.num_shards))

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "a"):
        run_stage_a_vae_cache(
            data_root=args.data_root,
            cache_dir=args.cache_dir,
            wan21_ckpt=wan21_ckpt,
            shard_ids=shard_ids,
            batch_size=args.batch_size_vae,
            max_eps_per_shard=args.max_eps_per_shard,
            overwrite=args.overwrite,
            verify_vae_psnr=not args.no_verify_psnr,
        )
    if args.stage in ("all", "b"):
        assert cosmos_ckpt is not None and reason1_dir is not None, "Stage B requires complete manifest.json"
        run_stage_b_text_cache(
            cache_dir=args.cache_dir,
            reason1_dir=reason1_dir,
            cosmos_ckpt=cosmos_ckpt,
            shard_ids=shard_ids,
            batch_size=args.batch_size_text,
            max_text_len=args.max_text_len,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
