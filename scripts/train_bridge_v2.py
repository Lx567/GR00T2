"""Train GR00T 2 (Cosmos-Predict2.5-2B + Rank-32 LoRA + 7-D BRIDGE_WIDOWX Router) on BridgeV2.

Features tailored for 8.00 GB RTX 4060 Ti under Windows WDDM:
  - Hard 90% CUDA memory fraction cap (`7.20 GB`) to prevent silent WDDM system RAM spillover.
  - BF16 direct model initialization (prevents >8 GB CPU FP32 paging).
  - Pre-projected text cache + `use_crossattn_projection=False` (saves 205 MB VRAM).
  - Rank-32 LoRA (`all_linear`) + unfrozen 7-D `bridge_widowx` state/action MLPs & camera view embeddings.
  - Preflight VRAM probe auto-selecting `micro_batch=3` (accum=8) or fallback `micro_batch=2` (accum=12).
  - `bnb.optim.AdamW8bit`, WSD schedule, CPU EMA (`decay=0.995`), and Stage 2 -> Stage 3 RTC curriculum.
  - Graceful wall-clock deadline (`--deadline "2026-12-09 12:45"`) entering smooth decay + final checkpoint.
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

import argparse
import datetime
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import bitsandbytes as bnb
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from groot2.configs.model_config import EmbodimentTag, GR00T2Config
from groot2.data.bridge_v2 import (
    DEFAULT_BRIDGE_DATA_ROOT,
    BridgeV2LatentDataset,
    BridgeV2Normalizer,
    collate_bridge_v2_batch,
)
from groot2.data.preprocessing import NoisyPrefixRTCInjector
from groot2.models.lora import apply_lora_to_dit
from groot2.models.wam import GR00T2WorldActionModel


DEFAULT_CACHE_DIR = Path(r"C:\Users\pc\Desktop\future\gr00t\cache\bridge_v2_20shards")
DEFAULT_MANIFEST = Path(r"C:\Users\pc\Desktop\future\gr00t\weights\manifest.json")
DEFAULT_OUT_DIR = Path(r"C:\Users\pc\Desktop\future\gr00t\outputs\bridge_v2_run1")


def _atomic_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def build_train_model(cosmos_ckpt: Path, device: torch.device) -> Tuple[GR00T2WorldActionModel, List[Tuple[str, nn.Parameter]], List[Tuple[str, nn.Parameter]]]:
    """Instantiate BF16 2B WAM, load official Cosmos-Predict2.5-2B, apply LoRA-r32, unfreeze Bridge heads."""
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        cfg = GR00T2Config.standard_2b(
            image_height=224,
            image_width=320,
            use_crossattn_projection=False,  # Text already pre-projected via official crossattn_proj!
            max_cameras=1,
            lora_rank=32,
            lora_alpha=32.0,
            lora_target_mode="all_linear",
        )
        model = GR00T2WorldActionModel(cfg, load_vae=False, load_text_encoder=False)
    finally:
        torch.set_default_dtype(prev_dtype)

    res = model.load_cosmos_predict25_checkpoint(str(cosmos_ckpt), strict=False, map_location="cpu")
    matched = len(res["matched"])
    missing = res["missing"]
    mismatched = res["shape_mismatched"]
    print(
        f"[init] Loaded official Cosmos-Predict2.5-2B: matched={matched}, missing={len(missing)}, mismatched={len(mismatched)}",
        flush=True,
    )
    if matched < 570 or len(missing) != 0 or len(mismatched) != 0:
        raise RuntimeError(
            f"Unexpected Cosmos-Predict2.5-2B load: matched={matched}, missing={missing}, mismatched={mismatched}"
        )

    apply_lora_to_dit(model, rank=32, alpha=32.0, target_mode="all_linear")

    # Explicitly unfreeze newly initialized 7-D BRIDGE_WIDOWX state/action MLPs + camera_view_embedding
    head_modules = [
        model.router.state_encoders[EmbodimentTag.BRIDGE_WIDOWX.value],
        model.router.action_encoders[EmbodimentTag.BRIDGE_WIDOWX.value],
        model.router.action_decoders[EmbodimentTag.BRIDGE_WIDOWX.value],
        model.camera_view_embedding,
    ]
    for mod in head_modules:
        for p in mod.parameters():
            p.requires_grad = True

    model.dit.enable_gradient_checkpointing(True)
    model = model.to(device)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    lora_named: List[Tuple[str, nn.Parameter]] = []
    head_named: List[Tuple[str, nn.Parameter]] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("router.") or name.startswith("camera_view_embedding."):
            head_named.append((name, param))
        else:
            lora_named.append((name, param))

    n_lora = sum(p.numel() for _, p in lora_named)
    n_head = sum(p.numel() for _, p in head_named)
    n_total = sum(p.numel() for p in model.parameters())
    print(
        f"[init] Params: total={n_total / 1e6:.1f}M, LoRA-r32={n_lora / 1e6:.2f}M, "
        f"BRIDGE_WIDOWX heads={n_head / 1e6:.2f}M, GPU allocated={torch.cuda.memory_allocated() / 1024**3:.2f} GB",
        flush=True,
    )
    return model, lora_named, head_named


class CPUTrainableEMA:
    """Zero-VRAM CPU EMA shadow weights over trainable parameters only."""

    def __init__(self, named_params: Sequence[Tuple[str, nn.Parameter]], decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.shadow: Dict[str, torch.Tensor] = {
            name: param.detach().to(device="cpu", dtype=torch.bfloat16).clone()
            for name, param in named_params
        }
        self._backup: Optional[Dict[str, torch.Tensor]] = None

    @torch.no_grad()
    def update(self, named_params: Sequence[Tuple[str, nn.Parameter]]) -> None:
        d = self.decay
        for name, param in named_params:
            cur = param.detach().to(device="cpu", dtype=torch.float32)
            ema_fp32 = self.shadow[name].float()
            ema_fp32.mul_(d).add_(cur, alpha=1.0 - d)
            self.shadow[name].copy_(ema_fp32.to(dtype=torch.bfloat16))

    @torch.no_grad()
    def swap_in_ema(self, model: nn.Module) -> None:
        param_map = dict(model.named_parameters())
        self._backup = {}
        for name, ema_cpu in self.shadow.items():
            p = param_map[name]
            self._backup[name] = p.detach().to(device="cpu").clone()
            p.data.copy_(ema_cpu.to(device=p.device, dtype=p.dtype))

    @torch.no_grad()
    def restore_live(self, model: nn.Module) -> None:
        if self._backup is None:
            return
        param_map = dict(model.named_parameters())
        for name, live_cpu in self._backup.items():
            p = param_map[name]
            p.data.copy_(live_cpu.to(device=p.device, dtype=p.dtype))
        self._backup = None


def _auto_select_micro_batch(
    model: GR00T2WorldActionModel,
    optimizer: torch.optim.Optimizer,
    sample_batch: Dict[str, Any],
    device: torch.device,
    preferred_eff_batch: int = 24,
    candidates: Sequence[int] = (3, 2),
) -> Tuple[int, int]:
    """Probe micro-batch sizes to saturate 8 GB VRAM while staying below WDDM spillover (<7.15 GB)."""
    if not torch.cuda.is_available():
        return 2, max(1, preferred_eff_batch // 2)

    saved_state = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}

    for mb in candidates:
        try:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            def _expand(t: torch.Tensor) -> torch.Tensor:
                reps = (mb + t.shape[0] - 1) // t.shape[0]
                out = t.repeat([reps] + [1] * (t.dim() - 1))[:mb]
                return out.to(device=device, non_blocking=False)

            z_hist = _expand(sample_batch["z_hist"]).to(dtype=torch.bfloat16)
            z_fut = _expand(sample_batch["z_fut"]).to(dtype=torch.bfloat16)
            state = _expand(sample_batch["state"]).to(dtype=torch.bfloat16)
            actions = _expand(sample_batch["actions"]).to(dtype=torch.bfloat16)
            h_text = _expand(sample_batch["h_text"]).to(dtype=torch.bfloat16)
            t_mask = _expand(sample_batch["text_mask"]).to(dtype=torch.bool)

            t0 = time.perf_counter()
            for _ in range(2):
                optimizer.zero_grad(set_to_none=True)
                out = model(
                    history_video=z_hist,
                    future_video=z_fut,
                    instructions=h_text,
                    state=state,
                    actions=actions,
                    embodiment_tag=EmbodimentTag.BRIDGE_WIDOWX,
                    lambda_video=1.0,
                    lambda_action=1.0,
                    text_attention_mask=t_mask,
                )
                out["loss"].backward()
                optimizer.step()
            torch.cuda.synchronize()
            step_s = (time.perf_counter() - t0) / 2.0
            peak_res = torch.cuda.max_memory_reserved() / 1024**3
            peak_alloc = torch.cuda.max_memory_allocated() / 1024**3
            print(
                f"[auto-probe] micro_batch={mb}: peak_alloc={peak_alloc:.2f} GB, "
                f"peak_res={peak_res:.2f} GB, step_time={step_s:.2f}s",
                flush=True,
            )
            del z_hist, z_fut, state, actions, h_text, t_mask, out
            if peak_res <= 7.15 and step_s <= 4.2:
                # Restore untouched initial trainable weights before training starts
                param_map = dict(model.named_parameters())
                for n, w in saved_state.items():
                    param_map[n].data.copy_(w.to(device=device))
                optimizer.state.clear()
                torch.cuda.empty_cache()
                return mb, max(1, preferred_eff_batch // mb)
        except RuntimeError as exc:
            print(f"[auto-probe] micro_batch={mb} failed ({str(exc).splitlines()[0]}), trying smaller...", flush=True)
            torch.cuda.empty_cache()

    param_map = dict(model.named_parameters())
    for n, w in saved_state.items():
        param_map[n].data.copy_(w.to(device=device))
    optimizer.state.clear()
    torch.cuda.empty_cache()
    return 1, preferred_eff_batch


def _compute_wsd_lr_factor(
    step: int,
    max_steps: int,
    warmup_steps: int,
    decay_start_step: int,
    min_ratio: float = 0.01,
) -> float:
    if step < warmup_steps:
        return max(0.05, float(step + 1) / float(max(warmup_steps, 1)))
    if step < decay_start_step:
        return 1.0
    decay_len = max(max_steps - decay_start_step, 1)
    prog = min(1.0, float(step - decay_start_step) / float(decay_len))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))


@torch.no_grad()
def evaluate_validation_loss(
    model: GR00T2WorldActionModel,
    val_loader: DataLoader,
    device: torch.device,
    max_batches: int = 32,
) -> Dict[str, float]:
    """Deterministic validation loss evaluation on fixed `(sigma_v, sigma_a)` grid."""
    model.eval()
    v_losses: List[float] = []
    a_losses: List[float] = []
    tot_losses: List[float] = []

    sigmas = (0.25, 0.50, 0.75)
    gen = torch.Generator(device="cpu").manual_seed(12345)

    for b_idx, batch in enumerate(val_loader):
        if b_idx >= max_batches:
            break
        bsz = batch["z_hist"].shape[0]
        sigma_val = sigmas[b_idx % len(sigmas)]
        sigma_t = torch.full((bsz,), sigma_val, device=device, dtype=torch.bfloat16)

        z_hist = batch["z_hist"].to(device=device, dtype=torch.bfloat16)
        z_fut = batch["z_fut"].to(device=device, dtype=torch.bfloat16)
        state = batch["state"].to(device=device, dtype=torch.bfloat16)
        actions = batch["actions"].to(device=device, dtype=torch.bfloat16)
        h_text = batch["h_text"].to(device=device, dtype=torch.bfloat16)
        t_mask = batch["text_mask"].to(device=device, dtype=torch.bool)

        # Deterministic noise for fair step-to-step comparison
        torch.manual_seed(1000 + b_idx)
        out = model(
            history_video=z_hist,
            future_video=z_fut,
            instructions=h_text,
            state=state,
            actions=actions,
            embodiment_tag=EmbodimentTag.BRIDGE_WIDOWX,
            lambda_video=1.0,
            lambda_action=1.0,
            tau_video=sigma_t,
            tau_action=sigma_t,
            text_attention_mask=t_mask,
        )
        v_losses.append(float(out["loss_video"].item()))
        a_losses.append(float(out["loss_action"].item()))
        tot_losses.append(float(out["loss"].item()))

    del gen
    model.train()
    return {
        "val_loss": float(sum(tot_losses) / max(len(tot_losses), 1)),
        "val_loss_video": float(sum(v_losses) / max(len(v_losses), 1)),
        "val_loss_action": float(sum(a_losses) / max(len(a_losses), 1)),
        "num_val_batches": len(tot_losses),
    }


def _save_checkpoint(
    path: Path,
    model: GR00T2WorldActionModel,
    ema: CPUTrainableEMA,
    optimizer: torch.optim.Optimizer,
    step: int,
    best_val_loss: float,
    meta: Dict[str, Any],
) -> None:
    trainable_sd = {
        n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad
    }
    payload = {
        "step": int(step),
        "best_val_loss": float(best_val_loss),
        "trainable_state_dict": trainable_sd,
        "ema_shadow": ema.shadow,
        "optimizer_state_dict": optimizer.state_dict(),
        "meta": meta,
    }
    _atomic_save(payload, path)


def train(args: argparse.Namespace) -> None:
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.90)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    cosmos_ckpt = Path(manifest["cosmos_predict25_2b_ckpt"])

    out_dir = Path(args.output_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    normalizer = BridgeV2Normalizer(args.data_root / "meta" / "stats.json")
    train_shards = [int(s) for s in args.train_shards.split(",") if s.strip()]
    val_shards = [int(s) for s in args.val_shards.split(",") if s.strip()]

    train_ds = BridgeV2LatentDataset(
        cache_dir=args.cache_dir,
        shard_ids=train_shards,
        normalizer=normalizer,
        mode="train",
        cfg_drop_prob=0.10,
        epoch_window_repeat=1,
    )
    val_ds = BridgeV2LatentDataset(
        cache_dir=args.cache_dir,
        shard_ids=val_shards,
        normalizer=normalizer,
        mode="val",
        max_samples=128,
    )
    print(
        f"[data] Train windows={len(train_ds)} ({len(train_ds.episodes)} eps), "
        f"Val windows={len(val_ds)} ({len(val_ds.episodes)} eps)",
        flush=True,
    )

    model, lora_named, head_named = build_train_model(cosmos_ckpt=cosmos_ckpt, device=device)
    all_trainable_named = lora_named + head_named
    ema = CPUTrainableEMA(all_trainable_named, decay=0.995)

    optimizer = bnb.optim.AdamW8bit(
        [
            {"params": [p for _, p in lora_named], "lr": args.lr_lora, "base_lr": args.lr_lora},
            {"params": [p for _, p in head_named], "lr": args.lr_head, "base_lr": args.lr_head},
        ],
        weight_decay=0.01,
        betas=(0.9, 0.999),
    )

    if args.smoke_test:
        micro_batch, grad_accum = 2, 1
        max_steps = 5
        eval_every = 5
        deadline_dt = None
    else:
        probe_batch = collate_bridge_v2_batch([train_ds[0]])
        micro_batch, grad_accum = _auto_select_micro_batch(
            model=model,
            optimizer=optimizer,
            sample_batch=probe_batch,
            device=device,
            preferred_eff_batch=args.eff_batch_size,
            candidates=(args.max_micro_batch, 2, 1) if args.max_micro_batch > 2 else (2, 1),
        )
        max_steps = args.max_steps
        eval_every = args.eval_every
        deadline_dt = (
            datetime.datetime.fromisoformat(args.deadline)
            if args.deadline
            else None
        )

    print(
        f"[config] micro_batch={micro_batch}, grad_accum={grad_accum} (eff_batch={micro_batch * grad_accum}), "
        f"max_steps={max_steps}, deadline={deadline_dt}",
        flush=True,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=micro_batch,
        shuffle=True,
        drop_last=True,
        num_workers=0,
        collate_fn=collate_bridge_v2_batch,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(micro_batch, 2),
        shuffle=False,
        drop_last=False,
        num_workers=0,
        collate_fn=collate_bridge_v2_batch,
    )

    start_step = 0
    best_val_loss = float("inf")
    latest_ckpt = ckpt_dir / "latest.pt"
    if args.resume and latest_ckpt.exists():
        ck = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
        param_map = dict(model.named_parameters())
        for n, t in ck["trainable_state_dict"].items():
            if n in param_map:
                param_map[n].data.copy_(t.to(device=param_map[n].device, dtype=param_map[n].dtype))
        ema.shadow = ck["ema_shadow"]
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        start_step = int(ck["step"])
        best_val_loss = float(ck["best_val_loss"])
        print(f"[resume] Resumed from step={start_step}, best_val_loss={best_val_loss:.4f}", flush=True)

    run_meta = {
        "micro_batch": micro_batch,
        "grad_accum": grad_accum,
        "eff_batch": micro_batch * grad_accum,
        "train_shards": train_shards,
        "val_shards": val_shards,
        "lr_lora": args.lr_lora,
        "lr_head": args.lr_head,
        "max_steps": max_steps,
        "smoke_test": args.smoke_test,
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")

    # Step 0 baseline validation
    if start_step == 0 and not args.smoke_test:
        ema.swap_in_ema(model)
        val_res = evaluate_validation_loss(model, val_loader, device=device, max_batches=32)
        ema.restore_live(model)
        best_val_loss = val_res["val_loss"]
        rec = {"step": 0, "stage": "baseline", **val_res, "timestamp": datetime.datetime.now().isoformat()}
        with metrics_path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(rec) + "\n")
        print(f"[step 0 baseline] {val_res}", flush=True)

    rtc_injector = NoisyPrefixRTCInjector(default_prefix_len=3, noise_std=0.1, enable_annealing=False)
    rtc_injector.train()
    data_iter = iter(train_loader)
    trainable_params_list = [p for _, p in all_trainable_named]

    stage3_start_step = int(max_steps * 0.72)
    decay_start_step = int(max_steps * 0.80)
    decay_triggered_by_clock = False
    stage3_triggered_by_clock = False
    last_step_done = start_step

    model.train()
    for step in range(start_step + 1, max_steps + 1):
        now = datetime.datetime.now()
        if deadline_dt is not None:
            rem_sec = (deadline_dt - now).total_seconds()
            if rem_sec <= 0:
                print(f"[deadline] Reached deadline {deadline_dt}, gracefully stopping at step {step - 1}.", flush=True)
                break
            if rem_sec <= 2.5 * 3600 and not stage3_triggered_by_clock:
                stage3_start_step = min(stage3_start_step, step)
                stage3_triggered_by_clock = True
                print(f"[curriculum] Entering Stage 3 (RTC refinement) by clock at step {step}.", flush=True)
            if rem_sec <= 1.5 * 3600 and not decay_triggered_by_clock:
                decay_start_step = min(decay_start_step, step)
                decay_triggered_by_clock = True
                print(f"[lr] Entering WSD cosine decay by clock at step {step}.", flush=True)

        in_stage3 = step >= stage3_start_step
        stage_name = "stage3_rtc" if in_stage3 else "stage2_joint"
        lam_v = 0.5 if in_stage3 else 1.0
        lam_a = 1.0

        lr_factor = _compute_wsd_lr_factor(
            step=step - 1,
            max_steps=max_steps,
            warmup_steps=10 if args.smoke_test else 100,
            decay_start_step=decay_start_step,
        )
        if decay_triggered_by_clock and deadline_dt is not None:
            rem_sec = max(0.0, (deadline_dt - now).total_seconds())
            clock_prog = min(1.0, max(0.0, 1.0 - rem_sec / (1.5 * 3600)))
            clock_factor = 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * clock_prog))
            lr_factor = min(lr_factor, clock_factor)
        for pg in optimizer.param_groups:
            pg["lr"] = float(pg["base_lr"]) * lr_factor

        optimizer.zero_grad(set_to_none=True)
        t_step0 = time.perf_counter()
        acc_loss = 0.0
        acc_v = 0.0
        acc_a = 0.0

        for _ in range(grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                batch = next(data_iter)

            z_hist = batch["z_hist"].to(device=device, dtype=torch.bfloat16)
            z_fut = batch["z_fut"].to(device=device, dtype=torch.bfloat16)
            state = batch["state"].to(device=device, dtype=torch.bfloat16)
            actions = batch["actions"].to(device=device, dtype=torch.bfloat16)
            h_text = batch["h_text"].to(device=device, dtype=torch.bfloat16)
            t_mask = batch["text_mask"].to(device=device, dtype=torch.bool)

            committed_prefix = None
            inject_rtc = False
            prefix_already_noised = False
            if in_stage3:
                committed_prefix, _ = rtc_injector.extract_committed_prefix(
                    actions, prefix_len=3, step=step
                )
                prefix_already_noised = True

            out = model(
                history_video=z_hist,
                future_video=z_fut,
                instructions=h_text,
                state=state,
                actions=actions,
                embodiment_tag=EmbodimentTag.BRIDGE_WIDOWX,
                lambda_video=lam_v,
                lambda_action=lam_a,
                committed_action_prefix=committed_prefix,
                inject_rtc_noise=inject_rtc,
                prefix_already_noised=prefix_already_noised,
                text_attention_mask=t_mask,
            )
            loss_scaled = out["loss"] / float(grad_accum)
            loss_scaled.backward()

            acc_loss += float(out["loss"].item()) / float(grad_accum)
            acc_v += float(out["loss_video"].item()) / float(grad_accum)
            acc_a += float(out["loss_action"].item()) / float(grad_accum)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params_list, max_norm=1.0).item())
        if not math.isfinite(acc_loss) or not math.isfinite(grad_norm):
            raise RuntimeError(f"Non-finite loss/grad at step {step}: loss={acc_loss}, grad={grad_norm}")

        optimizer.step()
        ema.update(all_trainable_named)
        dt_step = time.perf_counter() - t_step0
        last_step_done = step

        peak_gb = torch.cuda.max_memory_reserved() / 1024**3 if torch.cuda.is_available() else 0.0
        log_rec: Dict[str, Any] = {
            "step": step,
            "stage": stage_name,
            "loss": round(acc_loss, 6),
            "loss_video": round(acc_v, 6),
            "loss_action": round(acc_a, 6),
            "grad_norm": round(grad_norm, 4),
            "lr_lora": optimizer.param_groups[0]["lr"],
            "step_sec": round(dt_step, 3),
            "peak_vram_gb": round(peak_gb, 3),
            "timestamp": datetime.datetime.now().isoformat(),
        }

        if step == 1 or step % args.log_every == 0 or step == max_steps:
            print(
                f"[step {step:04d}/{max_steps}][{stage_name}] loss={acc_loss:.4f} "
                f"(v={acc_v:.4f}, a={acc_a:.4f}) grad={grad_norm:.2f} "
                f"lr={optimizer.param_groups[0]['lr']:.2e} {dt_step:.1f}s/step vram={peak_gb:.2f}GB",
                flush=True,
            )

        if step % eval_every == 0 or step == max_steps:
            if not args.smoke_test:
                ema.swap_in_ema(model)
                val_res = evaluate_validation_loss(model, val_loader, device=device, max_batches=32)
                ema.restore_live(model)
                log_rec.update(val_res)
                print(
                    f"  --> [VAL step {step:04d}] val_loss={val_res['val_loss']:.4f} "
                    f"(v={val_res['val_loss_video']:.4f}, a={val_res['val_loss_action']:.4f})",
                    flush=True,
                )
                if val_res["val_loss"] < best_val_loss:
                    best_val_loss = val_res["val_loss"]
                    _save_checkpoint(
                        ckpt_dir / "best_val.pt",
                        model, ema, optimizer, step, best_val_loss, run_meta
                    )
                    print(f"  --> Saved NEW best_val.pt (val_loss={best_val_loss:.4f})", flush=True)
            _save_checkpoint(ckpt_dir / "latest.pt", model, ema, optimizer, step, best_val_loss, run_meta)

        with metrics_path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(log_rec) + "\n")

    # Always save final latest.pt & ensure best_val.pt exists
    _save_checkpoint(ckpt_dir / "latest.pt", model, ema, optimizer, last_step_done, best_val_loss, run_meta)
    if not (ckpt_dir / "best_val.pt").exists():
        _save_checkpoint(ckpt_dir / "best_val.pt", model, ema, optimizer, last_step_done, best_val_loss, run_meta)
    print(f"[train done] Finished at step {last_step_done}, best_val_loss={best_val_loss:.4f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GR00T 2 on BridgeV2 (8GB RTX 4060 Ti optimized).")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_BRIDGE_DATA_ROOT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--train-shards", type=str, default=",".join(str(i) for i in range(18)))
    parser.add_argument("--val-shards", type=str, default="18,19")
    parser.add_argument("--max-steps", type=int, default=1550)
    parser.add_argument("--eff-batch-size", type=int, default=24)
    parser.add_argument("--max-micro-batch", type=int, default=3)
    parser.add_argument("--lr-lora", type=float, default=1e-4)
    parser.add_argument("--lr-head", type=float, default=3e-4)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--deadline", type=str, default="2026-12-09 12:45")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
