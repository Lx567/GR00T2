"""Comprehensive Validation Evaluation for GR00T 2 on BridgeV2.

Evaluates `best_val.pt` (EMA weights) on held-out unseen Validation Shards (18, 19) against:
  1. Static Last-Frame Copy (Video) & Zero-Velocity (Action) baselines.
  2. Untrained Official `nvidia/Cosmos-Predict2.5-2B` Video baseline.
  3. Fine-tuned GR00T 2 WAM across multiple denoising schedules (`2v4a`, `4v4a`, `unipc`).

Outputs:
  - Future Video Generation Quality: Latent MSE/CosSim, Pixel PSNR (dB), SSIM, Pixel L1/MSE,
    per-frame (`t+1..t+12`) curve, 4-panel MP4 comparison videos, and `filmstrip_grid.png`.
  - Action Generation Quality: Normalized & Physical-unit (mm / deg / gripper) MSE/MAE/RMSE,
    per-axis breakdown + Pearson r, Gripper Accuracy/F1, per-horizon step error (`k=1..12`),
    denoising schedule latency/accuracy comparison, `action_trajectories.png`, `action_axis_errors.png`.
  - Training curves (`training_curves.png`), JSON metrics (`eval/metrics_summary.json`),
    and Markdown report (`EVAL_REPORT.md`).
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
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter
import torch
import torch.nn.functional as F

from groot2.configs.model_config import EmbodimentTag, GR00T2Config
from groot2.data.bridge_v2 import (
    DEFAULT_BRIDGE_DATA_ROOT,
    BridgeV2LatentDataset,
    BridgeV2Normalizer,
)
from groot2.models.lora import apply_lora_to_dit
from groot2.models.vae import Wan21VAEModel
from groot2.models.wam import GR00T2WorldActionModel


DEFAULT_CACHE_DIR = Path(r"C:\Users\pc\Desktop\future\gr00t\cache\bridge_v2_20shards")
DEFAULT_MANIFEST = Path(r"C:\Users\pc\Desktop\future\gr00t\weights\manifest.json")
DEFAULT_OUT_DIR = Path(r"C:\Users\pc\Desktop\future\gr00t\outputs\bridge_v2_run1")


def compute_ssim_frame(img1: np.ndarray, img2: np.ndarray) -> float:
    """Compute Wang et al. (2004) SSIM on [H, W, 3] float32 images in [0, 1]."""
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    scores: List[float] = []
    for ch in range(img1.shape[2]):
        x = img1[..., ch].astype(np.float64)
        y = img2[..., ch].astype(np.float64)
        mu1 = gaussian_filter(x, sigma=1.5)
        mu2 = gaussian_filter(y, sigma=1.5)
        mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
        sigma1_sq = np.maximum(0.0, gaussian_filter(x * x, sigma=1.5) - mu1_sq)
        sigma2_sq = np.maximum(0.0, gaussian_filter(y * y, sigma=1.5) - mu2_sq)
        sigma12 = gaussian_filter(x * y, sigma=1.5) - mu1_mu2
        num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
        den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
        scores.append(float(np.mean(num / np.maximum(den, 1e-12))))
    return float(np.mean(scores))


def compute_psnr_frame(img1: np.ndarray, img2: np.ndarray) -> float:
    mse = float(np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 99.0
    return 10.0 * math.log10(1.0 / mse)


def _tensor_to_uint8_frames(vid: torch.Tensor) -> np.ndarray:
    """Convert `[1, 1, T, 3, H, W]`, `[1, T, 3, H, W]`, `[1, 3, T, H, W]`, or `[T, 3, H, W]` in `[-1, 1]` -> `[T, H, W, 3]` uint8 RGB."""
    t = vid.detach().float().cpu()
    if t.dim() == 6:
        t = t[0, 0]  # [T, 3, H, W]
    elif t.dim() == 5:
        t = t[0]
        if t.shape[0] == 3 and t.shape[1] != 3:
            t = t.permute(1, 0, 2, 3)  # [T, 3, H, W]
    elif t.dim() == 4 and t.shape[0] == 3 and t.shape[1] != 3:
        t = t.permute(1, 0, 2, 3)
    arr = ((t.permute(0, 2, 3, 1).numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    return arr


def _save_four_panel_mp4(
    hist_rgb: np.ndarray,
    gt_fut_rgb: np.ndarray,
    pred_fut_rgb: np.ndarray,
    out_mp4: Path,
    instruction: str,
    psnr_val: float,
    ssim_val: float,
    fps: int = 5,
) -> None:
    """Write a 4-panel comparison MP4: [Last History | GT Future | Pred Future | Error Heatmap]."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    t_fut, h, w, _ = gt_fut_rgb.shape
    pad_top = 36
    canvas_w = w * 4
    canvas_h = h + pad_top

    container = av.open(str(out_mp4), mode="w")
    stream = container.add_stream("mpeg4", rate=fps)
    stream.width = canvas_w
    stream.height = canvas_h
    stream.pix_fmt = "yuv420p"

    last_hist = hist_rgb[-1]
    labels = ["History (t0)", "GT Future", "GR00T 2 Pred", "|GT - Pred| x3"]

    for t in range(t_fut):
        gt_f = gt_fut_rgb[t]
        pr_f = pred_fut_rgb[t]
        diff = np.abs(gt_f.astype(np.float32) - pr_f.astype(np.float32)).mean(axis=-1)
        diff_u8 = np.clip(diff * 3.0, 0, 255).astype(np.uint8)
        heat_bgr = cv2.applyColorMap(diff_u8, cv2.COLORMAP_JET)
        heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)

        # Show cycling history context on left panel or t0 frame
        hist_show = hist_rgb[t % len(hist_rgb)] if t < len(hist_rgb) else last_hist
        row = np.concatenate([hist_show, gt_f, pr_f, heat_rgb], axis=1)
        canvas = np.full((canvas_h, canvas_w, 3), 24, dtype=np.uint8)
        canvas[pad_top:, :, :] = row

        title = f"t+{t+1}/{t_fut} | PSNR={psnr_val:.2f}dB SSIM={ssim_val:.3f} | {instruction[:72]}"
        cv2.putText(canvas, title, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1, cv2.LINE_AA)
        for pi, lbl in enumerate(labels):
            cv2.putText(
                canvas,
                lbl,
                (pi * w + 8, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (180, 220, 255),
                1,
                cv2.LINE_AA,
            )

        frame = av.VideoFrame.from_ndarray(canvas, format="rgb24")
        for packet in stream.encode(frame):
            container.mux(packet)

    for packet in stream.encode():
        container.mux(packet)
    container.close()


def _plot_training_curves(metrics_path: Path, out_png: Path) -> Dict[str, Any]:
    """Plot training/validation loss curves from `metrics.jsonl`."""
    if not metrics_path.exists():
        return {}
    rows = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    train_rows = [r for r in rows if "loss" in r and r.get("step", 0) > 0]
    val_rows = [r for r in rows if "val_loss" in r]
    if not train_rows and not val_rows:
        return {}

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    if train_rows:
        steps = [r["step"] for r in train_rows]
        axes[0].plot(steps, [r["loss"] for r in train_rows], label="Train Total", alpha=0.75)
        axes[1].plot(steps, [r["loss_video"] for r in train_rows], label="Train Video", alpha=0.65)
        axes[1].plot(steps, [r["loss_action"] for r in train_rows], label="Train Action", alpha=0.65)
        axes[2].plot(steps, [r.get("grad_norm", 0.0) for r in train_rows], color="tab:purple", alpha=0.75)
    if val_rows:
        vsteps = [r["step"] for r in val_rows]
        axes[0].plot(vsteps, [r["val_loss"] for r in val_rows], "o-", lw=2, label="Val Total (EMA)")
        axes[1].plot(vsteps, [r["val_loss_video"] for r in val_rows], "o-", lw=1.8, label="Val Video")
        axes[1].plot(vsteps, [r["val_loss_action"] for r in val_rows], "s--", lw=1.8, label="Val Action")

    axes[0].set_title("Total Flow-Matching Loss")
    axes[1].set_title("Video vs Action Velocity Loss")
    axes[2].set_title("Gradient Norm")
    for ax in axes:
        ax.set_xlabel("Optimizer Step")
        ax.grid(True, alpha=0.3)
    axes[0].legend()
    axes[1].legend()
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)

    summary: Dict[str, Any] = {"num_logged_steps": len(train_rows)}
    if train_rows:
        summary["final_train_loss"] = train_rows[-1]["loss"]
        summary["final_train_video_loss"] = train_rows[-1]["loss_video"]
        summary["final_train_action_loss"] = train_rows[-1]["loss_action"]
    if val_rows:
        summary["baseline_val_loss"] = val_rows[0]["val_loss"]
        summary["best_val_loss"] = min(r["val_loss"] for r in val_rows)
        summary["final_val_loss"] = val_rows[-1]["val_loss"]
        summary["baseline_val_action_loss"] = val_rows[0]["val_loss_action"]
        summary["best_val_action_loss"] = min(r["val_loss_action"] for r in val_rows)
        summary["baseline_val_video_loss"] = val_rows[0]["val_loss_video"]
        summary["best_val_video_loss"] = min(r["val_loss_video"] for r in val_rows)
    return summary


def _build_eval_model(
    cosmos_ckpt: Path,
    checkpoint_path: Optional[Path],
    wan21_ckpt: Path,
    device: torch.device,
) -> GR00T2WorldActionModel:
    """Build BF16 GR00T 2 WAM (with Wan 2.1 VAE for decoding and optional EMA fine-tuned LoRA weights)."""
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        cfg = GR00T2Config.standard_2b(
            image_height=224,
            image_width=320,
            use_crossattn_projection=False,
            max_cameras=1,
            vae_checkpoint_path=str(wan21_ckpt),
        )
        model = GR00T2WorldActionModel(cfg, load_vae=True, load_text_encoder=False)
    finally:
        torch.set_default_dtype(prev_dtype)

    model.load_cosmos_predict25_checkpoint(str(cosmos_ckpt), strict=False, map_location="cpu")
    apply_lora_to_dit(model, rank=32, alpha=32.0, target_mode="all_linear")

    if checkpoint_path is not None and checkpoint_path.exists():
        ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        param_map = dict(model.named_parameters())
        shadow = ck.get("ema_shadow") or ck.get("trainable_state_dict") or {}
        loaded = 0
        for name, val in shadow.items():
            if name in param_map:
                param_map[name].data.copy_(val.to(dtype=param_map[name].dtype))
                loaded += 1
        print(f"[eval] Loaded {loaded} EMA weights from {checkpoint_path.name} (step={ck.get('step')})", flush=True)

    model = model.to(device).eval()
    return model


@torch.no_grad()
def evaluate_all(args: argparse.Namespace) -> Dict[str, Any]:
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.90)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    cosmos_ckpt = Path(manifest["cosmos_predict25_2b_ckpt"])
    wan21_ckpt = Path(manifest["wan21_vae_ckpt"])

    out_dir = Path(args.output_dir)
    eval_dir = out_dir / "eval"
    vid_dir = eval_dir / "videos"
    plot_dir = eval_dir / "plots"
    eval_dir.mkdir(parents=True, exist_ok=True)
    vid_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    train_summary = _plot_training_curves(out_dir / "metrics.jsonl", plot_dir / "training_curves.png")

    normalizer = BridgeV2Normalizer(args.data_root / "meta" / "stats.json")
    val_shards = [int(s) for s in args.val_shards.split(",") if s.strip()]
    n_vid_eval = 4 if args.smoke_test else args.num_video_eval
    n_act_eval = 8 if args.smoke_test else args.num_action_eval
    n_mp4_save = 2 if args.smoke_test else 12

    val_ds_full = BridgeV2LatentDataset(
        cache_dir=args.cache_dir,
        shard_ids=val_shards,
        normalizer=normalizer,
        mode="val",
        max_samples=max(n_vid_eval, n_act_eval),
    )
    print(f"[eval] Loaded {len(val_ds_full)} unseen validation episodes from shards {val_shards}", flush=True)

    # 1. Baseline: Untrained official Cosmos-Predict2.5-2B on video subset
    untrained_psnr: List[float] = []
    untrained_ssim: List[float] = []
    untrained_lat_mse: List[float] = []
    if not args.skip_untrained_baseline:
        print("[eval] Measuring untrained official Cosmos-Predict2.5-2B baseline ...", flush=True)
        base_model = _build_eval_model(cosmos_ckpt, None, wan21_ckpt, device=device)
        empty_emb = val_ds_full.text_embs[val_ds_full.empty_text_idx : val_ds_full.empty_text_idx + 1].to(device=device, dtype=torch.bfloat16)
        empty_mask = val_ds_full.text_masks[val_ds_full.empty_text_idx : val_ds_full.empty_text_idx + 1].to(device=device, dtype=torch.bool)
        for idx in range(min(16, n_vid_eval)):
            s = val_ds_full[idx]
            z_h = s["z_hist"].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
            z_f_gt = s["z_fut"].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
            st = s["state"].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
            h_txt = s["h_text"].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
            t_m = s["text_mask"].unsqueeze(0).to(device=device, dtype=torch.bool)

            torch.manual_seed(42 + idx)
            res = base_model.sample_actions_and_video(
                history_video=z_h,
                state=st,
                instructions=h_txt,
                text_attention_mask=t_m,
                embodiment_tag=EmbodimentTag.BRIDGE_WIDOWX,
                solver_schedule="unipc",
                num_inference_steps=10,
                guidance_scale=3.0 if not args.smoke_test else 0.0,
                uncond_instructions=empty_emb,
                uncond_text_attention_mask=empty_mask,
                decode_video=True,
                num_future_latent_frames=3,
                action_horizon=12,
                causal_history_decode=True,
            )
            z_pred = res["video_latents"]
            untrained_lat_mse.append(float(F.mse_loss(z_pred.float(), z_f_gt.float()).item()))
            gt_joint = base_model.vae.decode_latents(torch.cat([z_h, z_f_gt], dim=2), bypass=False)
            t_hpix = base_model.vae.compute_pixel_frames(2)
            gt_fut = _tensor_to_uint8_frames(gt_joint[:, :, t_hpix:]).astype(np.float32) / 255.0
            pr_fut = _tensor_to_uint8_frames(res["predicted_video"]).astype(np.float32) / 255.0
            untrained_psnr.append(float(np.mean([compute_psnr_frame(gt_fut[t], pr_fut[t]) for t in range(12)])))
            untrained_ssim.append(float(np.mean([compute_ssim_frame(gt_fut[t], pr_fut[t]) for t in range(12)])))
        del base_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 2. Load Fine-Tuned EMA GR00T 2 Model
    ckpt_path = args.checkpoint or (out_dir / "checkpoints" / "best_val.pt")
    if not ckpt_path.exists():
        ckpt_path = out_dir / "checkpoints" / "latest.pt"
    model = _build_eval_model(cosmos_ckpt, ckpt_path, wan21_ckpt, device=device)
    empty_emb = val_ds_full.text_embs[val_ds_full.empty_text_idx : val_ds_full.empty_text_idx + 1].to(device=device, dtype=torch.bfloat16)
    empty_mask = val_ds_full.text_masks[val_ds_full.empty_text_idx : val_ds_full.empty_text_idx + 1].to(device=device, dtype=torch.bool)

    # 3. Evaluate Future Video Generation Quality
    print(f"[eval] Evaluating Future Video Generation on {min(n_vid_eval, len(val_ds_full))} unseen clips ...", flush=True)
    psnr_list, ssim_list, l1_list, lat_mse_list, lat_cos_list = [], [], [], [], []
    copy_psnr_list, copy_ssim_list = [], []
    per_frame_psnr = np.zeros(12, dtype=np.float64)
    per_frame_ssim = np.zeros(12, dtype=np.float64)
    filmstrip_samples: List[Tuple[str, np.ndarray, np.ndarray, float]] = []

    vid_n = min(n_vid_eval, len(val_ds_full))
    t_hpix = model.vae.compute_pixel_frames(2)

    for idx in range(vid_n):
        s = val_ds_full[idx]
        z_h = s["z_hist"].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
        z_f_gt = s["z_fut"].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
        st = s["state"].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
        h_txt = s["h_text"].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
        t_m = s["text_mask"].unsqueeze(0).to(device=device, dtype=torch.bool)

        torch.manual_seed(2026 + idx)
        res = model.sample_actions_and_video(
            history_video=z_h,
            state=st,
            instructions=h_txt,
            text_attention_mask=t_m,
            embodiment_tag=EmbodimentTag.BRIDGE_WIDOWX,
            solver_schedule="unipc",
            num_inference_steps=10,
            guidance_scale=3.0 if not args.smoke_test else 0.0,
            uncond_instructions=empty_emb,
            uncond_text_attention_mask=empty_mask,
            decode_video=True,
            num_future_latent_frames=3,
            action_horizon=12,
            causal_history_decode=True,
        )
        z_pred = res["video_latents"]
        lat_mse_list.append(float(F.mse_loss(z_pred.float(), z_f_gt.float()).item()))
        cos = F.cosine_similarity(z_pred.float().flatten(), z_f_gt.float().flatten(), dim=0).item()
        lat_cos_list.append(float(cos))

        gt_joint = model.vae.decode_latents(torch.cat([z_h, z_f_gt], dim=2), bypass=False)
        hist_u8 = _tensor_to_uint8_frames(gt_joint[:, :, :t_hpix])
        gt_u8 = _tensor_to_uint8_frames(gt_joint[:, :, t_hpix:])
        pr_u8 = _tensor_to_uint8_frames(res["predicted_video"])

        gt_01 = gt_u8.astype(np.float32) / 255.0
        pr_01 = pr_u8.astype(np.float32) / 255.0
        copy_01 = np.repeat(hist_u8[-1:].astype(np.float32) / 255.0, len(gt_01), axis=0)

        ep_psnr = [compute_psnr_frame(gt_01[t], pr_01[t]) for t in range(12)]
        ep_ssim = [compute_ssim_frame(gt_01[t], pr_01[t]) for t in range(12)]
        per_frame_psnr += np.array(ep_psnr)
        per_frame_ssim += np.array(ep_ssim)
        psnr_list.append(float(np.mean(ep_psnr)))
        ssim_list.append(float(np.mean(ep_ssim)))
        l1_list.append(float(np.mean(np.abs(gt_01 - pr_01))))

        copy_psnr_list.append(float(np.mean([compute_psnr_frame(gt_01[t], copy_01[t]) for t in range(12)])))
        copy_ssim_list.append(float(np.mean([compute_ssim_frame(gt_01[t], copy_01[t]) for t in range(12)])))

        if idx < n_mp4_save:
            mp4_out = vid_dir / f"ep_{s['episode_index']:05d}_compare.mp4"
            _save_four_panel_mp4(
                hist_rgb=hist_u8,
                gt_fut_rgb=gt_u8,
                pred_fut_rgb=pr_u8,
                out_mp4=mp4_out,
                instruction=s["instruction"],
                psnr_val=psnr_list[-1],
                ssim_val=ssim_list[-1],
            )
            if len(filmstrip_samples) < 4:
                filmstrip_samples.append((s["instruction"], gt_u8, pr_u8, psnr_list[-1]))

    per_frame_psnr /= max(vid_n, 1)
    per_frame_ssim /= max(vid_n, 1)

    # Plot filmstrip grid
    if filmstrip_samples:
        key_idx = [0, 2, 5, 8, 11]
        nrows = len(filmstrip_samples) * 2
        fig, axes = plt.subplots(nrows, len(key_idx), figsize=(15, 2.3 * nrows))
        for si, (inst, gt_u8, pr_u8, p_val) in enumerate(filmstrip_samples):
            for ki, f_idx in enumerate(key_idx):
                ax_g = axes[2 * si, ki]
                ax_p = axes[2 * si + 1, ki]
                ax_g.imshow(gt_u8[f_idx])
                ax_p.imshow(pr_u8[f_idx])
                ax_g.axis("off")
                ax_p.axis("off")
                if si == 0:
                    ax_g.set_title(f"t+{f_idx+1} ({(f_idx+1)*0.2:.1f}s)")
                if ki == 0:
                    ax_g.text(4, 18, f"GT: {inst[:36]}", color="white", fontsize=8, bbox=dict(facecolor="black", alpha=0.6))
                    ax_p.text(4, 18, f"Pred (PSNR {p_val:.2f}dB)", color="yellow", fontsize=8, bbox=dict(facecolor="black", alpha=0.6))
        fig.tight_layout()
        fig.savefig(vid_dir / "filmstrip_grid.png", dpi=150)
        plt.close(fig)

    # Plot per-frame video metrics
    fig, ax1 = plt.subplots(figsize=(8, 4.2))
    frames_x = np.arange(1, 13)
    ax1.plot(frames_x, per_frame_psnr, "o-", color="tab:blue", label="PSNR (dB)")
    ax1.set_xlabel("Future Frame Index (5 Hz)")
    ax1.set_ylabel("PSNR (dB)", color="tab:blue")
    ax1.grid(True, alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(frames_x, per_frame_ssim, "s--", color="tab:orange", label="SSIM")
    ax2.set_ylabel("SSIM", color="tab:orange")
    plt.title("Future Video Generation Quality vs Horizon (t+1 .. t+12)")
    fig.tight_layout()
    fig.savefig(plot_dir / "video_per_frame_metrics.png", dpi=160)
    plt.close(fig)

    # 4. Evaluate Action Generation Quality across Denoising Schedules
    schedules = [("2v4a", 4), ("4v4a", 4), ("unipc", 10)]
    act_n = min(n_act_eval, len(val_ds_full))
    print(f"[eval] Evaluating Action Generation on {act_n} unseen windows across {schedules} ...", flush=True)

    schedule_metrics: Dict[str, Any] = {}
    best_preds_phys: Optional[np.ndarray] = None
    gt_all_phys: Optional[np.ndarray] = None
    gt_all_norm: Optional[np.ndarray] = None
    best_preds_norm: Optional[np.ndarray] = None
    sample_instructions: List[str] = []

    for sched_name, n_steps in schedules:
        pred_norm_list, gt_norm_list = [], []
        pred_phys_list, gt_phys_list = [], []
        latencies_ms: List[float] = []

        for idx in range(act_n):
            s = val_ds_full[idx]
            z_h = s["z_hist"].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
            st = s["state"].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
            h_txt = s["h_text"].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
            t_m = s["text_mask"].unsqueeze(0).to(device=device, dtype=torch.bool)

            if idx == 0 and sched_name == "2v4a":
                # warmup CUDA kernels
                _ = model.sample_actions_and_video(
                    history_video=z_h,
                    state=st,
                    instructions=h_txt,
                    text_attention_mask=t_m,
                    embodiment_tag=EmbodimentTag.BRIDGE_WIDOWX,
                    solver_schedule=sched_name,
                    decode_video=False,
                    num_future_latent_frames=3,
                    action_horizon=12,
                )

            torch.manual_seed(3000 + idx)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            res = model.sample_actions_and_video(
                history_video=z_h,
                state=st,
                instructions=h_txt,
                text_attention_mask=t_m,
                embodiment_tag=EmbodimentTag.BRIDGE_WIDOWX,
                solver_schedule=sched_name,
                num_inference_steps=n_steps,
                decode_video=False,
                num_future_latent_frames=3,
                action_horizon=12,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            p_norm = res["actions"][0].float().cpu()
            g_norm = s["actions"].float().cpu()
            p_phys = normalizer.denormalize_action(p_norm)
            g_phys = s["raw_actions"].float().cpu()

            pred_norm_list.append(p_norm.numpy())
            gt_norm_list.append(g_norm.numpy())
            pred_phys_list.append(p_phys.numpy())
            gt_phys_list.append(g_phys.numpy())
            if sched_name == "2v4a" and len(sample_instructions) < 8:
                sample_instructions.append(s["instruction"])

        pn = np.stack(pred_norm_list, axis=0)  # [N, 12, 7]
        gn = np.stack(gt_norm_list, axis=0)
        pp = np.stack(pred_phys_list, axis=0)
        gp = np.stack(gt_phys_list, axis=0)

        norm_mse = float(np.mean((pn - gn) ** 2))
        norm_mae = float(np.mean(np.abs(pn - gn)))
        phys_mae = np.mean(np.abs(pp - gp), axis=(0, 1))
        phys_rmse = np.sqrt(np.mean((pp - gp) ** 2, axis=(0, 1)))
        pos_l2_mm = float(np.mean(np.linalg.norm((pp[..., :3] - gp[..., :3]) * 1000.0, axis=-1)))
        rot_l1_deg = float(np.mean(np.abs(np.rad2deg(pp[..., 3:6] - gp[..., 3:6]))))
        grip_acc = float(np.mean((pp[..., 6] > 0.5) == (gp[..., 6] > 0.5)))

        schedule_metrics[sched_name] = {
            "norm_mse": round(norm_mse, 5),
            "norm_mae": round(norm_mae, 5),
            "pos_l2_mm": round(pos_l2_mm, 3),
            "rot_mae_deg": round(rot_l1_deg, 3),
            "gripper_acc": round(grip_acc, 4),
            "latency_ms_mean": round(float(np.mean(latencies_ms)), 1),
            "per_axis_phys_mae": [round(float(x), 5) for x in phys_mae],
            "per_axis_phys_rmse": [round(float(x), 5) for x in phys_rmse],
        }

        if sched_name == "2v4a":
            best_preds_phys = pp
            gt_all_phys = gp
            best_preds_norm = pn
            gt_all_norm = gn

    assert best_preds_phys is not None and gt_all_phys is not None
    assert best_preds_norm is not None and gt_all_norm is not None

    zero_norm_mse = float(np.mean((0.0 - gt_all_norm) ** 2))
    zero_pos_l2_mm = float(np.mean(np.linalg.norm((0.0 - gt_all_phys[..., :3]) * 1000.0, axis=-1)))
    zero_rot_deg = float(np.mean(np.abs(np.rad2deg(gt_all_phys[..., 3:6]))))

    # Plot action trajectories (first 4 episodes, 7 DoFs)
    dof_names = ["dx (m)", "dy (m)", "dz (m)", "droll (rad)", "dpitch (rad)", "dyaw (rad)", "gripper"]
    fig, axes = plt.subplots(4, 7, figsize=(18, 9.5), sharex=True)
    steps_x = np.arange(1, 13)
    for row in range(min(4, len(best_preds_phys))):
        for col in range(7):
            ax = axes[row, col]
            ax.plot(steps_x, gt_all_phys[row, :, col], "k-o", ms=3, lw=1.5, label="GT")
            ax.plot(steps_x, best_preds_phys[row, :, col], "r--s", ms=3, lw=1.4, label="GR00T 2")
            if row == 0:
                ax.set_title(dof_names[col], fontsize=9)
            if col == 0:
                ax.set_ylabel(f"Ep {row}", fontsize=8)
            ax.grid(True, alpha=0.25)
    axes[0, -1].legend(fontsize=8)
    fig.suptitle("Validation Action Chunk Predictions vs Ground Truth (2v4a, Physical Units)", fontsize=12)
    fig.tight_layout()
    fig.savefig(plot_dir / "action_trajectories.png", dpi=150)
    plt.close(fig)

    # Plot per-horizon error & per-axis correlation
    per_step_mae = np.mean(np.abs(best_preds_norm - gt_all_norm), axis=(0, 2))
    per_axis_r = []
    for d in range(7):
        x = gt_all_phys[..., d].flatten()
        y = best_preds_phys[..., d].flatten()
        if np.std(x) > 1e-8 and np.std(y) > 1e-8:
            per_axis_r.append(float(np.corrcoef(x, y)[0, 1]))
        else:
            per_axis_r.append(0.0)

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12, 4.2))
    ax_l.plot(steps_x, per_step_mae, "o-", lw=2)
    ax_l.set_title("Action Normalized MAE vs Horizon Step (k=1..12)")
    ax_l.set_xlabel("Action Step k")
    ax_l.set_ylabel("Normalized MAE")
    ax_l.grid(True, alpha=0.3)

    ax_r.bar(dof_names, per_axis_r, color="teal")
    ax_r.set_title("Per-Axis Pearson Correlation (r) on Val Set")
    ax_r.set_ylabel("Pearson r")
    ax_r.tick_params(axis="x", rotation=25)
    ax_r.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_dir / "action_axis_errors.png", dpi=160)
    plt.close(fig)

    summary: Dict[str, Any] = {
        "training": train_summary,
        "video_generation": {
            "num_eval_clips": vid_n,
            "groot2_psnr_db": round(float(np.mean(psnr_list)), 3),
            "groot2_ssim": round(float(np.mean(ssim_list)), 4),
            "groot2_pixel_l1": round(float(np.mean(l1_list)), 4),
            "groot2_latent_mse": round(float(np.mean(lat_mse_list)), 5),
            "groot2_latent_cossim": round(float(np.mean(lat_cos_list)), 4),
            "copy_last_frame_psnr_db": round(float(np.mean(copy_psnr_list)), 3),
            "copy_last_frame_ssim": round(float(np.mean(copy_ssim_list)), 4),
            "untrained_cosmos_psnr_db": round(float(np.mean(untrained_psnr)), 3) if untrained_psnr else None,
            "untrained_cosmos_ssim": round(float(np.mean(untrained_ssim)), 4) if untrained_ssim else None,
            "untrained_cosmos_latent_mse": round(float(np.mean(untrained_lat_mse)), 5) if untrained_lat_mse else None,
            "per_frame_psnr_db": [round(float(x), 3) for x in per_frame_psnr],
            "per_frame_ssim": [round(float(x), 4) for x in per_frame_ssim],
        },
        "action_generation": {
            "num_eval_windows": act_n,
            "schedules": schedule_metrics,
            "zero_motion_baseline": {
                "norm_mse": round(zero_norm_mse, 5),
                "pos_l2_mm": round(zero_pos_l2_mm, 3),
                "rot_mae_deg": round(zero_rot_deg, 3),
            },
            "per_axis_pearson_r_2v4a": [round(r, 4) for r in per_axis_r],
            "per_horizon_norm_mae_2v4a": [round(float(v), 5) for v in per_step_mae],
        },
    }

    _summary_path = eval_dir / "metrics_summary.json"
    _summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write concise Markdown Evaluation Report
    vg = summary["video_generation"]
    ag = summary["action_generation"]
    s2v4a = ag["schedules"]["2v4a"]
    s4v4a = ag["schedules"]["4v4a"]
    sunipc = ag["schedules"]["unipc"]
    zb = ag["zero_motion_baseline"]

    md_lines = [
        "# GR00T 2 (Cosmos-Predict2.5-2B + Wan 2.1 VAE + Cosmos-Reason1-7B) BridgeV2 Evaluation Report",
        "",
        "## 1. Training & Validation Convergence",
        f"- Logged optimizer steps: **{train_summary.get('num_logged_steps', 0)}**",
        f"- Baseline Val Loss (step 0): **{train_summary.get('baseline_val_loss', 'N/A')}**",
        f"- Best Val Loss (EMA): **{train_summary.get('best_val_loss', 'N/A')}**",
        "",
        "## 2. Validation Future Video Generation Quality (Unseen Shards 18-19, 12 Future Frames @ 5 Hz)",
        "",
        "| Model / Baseline | Latent MSE ↓ | Pixel L1 ↓ | PSNR (dB) ↑ | SSIM ↑ |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| Copy Last History Frame | — | — | {vg['copy_last_frame_psnr_db']} | {vg['copy_last_frame_ssim']} |",
        f"| Untrained Official Cosmos-Predict2.5-2B | {vg['untrained_cosmos_latent_mse']} | — | {vg['untrained_cosmos_psnr_db']} | {vg['untrained_cosmos_ssim']} |",
        f"| **GR00T 2 Fine-Tuned (EMA)** | **{vg['groot2_latent_mse']}** | **{vg['groot2_pixel_l1']}** | **{vg['groot2_psnr_db']}** | **{vg['groot2_ssim']}** |",
        "",
        f"- Latent Cosine Similarity: **{vg['groot2_latent_cossim']}**",
        f"- Visual artifacts: `eval/videos/filmstrip_grid.png` and `{min(n_mp4_save, vid_n)}` side-by-side MP4s in `eval/videos/`.",
        "",
        "## 3. Validation Action Generation Quality (7-DoF WidowX, H=12 Steps)",
        "",
        "| Policy / Schedule | Norm MSE ↓ | Norm MAE ↓ | Pos Error (mm) ↓ | Rot MAE (deg) ↓ | Gripper Acc ↑ | Latency (ms/chunk) ↓ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| Zero-Motion Baseline | {zb['norm_mse']} | — | {zb['pos_l2_mm']} | {zb['rot_mae_deg']} | — | — |",
        f"| GR00T 2 `2v4a` (K/V Cached) | {s2v4a['norm_mse']} | {s2v4a['norm_mae']} | {s2v4a['pos_l2_mm']} | {s2v4a['rot_mae_deg']} | {s2v4a['gripper_acc']} | {s2v4a['latency_ms_mean']} |",
        f"| GR00T 2 `4v4a` (Joint Euler) | {s4v4a['norm_mse']} | {s4v4a['norm_mae']} | {s4v4a['pos_l2_mm']} | {s4v4a['rot_mae_deg']} | {s4v4a['gripper_acc']} | {s4v4a['latency_ms_mean']} |",
        f"| GR00T 2 `unipc-10` | {sunipc['norm_mse']} | {sunipc['norm_mae']} | {sunipc['pos_l2_mm']} | {sunipc['rot_mae_deg']} | {sunipc['gripper_acc']} | {sunipc['latency_ms_mean']} |",
        "",
        f"- Per-Axis Pearson $r$ (`dx, dy, dz, dr, dp, dy, gripper`): `{ag['per_axis_pearson_r_2v4a']}`",
        "- Plots: `eval/plots/training_curves.png`, `eval/plots/video_per_frame_metrics.png`, `eval/plots/action_trajectories.png`, `eval/plots/action_axis_errors.png`.",
    ]
    report_path = out_dir / "EVAL_REPORT.md"
    report_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[eval done] Saved {report_path} and {_summary_path}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained GR00T 2 on BridgeV2 validation shards.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_BRIDGE_DATA_ROOT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--val-shards", type=str, default="18,19")
    parser.add_argument("--num-video-eval", type=int, default=64)
    parser.add_argument("--num-action-eval", type=int, default=256)
    parser.add_argument("--skip-untrained-baseline", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    evaluate_all(args)


if __name__ == "__main__":
    main()
