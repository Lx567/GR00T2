"""Autonomous End-to-End BridgeV2 Training & Validation Runner for GR00T 2.

Runs sequentially with zero idle GPU time:
  1. `prepare_bridge_v2_cache.py --stage a` (Wan 2.1 VAE latent cache over 20 shards, overlaps with Reason1 download)
  2. Waits until `weights/manifest.json` is ready (if Reason1-7B download is still finishing)
  3. `prepare_bridge_v2_cache.py --stage b` (4-bit Cosmos-Reason1-7B + official crossattn_proj text cache)
  4. `train_bridge_v2.py --resume --deadline "2026-12-09 12:45"` (Stage 2 + Stage 3 RTC overnight training)
  5. `eval_bridge_v2.py` (Full held-out Validation Future Video & Action Quality Report + MP4/PNG artifacts)
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import datetime
import subprocess
import sys
import time
from pathlib import Path


def _run_stage(cmd: list[str], log_file: Path, label: str) -> None:
    stamp = datetime.datetime.now().isoformat(timespec="seconds")
    header = f"\n==================== [{stamp}] START {label} ====================\nCMD: {' '.join(cmd)}\n"
    print(header, flush=True)
    with log_file.open("a", encoding="utf-8") as lf:
        lf.write(header)
        lf.flush()
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            lf.flush()
        rc = proc.wait()
        footer = f"\n==================== [{datetime.datetime.now().isoformat(timespec='seconds')}] END {label} (rc={rc}) ====================\n"
        print(footer, flush=True)
        lf.write(footer)
        if rc != 0:
            raise RuntimeError(f"Stage {label} exited with non-zero code {rc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Autonomous BridgeV2 Cache -> Train -> Eval pipeline.")
    parser.add_argument("--num-shards", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=1650)
    parser.add_argument("--deadline", type=str, default="2026-12-09 12:45")
    parser.add_argument(
        "--wan21-ckpt",
        type=Path,
        default=Path(
            r"C:\Users\pc\.cache\huggingface\hub\models--Wan-AI--Wan2.1-T2V-1.3B\snapshots\37ec512624d61f7aa208f7ea8140a131f93afc9a\Wan2.1_VAE.pth"
        ),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(r"C:\Users\pc\Desktop\future\gr00t\cache\bridge_v2_20shards"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(r"C:\Users\pc\Desktop\future\gr00t\outputs\bridge_v2_run1"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(r"C:\Users\pc\Desktop\future\gr00t\weights\manifest.json"),
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_file = args.output_dir / "pipeline.log"
    py = sys.executable
    val_shards = f"{args.num_shards - 2},{args.num_shards - 1}"
    train_shards = ",".join(str(i) for i in range(args.num_shards - 2))

    # Stage 1A: Immediately saturate GPU with Wan 2.1 VAE pre-encoding while Reason1-7B downloads
    _run_stage(
        [
            py, "-u", "-m", "groot2.scripts.prepare_bridge_v2_cache",
            "--stage", "a",
            "--wan21-ckpt", str(args.wan21_ckpt),
            "--cache-dir", str(args.cache_dir),
            "--manifest", str(args.manifest),
            "--num-shards", str(args.num_shards),
        ],
        log_file,
        "STAGE 1A: WAN 2.1 VAE LATENT CACHE (20 SHARDS)",
    )

    # Wait for download_official_weights.py to finish writing manifest.json (if still downloading Reason1-7B)
    wait_start = time.perf_counter()
    while not args.manifest.exists():
        msg = f"[{datetime.datetime.now().isoformat(timespec='seconds')}] Waiting for {args.manifest} (Cosmos-Reason1-7B download)..."
        print(msg, flush=True)
        with log_file.open("a", encoding="utf-8") as lf:
            lf.write(msg + "\n")
        time.sleep(30)
        if time.perf_counter() - wait_start > 7200:
            raise TimeoutError(f"Timed out waiting for {args.manifest}")

    # Stage 1B: 4-bit Cosmos-Reason1-7B + official crossattn_proj text pre-encoding
    _run_stage(
        [
            py, "-u", "-m", "groot2.scripts.prepare_bridge_v2_cache",
            "--stage", "b",
            "--cache-dir", str(args.cache_dir),
            "--manifest", str(args.manifest),
            "--num-shards", str(args.num_shards),
        ],
        log_file,
        "STAGE 1B: COSMOS-REASON1-7B TEXT CACHE",
    )

    # Stage 2: Full GR00T 2 WAM Overnight Training (hard stop at --deadline)
    _run_stage(
        [
            py, "-u", "-m", "groot2.scripts.train_bridge_v2",
            "--cache-dir", str(args.cache_dir),
            "--manifest", str(args.manifest),
            "--output-dir", str(args.output_dir),
            "--train-shards", train_shards,
            "--val-shards", val_shards,
            "--max-steps", str(args.max_steps),
            "--deadline", args.deadline,
            "--resume",
        ],
        log_file,
        "STAGE 2: TRAIN GROOT 2 BRIDGEV2 (OVERNIGHT)",
    )

    # Stage 3: Full Validation Evaluation (Future Video + Action Quality)
    _run_stage(
        [
            py, "-u", "-m", "groot2.scripts.eval_bridge_v2",
            "--cache-dir", str(args.cache_dir),
            "--manifest", str(args.manifest),
            "--output-dir", str(args.output_dir),
            "--val-shards", val_shards,
        ],
        log_file,
        "STAGE 3: EVALUATE VIDEO & ACTION QUALITY",
    )


if __name__ == "__main__":
    main()
