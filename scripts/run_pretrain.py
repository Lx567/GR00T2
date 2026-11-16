"""End-to-End CLI Runner for GR00T 2 3-Stage Pretraining Curriculum & Rank-32 LoRA Post-Training.

Executes:
  1. Consumer-Driven Data Ingestion & LanceDS Snapshot Creation
  2. Stage 1: Single-View Video Generation Pretraining (lambda_v=1.0, lambda_a=0.0)
  3. Stage 2: Multi-View Video-Action Pretraining (lambda_v=1.0, lambda_a=1.0)
  4. Stage 3: Robot-Upweighted Action Refinement + Noisy-Prefix RTC 5k-step Annealing
  5. Post-Training: Loss-Proportional Window Sampling (100 windows) + Rank-32 LoRA Fine-Tuning & Adapter Merging
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List

import torch

from groot2.configs.model_config import EmbodimentTag, GR00T2Config
from groot2.infrastructure import (
    ConsumerDrivenIngestionPipeline,
    DeterministicShardMixer,
    GR00T2ThreeStageTrainer,
    LanceDSColumnarStore,
    LossProportionalWindowSampler,
    OfflineWindowQCView,
    RawEpisodeUpload,
    StorageAdmissionController,
    TrainerConfig,
    VariableLengthSequencePacker,
)
from groot2.models.wam import GR00T2WorldActionModel


def run_pretrain_pipeline(
    preset: str = "debug",
    device: str = "cpu",
    steps_per_stage: int = 2,
) -> Dict[str, Any]:
    """Execute the full 3-stage pretraining curriculum + Rank-32 LoRA fine-tuning and return metrics."""
    torch.manual_seed(42)
    dev = torch.device(device)

    # 1. Data Ingestion + LanceDS Store + Shard Mixer + 32k Token Packer verification
    store = LanceDSColumnarStore()
    admission = StorageAdmissionController(high_watermark=16, low_watermark=4)
    ingestion = ConsumerDrivenIngestionPipeline(store=store, admission_controller=admission, max_workers=1)

    for idx in range(2):
        upload = RawEpisodeUpload(
            upload_id=f"ep_{idx}",
            embodiment="YAM",
            video=torch.rand(3, 16, 3, 112, 160),
            state=torch.randn(16, 32),
            action=torch.randn(16, 32),
        )
        ingestion.submit_upload(upload)
    ingest_stats = ingestion.process_pending(snapshot_tag="pretrain_v1")

    qc_view = OfflineWindowQCView(ingestion.store, window_length=8, stride=4)
    mixer = DeterministicShardMixer(
        sources={"human_1m": qc_view, "robot_multiview": qc_view},
        weights=DeterministicShardMixer.STAGE_DEFAULT_WEIGHTS["stage2"],
    )
    mixed_sample = mixer.sample_batch(batch_size=2, step=0)

    packer = VariableLengthSequencePacker(max_tokens=32768)
    packed_batches = packer.pack_sequences([torch.randn(256, 64), torch.randn(512, 64)])

    # 2. Initialize GR00T 2 World-Action Model & 3-Stage Trainer
    cfg = GR00T2Config.from_preset(preset=preset, variant="turbo")
    model = GR00T2WorldActionModel(cfg).to(dev)
    trainer = GR00T2ThreeStageTrainer(model, TrainerConfig.for_stage("stage1"), device=dev)

    batch = {
        "history_video": torch.randn(2, 3, 5, 3, 224, 320, device=dev),
        "future_video": torch.randn(2, 3, 4, 3, 224, 320, device=dev),
        "instructions": [
            "Pick up the green cup with the left hand",
            "Place the cup onto the saucer with the right hand",
        ],
        "state": torch.randn(2, 32, device=dev),
        "actions": torch.randn(2, 48, 32, device=dev),
        "embodiment_tag": EmbodimentTag.YAM,
    }

    stage_metrics: Dict[str, List[Dict[str, Any]]] = {
        "stage1": [],
        "stage2": [],
        "stage3": [],
        "lora": [],
    }

    # Stage 1: Single-View Video Generation Pretraining
    trainer.configure_stage("stage1")
    for _ in range(steps_per_stage):
        stage_metrics["stage1"].append(trainer.train_step(batch))

    # Stage 2: Multi-View Video-Action Pretraining
    trainer.configure_stage("stage2")
    for _ in range(steps_per_stage):
        stage_metrics["stage2"].append(trainer.train_step(batch))

    # Stage 3: Robot-Upweighted Action Refinement + Noisy-Prefix RTC Annealing
    trainer.configure_stage("stage3")
    for _ in range(steps_per_stage):
        stage_metrics["stage3"].append(trainer.train_step(batch))

    # 3. Loss-Proportional Window Sampling (100 candidate windows) + Rank-32 LoRA Post-Training
    sampler = LossProportionalWindowSampler(num_windows_per_episode=100, uniform_floor=0.10)
    synthetic_window_losses = torch.linspace(0.05, 1.50, steps=100)
    window_sample_out = sampler.sample_windows(synthetic_window_losses, num_samples=8)

    trainer.configure_stage("lora", lora_rank=32, lora_alpha=32.0)
    for _ in range(steps_per_stage):
        stage_metrics["lora"].append(trainer.train_step(batch))

    # Merge LoRA weights into base DiT backbone for zero-overhead inference
    trainer.merge_lora(unwrap_linear=True)

    return {
        "ingested_episodes": ingest_stats["promoted"],
        "snapshot_id": ingest_stats["snapshot_id"],
        "mixed_batch_size": len(mixed_sample),
        "packed_tokens": packed_batches[0].num_packed_tokens,
        "stage1_final_loss": stage_metrics["stage1"][-1]["loss"],
        "stage2_final_loss": stage_metrics["stage2"][-1]["loss"],
        "stage3_final_loss": stage_metrics["stage3"][-1]["loss"],
        "stage3_rtc_anneal": stage_metrics["stage3"][-1]["rtc_anneal_factor"],
        "lora_final_loss": stage_metrics["lora"][-1]["loss"],
        "lora_merged": bool(model.lora_merged),
        "loss_prop_sampled_windows": window_sample_out["sampled_window_starts"].tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GR00T 2 3-Stage Pretraining & LoRA Post-Training.")
    parser.add_argument("--preset", type=str, default="debug", choices=["debug", "tiny", "small", "2B"])
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--steps-per-stage", type=int, default=2)
    args = parser.parse_args()

    print("=" * 72)
    print("GR00T 2 — 3-Stage Pretraining Curriculum & Rank-32 LoRA Post-Training")
    print("=" * 72)
    summary = run_pretrain_pipeline(
        preset=args.preset,
        device=args.device,
        steps_per_stage=args.steps_per_stage,
    )
    for k, v in summary.items():
        print(f"  [Pretrain] {k}: {v}")
    print("=" * 72)
    print("3-Stage Pretraining & Rank-32 LoRA Merging completed successfully!")


if __name__ == "__main__":
    main()
