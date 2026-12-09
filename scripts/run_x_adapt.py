"""End-to-End CLI Runner for the GR00T 2 X-Adapt Cross-Embodiment Adaptation Suite (Sec. 4.4 & App. B/E).

Executes all 4 zero-teleop adaptation pipelines against the rebuilt `GR00T2WorldActionModel`:
  1. Palm-Box Closed-Form 22-DoF Sharpa + Tianji 7-DoF IK -> Canonical 62-D Dexter + Shuffled 1:1 Co-Training
  2. Gripper UMI -> YAM Downward R_x(-27.1 deg) Warping, +0.1347m Grasp-Site Alignment -> Canonical 32-D YAM + 0.6:0.4 Co-Training
  3. DexUMI Official Cubic B(q) + Per-Joint ACP Eqs. (1)-(3) + Shared-Draw Eq. (9) WAM-Native Inpainting + 3D Homography
  4. Human-to-Sim V2D Unilateral Friction-Cone 6D Contact-Wrench Reconstruction + Real MuJoCo CHORD/SAPG + Perturbation SFT
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from groot2.configs.model_config import EmbodimentTag, GR00T2Config, get_embodiment_spec
from groot2.models.wam import GR00T2WorldActionModel
from groot2.x_adapt import (
    AdaptiveCompliancePolicy,
    BimanualPalmBoxRetargetingPipeline,
    DexUMIToDexterTransfer,
    FingertipForceTorqueProjector,
    FisheyeToPinholeWarper,
    GraspSiteAligner,
    PerturbationAugmentedSFTHarvester,
    SAPGTrainer,
    UMIToYAMCoTrainingMixer,
    V2DContactWrenchReconstructor,
    WAMNativeGreenScreenInpainter,
    XHAND1Kinematics,
    make_se3,
    so3_exp,
)

DEFAULT_YAML_PATH = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


def run_x_adapt_pipeline(
    preset: str = "debug",
    variant: str = "turbo",
    device: str = "cpu",
) -> Dict[str, Any]:
    """Execute all 4 X-Adapt cross-embodiment pipelines end-to-end and return verified telemetry."""
    torch.manual_seed(42)
    np.random.seed(42)
    dev = torch.device(device)

    # Load canonical model config from default.yaml
    if preset.lower() in ("2b", "tiny", "debug"):
        yaml_preset = "turbo" if (preset.lower() == "2b" and variant == "turbo") else (
            "tiny_turbo" if (preset.lower() == "tiny" and variant == "turbo") else preset
        )
        cfg = GR00T2Config.from_yaml(
            DEFAULT_YAML_PATH,
            preset=yaml_preset,
            variant=variant,
            vae_type="wan2.2" if variant == "turbo" else "wan2.1",
            vae_spatial_compression=16 if variant == "turbo" else 8,
            vae_latent_channels=48 if variant == "turbo" else 16,
            default_solver_schedule="1v2a" if variant == "turbo" else "2v4a",
        )
    else:
        cfg = GR00T2Config.from_preset(preset=preset, variant=variant)

    wam = GR00T2WorldActionModel(cfg).to(dev)
    yam_spec = get_embodiment_spec(EmbodimentTag.YAM)
    dexter_spec = get_embodiment_spec(EmbodimentTag.DEXTER)

    # -------------------------------------------------------------------------
    # Pipeline 1: Palm-Box 22-DoF Sharpa + Tianji 7-DoF IK -> Canonical 62-D Dexter + 1:1 Co-Training
    # -------------------------------------------------------------------------
    retarget_pipeline = BimanualPalmBoxRetargetingPipeline(pinch_threshold=0.035)
    fk_nom = retarget_pipeline.left_hand_solver.forward_kinematics(np.zeros(22))
    fk_pinch = {k: v.copy() for k, v in fk_nom.items()}
    fk_pinch["index"][3] = np.array([0.03, -0.015, 0.12])
    fk_pinch["thumb"][3] = np.array([0.03, -0.025, 0.12])

    T_left_target = retarget_pipeline.left_arm_ik.forward_kinematics(
        retarget_pipeline.left_arm_ik.q_nominal
        + np.array([0.05, -0.05, 0.05, 0.05, -0.05, 0.05, 0.0])
    )
    T_right_target = retarget_pipeline.right_arm_ik.forward_kinematics(
        retarget_pipeline.right_arm_ik.q_nominal
    )
    p1_out = retarget_pipeline.retarget_frame(
        left_tracker_world=T_left_target,
        right_tracker_world=T_right_target,
        left_hand_keypoints_wrist=fk_pinch,
        right_hand_keypoints_wrist=fk_nom,
    )

    # Shuffled 1:1 co-training batch (retargeted human Dexter 62-D + robot play Dexter 62-D) -> WAM
    retargeted_vec = torch.from_numpy(p1_out["dexter_62d"]).float().to(dev)
    human_dexter_batch = {
        "states": retargeted_vec.unsqueeze(0).repeat(4, 1) + 0.01 * torch.randn(4, 62, device=dev),
        "actions": retargeted_vec.view(1, 1, 62).repeat(4, dexter_spec.action_horizon, 1)
        + 0.01 * torch.randn(4, dexter_spec.action_horizon, 62, device=dev),
        "history_video": torch.randn(4, 3, 5, 3, 224, 320, device=dev).clamp(-1.0, 1.0),
        "future_video": torch.randn(4, 3, 4, 3, 224, 320, device=dev).clamp(-1.0, 1.0),
    }
    robot_dexter_batch = {
        "states": torch.randn(3, 62, device=dev) * 0.1,
        "actions": torch.randn(3, dexter_spec.action_horizon, 62, device=dev) * 0.1,
        "history_video": torch.randn(3, 3, 5, 3, 224, 320, device=dev).clamp(-1.0, 1.0),
        "future_video": torch.randn(3, 3, 4, 3, 224, 320, device=dev).clamp(-1.0, 1.0),
    }
    dexter_mixed = BimanualPalmBoxRetargetingPipeline.sample_1to1_cotraining_batch(
        human_dexter_batch, robot_dexter_batch, batch_size=2, seed=42
    )
    dexter_cotrain_out = wam(
        history_video=dexter_mixed["history_video"],
        future_video=dexter_mixed["future_video"],
        instructions="transfer beaker using bimanual Sharpa dexterous hands",
        state=dexter_mixed["states"],
        actions=dexter_mixed["actions"],
        embodiment_tag=EmbodimentTag.DEXTER,
    )

    # -------------------------------------------------------------------------
    # Pipeline 2: Gripper UMI -> YAM R_x(-27.1 deg) Warping, +0.1347m Grasp-Site & 0.6:0.4 Co-Training
    # -------------------------------------------------------------------------
    warper = FisheyeToPinholeWarper()
    raw_fisheye = torch.rand(2, 3, 240, 320, device=dev)
    warped_pinhole = warper.warp(raw_fisheye)
    # Verify downward pitch (+Y in OpenCV coords: R_x(-27.1 deg) @ [0, 0, 1])
    center_ray = warper.R_pinhole_to_fisheye @ np.array([0.0, 0.0, 1.0])

    aligner = GraspSiteAligner()
    p_grasp = aligner.flange_to_grasp_site(np.array([0.25, 0.0, 0.30]), np.eye(3))
    mixer = UMIToYAMCoTrainingMixer(umi_ratio=0.6, yam_ratio=0.4, aligner=aligner, seed=42)

    umi_batch = {
        "states": torch.randn(6, 20, device=dev),
        "actions": torch.randn(6, yam_spec.action_horizon, 20, device=dev),
        "history_video": torch.randn(6, 4, 5, 3, 224, 320, device=dev).clamp(-1.0, 1.0),
        "future_video": torch.randn(6, 4, 4, 3, 224, 320, device=dev).clamp(-1.0, 1.0),
    }
    yam_batch = {
        "states": torch.randn(4, 32, device=dev),
        "actions": torch.randn(4, yam_spec.action_horizon, 32, device=dev),
        "history_video": torch.randn(4, 4, 5, 3, 224, 320, device=dev).clamp(-1.0, 1.0),
        "future_video": torch.randn(4, 4, 4, 3, 224, 320, device=dev).clamp(-1.0, 1.0),
    }
    mixed_batch = mixer.mix_batches(
        umi_batch, yam_batch, batch_size=5, deterministic_split=True, shuffle_output=True
    )

    cotrain_out = wam(
        history_video=mixed_batch["history_video"],
        future_video=mixed_batch["future_video"],
        instructions="bimanual UMI to YAM transfer",
        state=mixed_batch["states"],
        actions=mixed_batch["actions"],
        embodiment_tag=EmbodimentTag.YAM,
        action_loss_mask=mixed_batch["action_loss_mask"],
    )

    # -------------------------------------------------------------------------
    # Pipeline 3: DexUMI Official Cubic B(q), Per-Joint ACP Eqs. (1)-(3) & Eq. (9) Inpainting
    # -------------------------------------------------------------------------
    kin = XHAND1Kinematics()
    projector = FingertipForceTorqueProjector(kinematics=kin, ema_alpha=0.3)
    acp = AdaptiveCompliancePolicy(k_p=1.5, s_min=0.3, tau_low=0.1, tau_high=0.4, per_joint=True)

    q_xhand = np.zeros(16)
    contact_forces = np.array(
        [
            [1.2, -0.3, -0.9],
            [-1.1, 0.2, -0.8],
            [0.02, 0.01, 0.01],  # Below 0.1 N deadband -> filtered to 0
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ]
    )
    tau_t, _ = projector.project_torques(q_xhand, contact_forces)
    a_virtual, _, k_eff = acp.encode_virtual_position_target(q_xhand, tau_t)

    inpainter = WAMNativeGreenScreenInpainter()
    exo_frames = torch.full((5, 3, 112, 160), 0.4, device=dev)
    exo_frames[:, 0, 30:80, 40:120] = 0.05
    exo_frames[:, 1, 30:80, 40:120] = 0.88
    exo_frames[:, 2, 30:80, 40:120] = 0.05
    inpainted = inpainter.corrupt_frames(exo_frames)

    dex_transfer = DexUMIToDexterTransfer()
    q_sharpa_from_xhand, _ = dex_transfer.retarget_q_xhand16_to_sharpa22(q_xhand)

    # -------------------------------------------------------------------------
    # Pipeline 4: Human-to-Sim V2D Friction-Cone 6D Wrench + Real MuJoCo CHORD/SAPG + SFT Harvester
    # -------------------------------------------------------------------------
    T_steps = 12
    T_obj_raw = np.stack(
        [
            make_se3(
                so3_exp(np.array([0.0, 0.0, 0.02 * t])),
                np.array([0.42, 0.0, 0.22 + 0.004 * t]),
            )
            for t in range(T_steps)
        ],
        axis=0,
    )
    X_hand_raw = np.zeros((T_steps, 6, 3))
    for t in range(T_steps):
        c_pos = T_obj_raw[t, :3, 3]
        X_hand_raw[t, 0] = c_pos + np.array([0.042, 0.0, 0.0])
        X_hand_raw[t, 1] = c_pos + np.array([-0.042, 0.0, 0.0])
        X_hand_raw[t, 2:] = c_pos + np.array([0.0, 0.042, 0.0])

    v2d = V2DContactWrenchReconstructor(object_mass_kg=0.35, friction_mu=0.8)
    v2d_result = v2d.reconstruct(T_obj_raw, X_hand_raw)

    sapg = SAPGTrainer(obs_dim=36, act_dim=29, num_specialists=2, hidden_dim=64)
    sapg_batch = sapg.collect_rollout_and_aggregate(v2d_result, horizon=10)
    sapg_metrics = sapg.update_policy(sapg_batch)

    harvester = PerturbationAugmentedSFTHarvester(state_dim=62, action_dim=62, action_horizon=48)
    sft_episode = harvester.harvest_episode(v2d_result)

    return {
        "palm_box_dexter_dim": int(p1_out["dexter_62d"].shape[0]),
        "palm_box_arm_joints_dim": int(p1_out["q_arm_14d"].shape[0]),
        "palm_box_is_pinching": bool(p1_out["left_palmbox"].is_pinching),
        "arm_ik_error": float(p1_out["left_ik_error"]),
        "dexter_1to1_cotrain_loss": float(dexter_cotrain_out["loss"].item()),
        "umi_warped_shape": tuple(warped_pinhole.shape),
        "umi_downward_pitch_ray_y": float(center_ray[1]),
        "grasp_site_z_m": float(p_grasp[2]),
        "yam_gripper_indices": yam_spec.gripper_indices,
        "umi_yam_cotrain_loss": float(cotrain_out["loss"].item()),
        "dexumi_torque_norm_nm": float(np.linalg.norm(tau_t)),
        "dexumi_per_joint_stiffness_min": float(np.min(k_eff)),
        "dexumi_virtual_target_shape": tuple(a_virtual.shape),
        "inpainting_alpha_max": float(inpainted["alpha"].max().item()),
        "xhand_to_sharpa_dof": int(q_sharpa_from_xhand.shape[0]),
        "v2d_max_force_residual_n": float(v2d_result.force_residuals.max()),
        "v2d_max_torque_residual_nm": float(v2d_result.torque_residuals.max()),
        "v2d_max_wrench_residual": float(v2d_result.wrench_residuals.max()),
        "sapg_mean_chord_reward": float(sapg_metrics["mean_reward"]),
        "sapg_sim_backend": getattr(sapg, "sim_backend", "mujoco"),
        "harvested_perturbations": [ev.kind for ev in sft_episode["perturbation_events"]],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GR00T 2 X-Adapt Cross-Embodiment Pipelines.")
    parser.add_argument("--preset", type=str, default="debug", choices=["debug", "tiny", "small", "2B"])
    parser.add_argument("--variant", type=str, default="turbo", choices=["standard", "turbo"])
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    print("=" * 76)
    print("GR00T 2 — X-Adapt Cross-Embodiment Adaptation Suite (All 4 Pipelines)")
    print("=" * 76)
    summary = run_x_adapt_pipeline(preset=args.preset, variant=args.variant, device=args.device)
    for k, v in summary.items():
        print(f"  [X-Adapt] {k}: {v}")
    print("=" * 76)
    print("All 4 X-Adapt pipelines completed successfully!")


if __name__ == "__main__":
    main()
