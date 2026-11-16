"""End-to-End CLI Runner for the GR00T 2 X-Adapt Cross-Embodiment Adaptation Suite (Sec. 5 & App. B/E).

Executes all 4 zero-teleop adaptation pipelines:
  1. Palm-Box Geometric Retargeting (Human / VR / MoCap -> 7-DoF Arm + 22-DoF Sharpa Hand)
  2. Gripper UMI -> YAM Fisheye-to-Pinhole Warping, 0.1347m Grasp-Site Alignment & 0.6:0.4 Co-Training
  3. DexUMI Force-Compliant Exoskeleton (Eqs. 1-3 ACP) & Eq. (9) WAM-Native Green-Screen Inpainting
  4. Human-to-Sim-to-Real via V2D 4D Contact-Wrench Reconstruction, CHORD + SAPG RL & Perturbation SFT Harvesting
"""

from __future__ import annotations

import argparse
from typing import Any, Dict

import numpy as np
import torch

from groot2.configs.model_config import EmbodimentTag, GR00T2Config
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


def run_x_adapt_pipeline(preset: str = "debug", device: str = "cpu") -> Dict[str, Any]:
    """Execute all 4 X-Adapt pipelines end-to-end and return structured telemetry."""
    torch.manual_seed(42)
    np.random.seed(42)
    dev = torch.device(device)

    # -------------------------------------------------------------------------
    # Pipeline 1: Palm-Box Closed-Form 22-DoF Sharpa + 7-DoF Arm IK Retargeting
    # -------------------------------------------------------------------------
    retarget_pipeline = BimanualPalmBoxRetargetingPipeline(pinch_threshold=0.035)
    fk_nom = retarget_pipeline.left_hand_solver.forward_kinematics(np.zeros(22))
    fk_pinch = {k: v.copy() for k, v in fk_nom.items()}
    fk_pinch["index"][3] = np.array([0.03, -0.015, 0.12])
    fk_pinch["thumb"][3] = np.array([0.03, -0.025, 0.12])

    T_left_target = retarget_pipeline.left_arm_ik.forward_kinematics(
        retarget_pipeline.left_arm_ik.q_nominal + np.array([0.05, -0.05, 0.05, 0.05, -0.05, 0.05, 0.0])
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

    # -------------------------------------------------------------------------
    # Pipeline 2: Gripper UMI -> YAM Fisheye Warping, Grasp-Site & 0.6:0.4 Co-Training
    # -------------------------------------------------------------------------
    warper = FisheyeToPinholeWarper()
    raw_fisheye = torch.rand(2, 3, 240, 320, device=dev)
    warped_pinhole = warper.warp(raw_fisheye)

    aligner = GraspSiteAligner()
    p_grasp = aligner.flange_to_grasp_site(np.array([0.25, 0.0, 0.30]), np.eye(3))
    mixer = UMIToYAMCoTrainingMixer(umi_ratio=0.6, yam_ratio=0.4, aligner=aligner)

    umi_batch = {
        "states": torch.randn(6, 20, device=dev),
        "actions": torch.randn(6, 48, 20, device=dev),
        "history_video": torch.randn(6, 3, 5, 3, 224, 320, device=dev),
        "future_video": torch.randn(6, 3, 4, 3, 224, 320, device=dev),
    }
    yam_batch = {
        "states": torch.randn(4, 32, device=dev),
        "actions": torch.randn(4, 48, 32, device=dev),
        "history_video": torch.randn(4, 3, 5, 3, 224, 320, device=dev),
        "future_video": torch.randn(4, 3, 4, 3, 224, 320, device=dev),
    }
    mixed_batch = mixer.mix_batches(umi_batch, yam_batch, batch_size=5, deterministic_split=True)

    cfg = GR00T2Config.from_preset(preset=preset, variant="turbo")
    wam = GR00T2WorldActionModel(cfg).to(dev)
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
    # Pipeline 3: DexUMI Force-Compliant Exoskeleton (Eqs. 1-3) & Eq. (9) Inpainting
    # -------------------------------------------------------------------------
    kin = XHAND1Kinematics()
    projector = FingertipForceTorqueProjector(kinematics=kin)
    acp = AdaptiveCompliancePolicy(k_p=1.5, s_min=0.3, tau_low=0.1, tau_high=0.4)

    q_xhand = np.zeros(16)
    contact_forces = np.array(
        [
            [1.2, -0.3, -0.9],
            [-1.1, 0.2, -0.8],
            [0.02, 0.01, 0.01],  # Below 0.1N deadband -> filtered to 0
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ]
    )
    tau_t, f_filtered = projector.project_torques(q_xhand, contact_forces)
    a_virtual, delta_q, k_eff = acp.encode_virtual_position_target(q_xhand, tau_t)

    inpainter = WAMNativeGreenScreenInpainter()
    exo_frames = torch.full((5, 3, 112, 160), 0.4, device=dev)
    exo_frames[:, 0, 30:80, 40:120] = 0.05
    exo_frames[:, 1, 30:80, 40:120] = 0.88
    exo_frames[:, 2, 30:80, 40:120] = 0.05
    inpainted = inpainter.corrupt_frames(exo_frames)

    dex_transfer = DexUMIToDexterTransfer()
    q_sharpa_from_xhand, _ = dex_transfer.retarget_q_xhand16_to_sharpa22(q_xhand)

    # -------------------------------------------------------------------------
    # Pipeline 4: Human-to-Sim V2D + CHORD + SAPG + Perturbation SFT Harvesting
    # -------------------------------------------------------------------------
    T_steps = 12
    T_obj_raw = np.stack(
        [
            make_se3(so3_exp(np.array([0.0, 0.0, 0.02 * t])), np.array([0.42, 0.0, 0.22 + 0.004 * t]))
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

    v2d = V2DContactWrenchReconstructor(object_mass_kg=0.35)
    v2d_result = v2d.reconstruct(T_obj_raw, X_hand_raw)

    sapg = SAPGTrainer(obs_dim=36, act_dim=29, num_specialists=2, hidden_dim=64)
    sapg_batch = sapg.collect_rollout_and_aggregate(v2d_result, horizon=10)
    sapg_metrics = sapg.update_policy(sapg_batch)

    harvester = PerturbationAugmentedSFTHarvester(state_dim=62, action_dim=62, action_horizon=48)
    sft_episode = harvester.harvest_episode(v2d_result)

    summary = {
        "palm_box_dexter_dim": int(p1_out["dexter_62d"].shape[0]),
        "palm_box_is_pinching": bool(p1_out["left_palmbox"].is_pinching),
        "arm_ik_error": float(p1_out["left_ik_error"]),
        "umi_warped_shape": tuple(warped_pinhole.shape),
        "grasp_site_z_m": float(p_grasp[2]),
        "umi_yam_cotrain_loss": float(cotrain_out["loss"].item()),
        "dexumi_torque_norm_nm": float(np.linalg.norm(tau_t)),
        "dexumi_virtual_target_shape": tuple(a_virtual.shape),
        "inpainting_alpha_max": float(inpainted["alpha"].max().item()),
        "xhand_to_sharpa_dof": int(q_sharpa_from_xhand.shape[0]),
        "v2d_max_wrench_residual": float(v2d_result.wrench_residuals.max()),
        "sapg_mean_chord_reward": float(sapg_metrics["mean_reward"]),
        "harvested_perturbations": [ev.kind for ev in sft_episode["perturbation_events"]],
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GR00T 2 X-Adapt Cross-Embodiment Pipelines.")
    parser.add_argument("--preset", type=str, default="debug", choices=["debug", "tiny", "small", "2B"])
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    print("=" * 72)
    print("GR00T 2 — X-Adapt Cross-Embodiment Adaptation Suite (All 4 Pipelines)")
    print("=" * 72)
    summary = run_x_adapt_pipeline(preset=args.preset, device=args.device)
    for k, v in summary.items():
        print(f"  [X-Adapt] {k}: {v}")
    print("=" * 72)
    print("All 4 X-Adapt pipelines completed successfully!")


if __name__ == "__main__":
    main()
