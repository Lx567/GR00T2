"""Comprehensive unit tests for GR00T 2 X-Adapt Cross-Embodiment Suite (Sec. 5 & App. B/E)."""

from __future__ import annotations

import numpy as np
import torch

from groot2.x_adapt import (
    AdaptiveCompliancePolicy,
    Arm7DoFIKSolver,
    BimanualPalmBoxRetargetingPipeline,
    CHORDRewardFunction,
    DexUMIToDexterTransfer,
    FingertipForceTorqueProjector,
    FisheyeToPinholeWarper,
    GraspSiteAligner,
    GravityAlignedBaseFrame,
    PalmBoxCoordinateFrame,
    PerturbationAugmentedSFTHarvester,
    SAPGTrainer,
    Sharpa22DoFRetargeter,
    TrackerToWristCalibrator,
    UMIToYAMCoTrainingMixer,
    V2DContactWrenchReconstructor,
    WAMNativeGreenScreenInpainter,
    XHAND1Kinematics,
    make_se3,
    so3_exp,
)


def test_palm_box_sharpa_22dof_and_7dof_arm_ik_retargeting():
    """Verify gravity alignment, Kabsch calibration, Palm-Box 22-DoF Sharpa solver, and 7-DoF Arm IK."""
    # 1. Gravity alignment & Kabsch tracker-to-wrist calibration
    base_frame = GravityAlignedBaseFrame(gravity_world=np.array([0.1, -0.1, -9.8]))
    T_world = make_se3(so3_exp(np.array([0.1, 0.2, -0.1])), np.array([0.4, -0.2, 0.5]))
    T_base = base_frame.transform_pose_to_base(T_world)
    assert T_base.shape == (4, 4)
    assert np.allclose(np.linalg.det(T_base[:3, :3]), 1.0, atol=1e-6)

    gt_offset = make_se3(so3_exp(np.array([0.2, -0.1, 0.3])), np.array([0.02, -0.01, 0.04]))
    tracker_poses = np.stack(
        [
            make_se3(so3_exp(np.array([0.1 * i, -0.05 * i, 0.2 * i])), np.array([0.3, 0.1 * i, 0.4]))
            for i in range(6)
        ],
        axis=0,
    )
    wrist_poses = np.stack([tp @ gt_offset for tp in tracker_poses], axis=0)
    calibrator = TrackerToWristCalibrator()
    T_cal = calibrator.calibrate_from_paired_poses(tracker_poses, wrist_poses)
    assert np.allclose(T_cal, gt_offset, atol=1e-5)

    # 2. Closed-form 22-DoF Sharpa solver & Palm-Box pinch preservation
    sharpa = Sharpa22DoFRetargeter(pinch_threshold=0.035)
    fk_nominal = sharpa.forward_kinematics(np.zeros(22))
    # Bring thumb and index tips close together (< 3.5 cm) to trigger pinch mode
    fk_pinch = {k: v.copy() for k, v in fk_nominal.items()}
    fk_pinch["index"][3] = np.array([0.03, -0.015, 0.12])
    fk_pinch["thumb"][3] = np.array([0.03, -0.025, 0.12])  # 1.0 cm pinch distance

    q_22, palmbox = sharpa.solve(fk_pinch)
    assert q_22.shape == (22,)
    assert palmbox.is_pinching
    assert np.isclose(palmbox.pinch_distance, 0.01, atol=1e-6)
    assert np.all(q_22 >= sharpa.spec.q_min - 1e-6)
    assert np.all(q_22 <= sharpa.spec.q_max + 1e-6)

    # 3. 7-DoF Arm IK solver + Bimanual 62-D Dexter pipeline
    arm_ik = Arm7DoFIKSolver()
    q_target = arm_ik.q_nominal + np.array([0.1, -0.1, 0.08, 0.1, -0.08, 0.1, -0.1])
    T_des = arm_ik.forward_kinematics(q_target)
    q_sol, err = arm_ik.solve(T_des, q_init=arm_ik.q_nominal, max_iters=15)
    assert q_sol.shape == (7,)
    assert err < 1e-2

    bimanual = BimanualPalmBoxRetargetingPipeline()
    res = bimanual.retarget_frame(
        left_tracker_world=T_des,
        right_tracker_world=T_des,
        left_hand_keypoints_wrist=fk_pinch,
        right_hand_keypoints_wrist=fk_nominal,
    )
    assert res["dexter_62d"].shape == (62,)


def test_umi_fisheye_warping_grasp_site_and_cotraining_mixer():
    """Verify UMI 180-deg fisheye-to-pinhole warping, 0.1347m grasp-site offset, and 0.6:0.4 mixer."""
    warper = FisheyeToPinholeWarper()
    fisheye_img = torch.rand(2, 3, 240, 320)
    pinhole_224 = warper.warp(fisheye_img, return_raw_320x240=False)
    pinhole_240 = warper.warp(fisheye_img, return_raw_320x240=True)
    assert pinhole_224.shape == (2, 3, 224, 320)
    assert pinhole_240.shape == (2, 3, 240, 320)

    aligner = GraspSiteAligner()
    p_flange = np.array([0.30, -0.10, 0.25])
    R_flange = np.eye(3)
    p_grasp = aligner.flange_to_grasp_site(p_flange, R_flange)
    assert np.allclose(p_grasp, np.array([0.30, -0.10, 0.25 + 0.1347]), atol=1e-7)
    p_back = aligner.grasp_site_to_flange(p_grasp, R_flange)
    assert np.allclose(p_back, p_flange, atol=1e-7)

    # Width normalization (0.08555m for UMI, 0.096m for YAM)
    assert np.isclose(aligner.normalize_width(0.08555, embodiment="umi"), 1.0)
    assert np.isclose(aligner.normalize_width(0.09600, embodiment="yam"), 1.0)
    assert np.isclose(aligner.denormalize_width(0.5, embodiment="yam"), 0.048)

    # 0.6 : 0.4 UMI : YAM co-training mixer with 12-D arm joint mask zeroed for UMI
    mixer = UMIToYAMCoTrainingMixer(umi_ratio=0.6, yam_ratio=0.4)
    umi_batch = {
        "states": torch.randn(6, 20),
        "actions": torch.randn(6, 48, 20),
    }
    yam_batch = {
        "states": torch.randn(4, 32),
        "actions": torch.randn(4, 48, 32),
    }
    mixed = mixer.mix_batches(umi_batch, yam_batch, batch_size=10, deterministic_split=True)
    assert mixed["actions"].shape == (10, 48, 32)
    assert mixed["action_loss_mask"].shape == (10, 48, 32)
    assert int(mixed["is_umi"].sum().item()) == 6
    # Verify UMI samples have zero mask on unobserved 12-D arm joints (indices 20..31)
    assert torch.all(mixed["action_loss_mask"][:6, :, :20] == 1.0)
    assert torch.all(mixed["action_loss_mask"][:6, :, 20:32] == 0.0)
    assert torch.all(mixed["action_loss_mask"][6:, :, :] == 1.0)


def test_dexumi_eq1_eq2_eq3_and_eq9_inpainting():
    """Verify DexUMI Eq. (1) torque projection, Eq. (2) ACP stiffness, Eq. (3) virtual target, and Eq. (9) inpainting."""
    kin = XHAND1Kinematics()
    projector = FingertipForceTorqueProjector(kinematics=kin, ema_alpha=1.0, deadband_newtons=0.1)

    q_active = np.zeros(16)
    # Forces below 0.1 N deadband must be zeroed out
    small_forces = np.full((5, 3), 0.02)
    tau_zero, f_zero = projector.project_torques(q_active, small_forces, apply_ema=False)
    assert np.allclose(f_zero, 0.0)
    assert np.allclose(tau_zero, 0.0)

    # Non-zero contact forces above 0.1 N deadband produce 16-DoF active joint torques via Eq. (1)
    active_forces = np.zeros((5, 3))
    active_forces[0] = np.array([1.5, 0.0, -1.0])
    active_forces[1] = np.array([-1.2, 0.2, -0.8])
    tau_t, f_filt = projector.project_torques(q_active, active_forces, apply_ema=False)
    assert tau_t.shape == (16,)
    assert np.linalg.norm(tau_t) > 0.0

    # Eq. (2) ACP stiffness scaling: 1.0 at <=0.1 N*m, linear to 0.3 at >=0.4 N*m
    acp = AdaptiveCompliancePolicy(k_p=2.0, s_min=0.3, tau_low=0.1, tau_high=0.4)
    assert np.isclose(acp.compute_s_acp(0.05), 1.0)
    assert np.isclose(acp.compute_s_acp(0.25), 0.65)
    assert np.isclose(acp.compute_s_acp(0.50), 0.3)

    # Eq. (3) Virtual position target encoding: a_t = q_t + clip(K_eff^{-1} tau_t, -1.0, +1.0)
    a_t, delta_q, k_eff = acp.encode_virtual_position_target(q_active, tau_t)
    assert a_t.shape == (16,)
    assert np.all(np.abs(delta_q) <= 1.0 + 1e-7)
    assert np.allclose(a_t, q_active + delta_q)

    # Eq. (9) WAM-Native Inpainting via feathered green-mask corruption
    inpainter = WAMNativeGreenScreenInpainter()
    frames = torch.full((5, 3, 64, 80), 0.5)
    # Paint a pure green square in the center of all 5 frames
    frames[:, 0, 16:48, 20:60] = 0.05
    frames[:, 1, 16:48, 20:60] = 0.90
    frames[:, 2, 16:48, 20:60] = 0.05
    res = inpainter.corrupt_frames(frames)
    assert res["x_tilde"].shape == (5, 3, 64, 80)
    assert res["alpha"].shape == (5, 1, 64, 80)
    # Green region should have high alpha and modified pixels, background should be untouched
    assert float(res["alpha"][:, :, 32, 40].mean().item()) > 0.8
    assert float(res["alpha"][:, :, 2, 2].mean().item()) < 0.05

    # DexUMI (16-DoF XHAND1) -> Dexter (22-DoF Sharpa) transfer
    transfer = DexUMIToDexterTransfer()
    q_sharpa, _ = transfer.retarget_q_xhand16_to_sharpa22(q_active)
    assert q_sharpa.shape == (22,)
    warped_wrist = transfer.warp_wrist_image(torch.rand(3, 224, 320))
    assert warped_wrist.shape == (3, 224, 320)


def test_human_to_sim_v2d_chord_sapg_and_perturbation_harvester():
    """Verify V2D Newton-Euler wrench reconstruction, CHORD reward, SAPG, and perturbation SFT harvesting."""
    T = 12
    T_obj_seq = np.stack(
        [make_se3(np.eye(3), np.array([0.4, 0.0, 0.2 + 0.005 * t])) for t in range(T)],
        axis=0,
    )
    # 6 hand keypoints near object surface
    X_hand_seq = np.zeros((T, 6, 3))
    for t in range(T):
        p_c = T_obj_seq[t, :3, 3]
        X_hand_seq[t, 0] = p_c + np.array([0.04, 0.0, 0.0])
        X_hand_seq[t, 1] = p_c + np.array([-0.04, 0.0, 0.0])
        X_hand_seq[t, 2:] = p_c + np.array([0.0, 0.04, 0.0])

    v2d = V2DContactWrenchReconstructor(object_mass_kg=0.35)
    v2d_res = v2d.reconstruct(T_obj_seq, X_hand_seq)
    assert v2d_res.object_wrenches.shape == (T, 6)
    assert np.all(v2d_res.wrench_residuals < 1e-5)

    chord = CHORDRewardFunction()
    rew = chord.compute(
        x_sim=X_hand_seq[0],
        x_ref=X_hand_seq[0],
        T_obj_sim=T_obj_seq[0],
        T_obj_ref=T_obj_seq[0],
        w_sim=v2d_res.object_wrenches[0],
        w_ref=v2d_res.object_wrenches[0],
        contact_sim=v2d_res.contact_masks[0],
        contact_ref=v2d_res.contact_masks[0],
        dq_sim=np.zeros(29),
        ddq_sim=np.zeros(29),
    )
    assert np.isclose(rew["total_reward"], 1.0, atol=1e-5)

    sapg = SAPGTrainer(obs_dim=36, act_dim=29, num_specialists=2, hidden_dim=32)
    batch = sapg.collect_rollout_and_aggregate(v2d_res, horizon=8)
    metrics = sapg.update_policy(batch)
    assert "total_loss" in metrics

    harvester = PerturbationAugmentedSFTHarvester(state_dim=62, action_dim=62, action_horizon=16)
    sft_ep = harvester.harvest_episode(v2d_res)
    assert sft_ep["states"].shape == (T, 62)
    assert sft_ep["action_chunks"].shape == (T, 16, 62)
    kinds = {ev.kind for ev in sft_ep["perturbation_events"]}
    assert kinds == {"action_burst", "object_pose_teleport", "robot_joint_teleport"}
