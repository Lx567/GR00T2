"""Comprehensive unit tests for GR00T 2 X-Adapt Cross-Embodiment Suite (Sec. 5 & App. B/E)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from groot2.x_adapt import (
    AdaptiveCompliancePolicy,
    Arm7DoFIKSolver,
    BimanualPalmBoxRetargetingPipeline,
    CHORDRewardFunction,
    DexUMIToDexterTransfer,
    FingertipForceTorqueProjector,
    FisheyeToPinholeConfig,
    FisheyeToPinholeWarper,
    GraspSiteAligner,
    GravityAlignedBaseFrame,
    MuJoCoHumanToSimEnv,
    PalmBoxCoordinateFrame,
    PerturbationAugmentedSFTHarvester,
    PolynomialJointCoupling,
    SAPGTrainer,
    Sharpa22DoFRetargeter,
    TrackerToWristCalibrator,
    UMIToYAMCoTrainingMixer,
    V2DContactWrenchReconstructor,
    WAMNativeGreenScreenInpainter,
    XHAND1Kinematics,
    make_se3,
    so3_exp,
    so3_log,
)


def test_so3_log_near_pi_sharpa_flexed_4quadrant_ik_tianji_arm_and_1to1_mixer():
    """Verify so3_log near pi (<1e-10), exact 4-DoF & 6-DoF thumb IK (<1e-12m), Tianji 7-DoF IK (<1e-5), and 1:1 Dexter mixer."""
    # 1. Exact so3_log near theta = pi (including axes with axis[0] == 0!)
    test_axes = [
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        np.array([0.0, 1.0, -1.0]) / np.sqrt(2.0),
        np.array([0.3, -0.7, 0.65]),
    ]
    for ax in test_axes:
        u = ax / np.linalg.norm(ax)
        for angle in (1e-9, 1e-4, 1.2, np.pi - 1e-5, np.pi - 1e-8, np.pi):
            R = so3_exp(u * angle)
            w_rec = so3_log(R)
            R_rec = so3_exp(w_rec)
            err = float(np.linalg.norm(R_rec - R, ord="fro"))
            assert err < 1e-10, f"so3_log round-trip error {err} for axis={u}, angle={angle}"

    # 2. Gravity alignment & Kabsch-Umeyama calibration
    base_frame = GravityAlignedBaseFrame(gravity_world=np.array([0.1, -0.1, -9.8]))
    T_world = make_se3(so3_exp(np.array([0.1, 0.2, -0.1])), np.array([0.4, -0.2, 0.5]))
    T_base = base_frame.transform_pose_to_base(T_world)
    assert T_base.shape == (4, 4) and np.allclose(np.linalg.det(T_base[:3, :3]), 1.0, atol=1e-6)

    gt_offset = make_se3(so3_exp(np.array([0.2, -0.1, 0.3])), np.array([0.02, -0.01, 0.04]))
    tracker_poses = np.stack(
        [make_se3(so3_exp(np.array([0.1 * i, -0.05 * i, 0.2 * i])), np.array([0.3, 0.1 * i, 0.4])) for i in range(6)],
        axis=0,
    )
    wrist_poses = np.stack([tp @ gt_offset for tp in tracker_poses], axis=0)
    calibrator = TrackerToWristCalibrator()
    T_cal = calibrator.calibrate_from_paired_poses(tracker_poses, wrist_poses)
    assert np.allclose(T_cal, gt_offset, atol=1e-5)

    # 3. Exact 4-DoF flexed finger FK -> IK -> FK round-trip (< 1e-12 m, exact abd!)
    sharpa = Sharpa22DoFRetargeter(pinch_threshold=0.035)
    q_flex = np.array([0.25, 0.80, 0.60, 0.40], dtype=np.float64)
    kp_idx = sharpa.forward_kinematics_finger("index", q_flex)
    q_rec_direct = sharpa._solve_4dof_finger("index", kp_idx)
    assert np.allclose(q_rec_direct, q_flex, atol=1e-12)

    q_rec_override = sharpa._solve_4dof_finger("index", kp_idx, target_tip_override=kp_idx[3])
    kp_rec_override = sharpa.forward_kinematics_finger("index", q_rec_override)
    tip_err = float(np.linalg.norm(kp_rec_override[3] - kp_idx[3]))
    assert tip_err < 1e-12, f"4-DoF flexed finger IK tip error {tip_err} >= 1e-12 m"
    assert np.isclose(q_rec_override[0], 0.25, atol=1e-12)

    # 4. Exact 6-DoF 4-quadrant thumb FK -> IK -> FK round-trip (< 1e-12 m across all 4 quadrants!)
    for cmc_rot in (-0.65, -0.20, 0.35, 0.95):
        q_thumb_gt = np.array([0.22, 0.45, cmc_rot, 0.12, 0.55, 0.40], dtype=np.float64)
        kp_th = sharpa.forward_kinematics_finger("thumb", q_thumb_gt)
        q_th_rec = sharpa._solve_6dof_thumb(kp_th, target_tip_override=kp_th[3])
        kp_th_rec = sharpa.forward_kinematics_finger("thumb", q_th_rec)
        th_err = float(np.linalg.norm(kp_th_rec[3] - kp_th[3]))
        assert th_err < 1e-12, f"6-DoF thumb IK tip error {th_err} >= 1e-12 m for cmc_rot={cmc_rot}"

    # Palm-box pinch preservation
    fk_nominal = sharpa.forward_kinematics(np.zeros(22))
    fk_pinch = {k: v.copy() for k, v in fk_nominal.items()}
    fk_pinch["index"][3] = np.array([0.03, -0.015, 0.12])
    fk_pinch["thumb"][3] = np.array([0.03, -0.025, 0.12])
    q_22, palmbox = sharpa.solve(fk_pinch)
    assert q_22.shape == (22,) and palmbox.is_pinching
    assert np.isclose(palmbox.pinch_distance, 0.01, atol=1e-6)
    assert np.all(q_22 >= sharpa.spec.q_min - 1e-6) and np.all(q_22 <= sharpa.spec.q_max + 1e-6)

    # 5. Tianji 7-DoF S-R-S Arm IK (< 1e-5 pose error, exact App. C.3.1 reach 809 mm)
    arm_ik = Arm7DoFIKSolver()
    assert np.isclose(arm_ik.UPPER_ARM_M, 0.400) and np.isclose(arm_ik.FOREARM_M, 0.409)
    assert np.isclose(arm_ik.REACH_M, 0.809)
    q_target = arm_ik.q_nominal + np.array([0.15, -0.12, 0.10, 0.12, -0.10, 0.12, -0.15])
    T_des = arm_ik.forward_kinematics(q_target)
    q_sol, err = arm_ik.solve(T_des, q_init=arm_ik.q_nominal, max_iters=35, tol=1e-6)
    assert q_sol.shape == (7,) and err < 1e-5, f"Tianji 7-DoF IK error {err} >= 1e-5"

    # 6. Canonical 62-D Dexter pipeline & shuffled exact 1:1 mixer even when b_h != b_r
    bimanual = BimanualPalmBoxRetargetingPipeline()
    res = bimanual.retarget_frame(
        left_tracker_world=T_des,
        right_tracker_world=T_des,
        left_hand_keypoints_wrist=fk_pinch,
        right_hand_keypoints_wrist=fk_nominal,
    )
    assert res["dexter_62d"].shape == (62,)
    assert res["q_arm_14d"].shape == (14,)

    h_batch = {"actions": torch.ones(3, 16, 62), "states": torch.ones(3, 62)}
    r_batch = {"actions": torch.zeros(9, 16, 62), "states": torch.zeros(9, 62)}
    mixed_1to1 = BimanualPalmBoxRetargetingPipeline.sample_1to1_cotraining_batch(
        h_batch, r_batch, batch_size=12, seed=7, shuffle=True
    )
    assert mixed_1to1["actions"].shape == (12, 16, 62)
    assert int(mixed_1to1["is_human_retargeted"].sum().item()) == 6
    # Verify shuffled (not all True in first half)
    assert not bool(mixed_1to1["is_human_retargeted"][:6].all().item())


def test_umi_downward_pitch_ray_kannala_brandt_canonical_yam_and_shuffled_mixer():
    """Verify UMI downward R_x(-27.1 deg) ray direction, Kannala-Brandt distortion, canonical YAM (9,19), and 0.6:0.4 mixer."""
    # 1. Downward pitch R_x(-27.1 deg) maps [0,0,1] -> [0, +sin(27.1 deg), cos(27.1 deg)] (y > 0 = downward in OpenCV!)
    warper = FisheyeToPinholeWarper()
    center_ray = warper.project_pinhole_ray_to_fisheye(np.array([0.0, 0.0, 1.0]))
    pitch_rad = np.deg2rad(27.1)
    expected_ray = np.array([0.0, np.sin(pitch_rad), np.cos(pitch_rad)])
    assert np.allclose(center_ray, expected_ray, atol=1e-12), (
        f"UMI pitch sign wrong! Expected downward +Y {expected_ray}, got {center_ray}"
    )
    # Center pixel of sampling grid must sample downward (y_grid > 0)
    h_c, w_c = warper.grid_240x320.shape[0] // 2, warper.grid_240x320.shape[1] // 2
    assert float(warper.grid_240x320[h_c, w_c, 1].item()) > 0.2

    # 2. Kannala-Brandt radial distortion alters grid vs ideal equidistant
    warper_kb = FisheyeToPinholeWarper(
        FisheyeToPinholeConfig(projection_model="kannala_brandt", kb_coeffs=(-0.08, 0.02, -0.005, 0.001))
    )
    assert not torch.allclose(warper.grid_224x320, warper_kb.grid_224x320, atol=1e-4)

    fisheye_img = torch.rand(2, 3, 240, 320)
    assert warper_kb.warp(fisheye_img, return_raw_320x240=False).shape == (2, 3, 224, 320)
    assert warper_kb.warp(fisheye_img, return_raw_320x240=True).shape == (2, 3, 240, 320)

    # 3. Grasp-site +0.1347m offset & width normalization & canonical YAM (9, 19) schema
    aligner = GraspSiteAligner()
    p_flange = np.array([0.30, -0.10, 0.25])
    R_flange = np.eye(3)
    p_grasp = aligner.flange_to_grasp_site(p_flange, R_flange)
    assert np.allclose(p_grasp, np.array([0.30, -0.10, 0.25 + 0.1347]), atol=1e-7)
    assert np.allclose(aligner.grasp_site_to_flange(p_grasp, R_flange), p_flange, atol=1e-7)
    assert np.isclose(aligner.normalize_width(0.08555, embodiment="umi"), 1.0)
    assert np.isclose(aligner.normalize_width(0.09600, embodiment="yam"), 1.0)

    mixer = UMIToYAMCoTrainingMixer(umi_ratio=0.6, yam_ratio=0.4, seed=42)
    yam_vec, yam_mask = mixer.pack_bimanual_yam_vector(
        left_flange_pos=p_flange,
        left_flange_rot=R_flange,
        left_width_m=np.array(0.08555),
        right_flange_pos=p_flange,
        right_flange_rot=R_flange,
        right_width_m=np.array(0.042775),
        embodiment="umi",
    )
    assert yam_vec.shape == (32,)
    assert np.isclose(yam_vec[9], 1.0) and np.isclose(yam_vec[19], 0.5)
    assert np.all(yam_mask[:20] == 1.0) and np.all(yam_mask[20:32] == 0.0)
    unpacked = mixer.unpack_bimanual_yam_vector(yam_vec)
    assert np.isclose(unpacked["left_gripper"], 1.0) and np.isclose(unpacked["right_gripper"], 0.5)

    # 4. Seeded random 0.6:0.4 mixer with shuffled output & exact UMI [20:32] zero mask
    umi_batch = {"states": torch.randn(6, 20), "actions": torch.randn(6, 48, 20)}
    yam_batch = {"states": torch.randn(4, 32), "actions": torch.randn(4, 48, 32)}
    mixed = mixer.mix_batches(umi_batch, yam_batch, batch_size=20, deterministic_split=True, shuffle_output=True)
    assert mixed["actions"].shape == (20, 48, 32)
    assert int(mixed["is_umi"].sum().item()) == 12
    is_umi = mixed["is_umi"]
    assert torch.all(mixed["action_loss_mask"][is_umi, :, :20] == 1.0)
    assert torch.all(mixed["action_loss_mask"][is_umi, :, 20:32] == 0.0)
    assert torch.all(mixed["action_loss_mask"][~is_umi, :, :] == 1.0)


def test_dexumi_analytical_jacobian_finite_diff_cubic_coupling_acp_and_eq9_shared_draw():
    """Verify XHAND1 analytical Jacobian vs central finite diffs (<1e-6) with cubic B(q), per-joint ACP, shared-draw Eq.9, & 3D homography."""
    # 1. Exact analytical Jacobian vs central finite differences (< 1e-6) across ALL 5 fingers WITH cubic PolynomialJointCoupling B(q)!
    kin = XHAND1Kinematics()
    assert kin.spec.use_polynomial_coupling is True
    q_test = np.array(
        [
            0.30, 0.45, 0.50, 0.35,  # thumb (Gram-Schmidt orthonormal basis!)
            0.15, 0.60, 0.55,        # index (cubic PIP->DIP coupling)
            -0.10, 0.50, 0.45,       # middle
            0.08, 0.40, 0.65,        # ring
            -0.12, 0.35, 0.50,       # pinky
        ],
        dtype=np.float64,
    )
    J_full_list = kin.compute_fingertip_jacobians(q_test)
    B_q = kin.coupling_matrix(q_test)

    eps = 1e-6
    for f_idx, fname in enumerate(kin.FINGER_NAMES):
        J_act_analytical = J_full_list[f_idx] @ B_q  # (3, 16)
        J_act_fd = np.zeros((3, 16), dtype=np.float64)
        for j in range(16):
            dq = np.zeros(16, dtype=np.float64)
            dq[j] = eps
            tip_plus = kin.forward_kinematics(q_test + dq)[fname][3]
            tip_minus = kin.forward_kinematics(q_test - dq)[fname][3]
            J_act_fd[:, j] = (tip_plus - tip_minus) / (2.0 * eps)
        max_err = float(np.max(np.abs(J_act_analytical - J_act_fd)))
        assert max_err < 1e-6, f"Analytical Jacobian mismatch on {fname} (with cubic B(q)): max_err={max_err}"

    # Verify PolynomialJointCoupling derivative zeros out cleanly at saturated upper limit
    poly = PolynomialJointCoupling((1.5161, -1.3369, 0.9180, -0.0347), lower_limit_rad=0.0, upper_limit_rad=1.57)
    assert poly.value(10.0) == pytest.approx(1.57) and poly.derivative(10.0) == 0.0

    # 2. Eq. (1) EMA default alpha=0.3, 0.1 N deadband, and torque projection
    projector = FingertipForceTorqueProjector(kinematics=kin)
    assert projector.ema_alpha == pytest.approx(0.3)
    tau_zero, f_zero = projector.project_torques(q_test, np.full((5, 3), 0.02), apply_ema=False)
    assert np.allclose(f_zero, 0.0) and np.allclose(tau_zero, 0.0)

    forces = np.zeros((5, 3))
    forces[0] = np.array([2.0, 0.0, -1.5])  # thumb contact ONLY
    tau_t, _ = projector.project_torques(q_test, forces, apply_ema=False)
    assert np.linalg.norm(tau_t[:4]) > 0.0 and np.allclose(tau_t[4:], 0.0)

    # 3. Eq. (2) & Eq. (3) per_joint=True default: thumb contact lowers thumb stiffness while untouched fingers stay 1.0!
    acp = AdaptiveCompliancePolicy(k_p=2.0, s_min=0.3, tau_low=0.1, tau_high=0.4)
    assert acp.per_joint is True
    assert np.isclose(acp.compute_s_acp(0.05), 1.0)
    assert np.isclose(acp.compute_s_acp(0.25), 0.65)
    assert np.isclose(acp.compute_s_acp(0.50), 0.3)

    tau_vec = np.zeros(16)
    tau_vec[0] = 0.50  # high torque on joint 0 ONLY
    s_per_joint = acp.compute_s_acp(tau_vec)
    assert np.isclose(s_per_joint[0], 0.3) and np.allclose(s_per_joint[1:], 1.0), (
        f"per_joint ACP leaked contact torque across untouched joints! s={s_per_joint}"
    )
    a_t, delta_q, _ = acp.encode_virtual_position_target(q_test, tau_vec)
    assert np.all(np.abs(delta_q) <= 1.0 + 1e-7) and np.allclose(a_t, q_test + delta_q)

    # 4. Eq. (9) WAM-Native Inpainting: ONE shared draw across frames & views!
    inpainter = WAMNativeGreenScreenInpainter()
    frames = torch.full((1, 2, 4, 3, 64, 80), 0.5)  # [B=1, V=2, T=4, C=3, H, W] identical across V & T
    frames[:, :, :, 0, 16:48, 20:60] = 0.05
    frames[:, :, :, 1, 16:48, 20:60] = 0.90
    frames[:, :, :, 2, 16:48, 20:60] = 0.05
    gen = torch.Generator().manual_seed(123)
    res = inpainter.corrupt_frames(frames, generator=gen)
    assert torch.allclose(res["c_x"][0, 0, 0], res["c_x"][0, 1, 3], atol=1e-6), (
        "Eq. (9) corruption did not share ONE draw across frames & views of the same sample!"
    )
    assert float(res["alpha"][0, 0, 0, 0, 32, 40].item()) > 0.8
    assert float(res["alpha"][0, 0, 0, 0, 2, 2].item()) < 0.05

    # 5. DexUMI -> Dexter 3D plane-induced homography H = K_sharpa @ (R + t n^T / d) @ K_xhand^{-1}
    transfer_t0 = DexUMIToDexterTransfer(extrinsic_t_m=np.zeros(3))
    transfer_t = DexUMIToDexterTransfer(extrinsic_t_m=np.array([0.01, 0.02, -0.03]), pinch_depth_m=0.14)
    assert not np.allclose(transfer_t0.H_xhand_to_sharpa, transfer_t.H_xhand_to_sharpa)
    assert transfer_t.xhand_focal_px != transfer_t.sharpa_focal_px
    q_sharpa, _ = transfer_t.retarget_q_xhand16_to_sharpa22(q_test)
    assert q_sharpa.shape == (22,)
    assert transfer_t.warp_wrist_image(torch.rand(3, 224, 320)).shape == (3, 224, 320)


def test_human_to_sim_v2d_soc_friction_cone_mujoco_env_sapg_gae_and_harvester():
    """Verify V2D unilateral + Coulomb SOC + 6D wrench balance (<1e-4), strict contacts, real MuJoCo env, and fixed SAPG."""
    T = 10
    # Accelerating + rotating rigid object trajectory
    T_obj_seq = np.stack(
        [
            make_se3(
                so3_exp(np.array([0.0, 0.0, 0.04 * t + 0.005 * t * t])),
                np.array([0.4 + 0.002 * t * t, 0.0, 0.2 + 0.005 * t]),
            )
            for t in range(T)
        ],
        axis=0,
    )
    # 6 symmetric surface contacts on 0.045m sphere -> force-closure grasp capable of balancing 6D force + torque!
    r_surf = 0.045
    offsets = np.array(
        [
            [r_surf, 0.0, 0.0],
            [-r_surf, 0.0, 0.0],
            [0.0, r_surf, 0.0],
            [0.0, -r_surf, 0.0],
            [0.0, 0.0, -r_surf],
            [0.0, 0.0, r_surf],
        ],
        dtype=np.float64,
    )
    X_hand_seq = np.stack([T_obj_seq[t, :3, 3][None, :] + offsets for t in range(T)], axis=0)

    v2d = V2DContactWrenchReconstructor(object_mass_kg=0.35, object_radius_m=r_surf, friction_mu=0.8)
    v2d_res = v2d.reconstruct(T_obj_seq, X_hand_seq)
    assert v2d_res.object_wrenches.shape == (T, 6)
    assert np.all(v2d_res.force_residuals < 1e-4), f"Force residual too high: {v2d_res.force_residuals.max()}"
    assert np.all(v2d_res.torque_residuals < 1e-4), f"Torque residual too high: {v2d_res.torque_residuals.max()}"
    assert np.all(v2d_res.wrench_residuals < 1e-4), f"6D wrench residual too high: {v2d_res.wrench_residuals.max()}"

    # Verify unilateral normal force (f_n >= 0) AND Coulomb friction cone (||f_t|| <= mu * f_n) on every frame!
    for t in range(T):
        cone_check = v2d.verify_friction_cone(
            v2d_res.contact_forces[t],
            v2d_res.X_hand[t],
            T_obj_seq[t, :3, 3],
            T_obj_seq[t, :3, :3],
            contact_mask=v2d_res.contact_masks[t],
        )
        assert cone_check["feasible"] == 1.0, f"Friction cone violated at t={t}: {cone_check}"
        assert cone_check["min_normal_force_n"] >= -1e-7
        assert cone_check["max_friction_cone_violation_n"] <= 1e-7

    # Strict contact mask: hand 0.5m away from object -> ZERO contacts and ZERO forces (never fabricated!)
    X_far = X_hand_seq + np.array([0.5, 0.0, 0.0])
    v2d_far = v2d.reconstruct(T_obj_seq[:3], X_far[:3])
    assert np.all(v2d_far.contact_masks == 0.0)
    assert np.all(v2d_far.contact_forces == 0.0)

    # CHORD reward exact 1.0 on identical sim/ref with zero velocity/accel
    chord = CHORDRewardFunction()
    rew = chord.compute(
        x_sim=X_hand_seq[0], x_ref=X_hand_seq[0],
        T_obj_sim=T_obj_seq[0], T_obj_ref=T_obj_seq[0],
        w_sim=v2d_res.object_wrenches[0], w_ref=v2d_res.object_wrenches[0],
        contact_sim=v2d_res.contact_masks[0], contact_ref=v2d_res.contact_masks[0],
        dq_sim=np.zeros(21), ddq_sim=np.zeros(21),
    )
    assert np.isclose(rew["total_reward"], 1.0, atol=1e-5)

    # Real MuJoCoHumanToSimEnv physics & offscreen rendering check
    sim_env = MuJoCoHumanToSimEnv(render_size=(64, 80))
    assert sim_env._use_mujoco is True, "MuJoCo 3.7 is installed and must be active in MuJoCoHumanToSimEnv!"
    try:
        st0 = sim_env.reset(T_obj_seq[0], X_hand_seq[0])
        st1 = sim_env.step(sim_env.keypoints_to_robot_q(X_hand_seq[1], T_obj_seq[1]))
        assert st1["x_sim"].shape == (6, 3) and st1["T_obj_sim"].shape == (4, 4)
        rgb = sim_env.render_rgb()
        assert rgb.shape == (3, 64, 80) and float(rgb.std()) > 0.01

        # Fixed SAPGTrainer: exact behavior Normal(mean, std) log-prob parity + per-worker GAE boundary isolation
        torch.manual_seed(0)
        sapg = SAPGTrainer(obs_dim=36, act_dim=21, num_specialists=2, hidden_dim=32, sim_env=sim_env)
        batch = sapg.collect_rollout_and_aggregate(v2d_res, horizon=6)

        # Verify EXACT log-prob parity before update (zero sampling vs evaluation mismatch!)
        workers = [sapg.generalist] + list(sapg.specialists)
        for w_idx, worker in enumerate(workers):
            mask = batch["worker_ids"] == w_idx
            with torch.no_grad():
                eval_lp, _, _ = worker.evaluate_actions(batch["obs"][mask], batch["actions"][mask])
            assert torch.allclose(eval_lp, batch["old_log_probs"][mask], atol=1e-5), (
                f"Worker {w_idx} sampling/eval log_prob mismatch! max_diff={(eval_lp - batch['old_log_probs'][mask]).abs().max().item()}"
            )

        # Verify exact per-episode GAE boundary reset (zero cross-episode leakage!)
        rews_ep = torch.tensor([1.0, 2.0, 100.0])
        vals_ep = torch.tensor([0.5, 0.5, 0.5])
        dones_reset = torch.tensor([0.0, 1.0, 1.0])  # boundary at step 1!
        adv_b, _ = SAPGTrainer.compute_gae_per_episode(rews_ep, vals_ep, dones_reset, gamma=0.99, gae_lambda=0.95)
        # Step 1 has done=1.0 -> advantage MUST be strictly r[1] - v[1] = 1.5 (zero leakage from r[2]=100!)
        assert float(adv_b[1].item()) == pytest.approx(1.5, abs=1e-6)

        # Verify update_policy updates BOTH generalist and specialists cleanly
        gen_w_before = sapg.generalist.mean_head.weight.detach().clone()
        spec_w_before = sapg.specialists[0].mean_head.weight.detach().clone()
        metrics = sapg.update_policy(batch)
        assert np.isfinite(metrics["total_loss"]) and metrics["grad_norm"] >= 0.0
        assert not torch.allclose(sapg.generalist.mean_head.weight, gen_w_before)
        assert not torch.allclose(sapg.specialists[0].mean_head.weight, spec_w_before)

        # PerturbationAugmentedSFTHarvester running real MuJoCo rollouts with all 3 perturbation kinds
        harvester = PerturbationAugmentedSFTHarvester(
            state_dim=62, action_dim=62, action_horizon=16, image_size=(64, 80), sim_env=sim_env
        )
        sft_ep = harvester.harvest_episode(v2d_res)
        assert sft_ep["states"].shape == (T, 62)
        assert sft_ep["action_chunks"].shape == (T, 16, 62)
        assert sft_ep["video_context"].shape == (5, 3, 64, 80)
        assert {ev.kind for ev in sft_ep["perturbation_events"]} == {
            "action_burst", "object_pose_teleport", "robot_joint_teleport"
        }
    finally:
        sim_env.close()
