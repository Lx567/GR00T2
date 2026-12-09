"""
Comprehensive Unit & Integration Tests for Agentic GR00T 2, Unitree G1 Humanoid Control,
Real-Time Deployment (Serving, FP8, CUDA Graphs, RTC, Phase-Retiming), and GearArena Evaluation (Eqs. 4-8, 21).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from groot2.agentic import (
    ASPIREOrchestrator,
    ASPIRESubtaskStep,
    BimanualRobotState,
    CaPPrimitivesLibrary,
    GR00T2MCPServer,
    SafetyWorkspaceConfig,
    StepEndDetector,
    VisualSteeringHarness,
    VisualSteeringTarget,
    YAM6DoFKinematics,
    drop_any_object,
    flip_tractor,
    format_visual_steering_instruction,
    move_to_joints,
    move_to_pose,
    nudge_object,
    open_both_grippers,
    pull_battatplane_tail,
    retract_to_safe_pose,
    set_gripper,
    singulate_clutter,
)
from groot2.configs.model_config import GR00T2Config
from groot2.deployment import (
    MANIPULATION_PHASES,
    YAM_GRIPPER_INDICES,
    AcceleratorEngine,
    AgenticSpeedScheduleSearcher,
    DeploymentManifest,
    NoisyPrefixRTCController,
    PhaseConditionedRetimer,
    PolicyServer,
    RobotClient,
    SubtaskPhasePredictor,
    WaypointBuffer,
    c2_quintic_hermite_splice,
    compute_camera_history_digest,
    compute_cross_handoff_jerk,
    compute_third_difference_jerk,
    evaluate_episodes_handoff_jerk,
    natural_cubic_spline_interp,
    optimize_cross_chunk_jerk,
)
from groot2.evaluation import GearArenaEvaluator, SharedSceneTrial
from groot2.humanoid import (
    CMAESReal2SimOptimizer,
    FiniteScalarQuantizer,
    Real2SimSceneParams,
    SONICMotionTokenizer,
    SONICWholeBodyController,
    UnitreeG1Config,
    UnitreeG1LocoManipulationCoordinator,
)
from groot2.models.wam import GR00T2WorldActionModel


def test_cap_primitives_yam_dh_ik_canonical_32d_collision_guard_and_fig6_primitives() -> None:
    """Verify YAM 6-DoF DH FK/IK (<1e-4m), analytical Jacobian, canonical 32-D (9,19), collision guard, & Fig. 6 primitives."""
    # 1. Real 6-DoF YAM DH FK/IK round-trip + finite-difference Jacobian verification
    for arm, target_pose in [
        ("left", np.array([0.42, 0.22, 0.28, 0.1, math.pi * 0.9, -0.2], dtype=np.float64)),
        ("right", np.array([0.44, -0.20, 0.26, -0.1, math.pi * 0.9, 0.25], dtype=np.float64)),
    ]:
        q_sol, pos_err, ori_err = YAM6DoFKinematics.inverse_kinematics(target_pose, arm=arm)
        assert pos_err < 1e-4, f"YAM {arm} IK pos_err={pos_err} >= 1e-4 m"
        assert ori_err < 1e-3, f"YAM {arm} IK ori_err={ori_err} >= 1e-3 rad"
        fk_pose = YAM6DoFKinematics.forward_kinematics(q_sol, arm=arm)
        assert np.linalg.norm(fk_pose[:3] - target_pose[:3]) < 1e-4

        # Analytical geometric Jacobian positional rows vs central finite differences
        J_ana = YAM6DoFKinematics.geometric_jacobian(q_sol, arm=arm)
        eps = 1e-6
        J_num_v = np.zeros((3, 6), dtype=np.float64)
        for j in range(6):
            qp = q_sol.copy()
            qm = q_sol.copy()
            qp[j] += eps
            qm[j] -= eps
            p_plus = YAM6DoFKinematics.forward_kinematics_matrix(qp, arm=arm)[:3, 3]
            p_minus = YAM6DoFKinematics.forward_kinematics_matrix(qm, arm=arm)[:3, 3]
            J_num_v[:, j] = (p_plus - p_minus) / (2.0 * eps)
        assert np.allclose(J_ana[:3, :], J_num_v, atol=1e-5)

    # 2. Canonical YAM 32-D layout: grippers strictly at indices (9, 19)
    safety = SafetyWorkspaceConfig()
    robot = BimanualRobotState(safety_config=safety)
    cap = CaPPrimitivesLibrary(robot=robot, safety_config=safety)

    set_gripper(0.25, arm="left", robot=robot)
    set_gripper(0.80, arm="right", robot=robot)
    prop = robot.get_proprio_vector()
    assert prop.shape == (32,)
    assert prop[9] == pytest.approx(0.25, abs=1e-5)
    assert prop[19] == pytest.approx(0.80, abs=1e-5)
    decoded = BimanualRobotState.decode_action_32d(prop)
    assert decoded["left_gripper"] == pytest.approx(0.25, abs=1e-5)
    assert decoded["right_gripper"] == pytest.approx(0.80, abs=1e-5)
    assert np.allclose(decoded["left_pose"][:3], robot.left_pose[:3], atol=1e-5)
    assert np.allclose(decoded["right_pose"][:3], robot.right_pose[:3], atol=1e-5)

    # 3. Workspace clamping & joint-limit clamping
    res_oob = cap.move_to_pose([2.5, -1.8, 1.5, 0.0, np.pi, 0.0], arm="left")
    assert res_oob.success and res_oob.was_clamped_by_safety_guard
    assert safety.validate_cartesian_pose(res_oob.final_pose)

    res_j = move_to_joints([5.0, -5.0, 0.0, -1.5, 0.0, 1.2], arm="right", robot=robot)
    assert res_j.success and res_j.was_clamped_by_safety_guard
    assert safety.validate_joints(res_j.final_joints)

    # 4. Full-trajectory inter-arm collision guard: command left arm right onto right arm!
    cap.move_to_pose([0.45, 0.0, 0.25, 0.0, np.pi, 0.0], arm="right")
    other_xyz = robot.right_pose[:3].copy()
    res_col = cap.move_to_pose([other_xyz[0], other_xyz[1], other_xyz[2], 0.0, np.pi, 0.0], arm="left")
    assert res_col.success
    dists = np.linalg.norm(res_col.trajectory[:, :3] - other_xyz[None, :], axis=-1)
    assert float(np.min(dists)) >= safety.min_inter_arm_distance - 1e-4, (
        f"Inter-arm collision clearance violated! min_dist={float(np.min(dists)):.4f} < {safety.min_inter_arm_distance}"
    )

    # 5. Asymmetric retract_to_safe_pose(arm="both") must NOT crash when left & right step counts differ!
    cap.move_to_pose([0.62, 0.30, 0.12, 0.0, np.pi, 0.0], arm="left")
    cap.move_to_pose(safety.safe_retract_right_pose, arm="right")
    res_ret = retract_to_safe_pose(arm="both", robot=robot, open_grippers_first=True)
    assert res_ret.success
    assert robot.left_gripper == pytest.approx(1.0)
    assert robot.right_gripper == pytest.approx(1.0)

    # 6. All Fig. 6 primitives execute cleanly
    assert open_both_grippers(robot=robot).success
    assert drop_any_object(arm="both", robot=robot).success
    assert nudge_object([0.45, 0.12, 0.04], direction_xy=[1.0, 0.0], distance=0.05, arm="left", robot=robot).success
    assert singulate_clutter(min_separation=0.10, arm="left", robot=robot).success
    assert flip_tractor(object_name="red_block", arm="left", robot=robot).success
    assert pull_battatplane_tail(object_name="blue_cup", pull_distance=0.06, arm="right", robot=robot).success


def test_mcp_server_neural_wam_execution_live_preemption_rgbd_localization_and_jsonrpc() -> None:
    """Verify JSON-RPC 2.0 MCP server, RGB-D segmentation localization, real neural WAM execution, and mid-chunk preemption."""
    torch.manual_seed(7)
    cfg = GR00T2Config.debug(variant="standard")
    wam = GR00T2WorldActionModel(cfg).eval()
    server = GR00T2MCPServer(wam_model=wam)

    # 1. JSON-RPC 2.0 handshake, tools/list, resources/list, resources/read
    init_resp = server.handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert "protocolVersion" in init_resp["result"]
    rpc_list = server.handle_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    tool_names = {t["name"] for t in rpc_list["result"]["tools"]}
    required_tools = {
        "wam_act",
        "stop_wam",
        "get_image",
        "get_robot_state",
        "localize_object",
        "drop_any_object",
        "flip_tractor",
        "pull_battatplane_tail",
        "retract_to_safe_pose",
    }
    assert required_tools.issubset(tool_names)

    res_list = server.handle_jsonrpc({"jsonrpc": "2.0", "id": 3, "method": "resources/list"})
    assert len(res_list["result"]["resources"]) >= 3
    ctx = server.get_agent_context()
    assert "AGENTS.md" in ctx and "SKILL.md" in ctx and "task.md" in ctx

    # 2. Multi-view RGB-D & canonical 32-D proprio
    img_res = server.call_tool("get_image", {"camera_name": "top"})["result"]
    assert img_res["shape"] == [224, 320, 3]
    assert img_res["depth_m"].shape == (224, 320)
    state_res = server.call_tool("get_robot_state")["result"]
    assert state_res["proprio_32d"].shape == (32,)

    # 3. Real RGB-D segmentation localize_object (NO obj["pos"] shortcut!)
    true_pos = np.array([0.46, 0.14, 0.04], dtype=np.float64)
    server.robot.objects["red_block"]["pos"] = true_pos.copy()
    loc = server.call_tool("localize_object", {"query_text": "red_block", "camera_name": "top"})["result"]
    assert loc["backend"] == "rgbd_visual_segmentation"
    assert loc["mask_area_px"] > 0
    assert np.linalg.norm(np.asarray(loc["point_3d"])[:2] - true_pos[:2]) < 0.06

    # Verify custom pluggable localizer backend is honored cleanly
    called_custom = {"n": 0}

    def _custom_loc(rgb, depth, query, cam):
        called_custom["n"] += 1
        assert rgb.shape == (224, 320, 3) and depth.shape == (224, 320)
        return {"uv": (150, 110), "point_3d": [0.45, 0.1, 0.04], "confidence": 0.99, "backend": "sam3_hook"}

    srv_custom = GR00T2MCPServer(localizer_backend=_custom_loc)
    loc_c = srv_custom.localize_object("red_block", "top")
    assert called_custom["n"] == 1 and loc_c["backend"] == "sam3_hook"

    # 4. Real neural WAM execution in wam_act + TRUE live mid-chunk stop_wam() preemption!
    steps_seen = []

    def _preempt_at_3(step_idx: int, _state: dict, _frame: np.ndarray) -> None:
        steps_seen.append(step_idx)
        if step_idx >= 3:
            server.stop_wam()

    pre_step_count = server.robot.step_count
    wam_res = server.wam_act(
        instruction="grasp the red_block",
        visual_target_uv=list(loc["uv"]),
        arm="left",
        action_type="grasp",
        max_steps=12,
        step_callback=_preempt_at_3,
    )
    assert wam_res["overlay_image"].shape == (224, 320, 3)
    assert wam_res["preempted"] is True
    assert 1 <= wam_res["executed_steps"] <= 4, f"Expected mid-chunk stop around step 3, got {wam_res['executed_steps']}"
    assert server.robot.step_count > pre_step_count
    assert len(steps_seen) >= 3


def test_aspire_honest_retry_verification_dev_seed_selection_and_visual_steering_preemption() -> None:
    """Verify ASPIRE honest retry_succeeded=False on unrecovered failure, dev-seed selection, & closed-loop visual steering."""
    # 1. Clean ASPIRE execution + SHA-256 provenance
    aspire = ASPIREOrchestrator()
    report_clean = aspire.execute_task("Grocery Bagger")
    assert report_clean.success
    assert report_clean.completed_subtasks == report_clean.total_subtasks
    assert len(report_clean.program_sha256) == 64

    # 2. Injected recoverable grasp_slip fault -> recovers honestly
    report_recovery = aspire.execute_task("Box Sorting", inject_fault_at_step=1, fault_type="grasp_slip")
    assert report_recovery.success
    assert report_recovery.num_recoveries >= 1
    assert report_recovery.recovery_events[0].anomaly_type == "grasp_slip"
    assert report_recovery.recovery_events[0].retry_succeeded is True

    # 3. HONEST retry_succeeded=False when failure persists across retries!
    def _always_failing_planner(_task, _scene, _rgb, _tools):
        return [
            ASPIRESubtaskStep(
                step_id=0,
                name="impossible_grasp",
                mode="wam_act",
                tool_name="wam_act",
                tool_args={"instruction": "grasp phantom_object", "arm": "left", "action_type": "grasp", "max_steps": 4},
                expected_outcome="object_grasped:nonexistent_phantom_object",
                max_retries=1,
            )
        ]

    aspire_fail = ASPIREOrchestrator(max_retries_per_step=1, planner_backend=_always_failing_planner)
    report_fail = aspire_fail.execute_task("Impossible Task")
    assert report_fail.success is False
    assert report_fail.num_recoveries == 1
    assert report_fail.recovery_events[0].retry_succeeded is False, (
        "ASPIRE falsely marked an unrecovered retry as retry_succeeded=True!"
    )

    # 4. App. G.1 dev-seed executor selection
    dev_sel = aspire.select_default_executor("Box Sorting", dev_seeds=(51, 52))
    assert dev_sel["num_dev_seeds"] == 2
    assert dev_sel["default_executor"] in ("aspire_program", "groot2_standalone")

    # 5. Visual Steering Tab. 21 templates, overlays, 3 StepEndDetector reasons, & closed-loop preemption
    assert format_visual_steering_instruction("grasp the block", "left", "yam") == "use the left arm to grasp the block"
    assert format_visual_steering_instruction("grasp the block", "right", "dexter") == "grasp the block with the right hand"

    target_grasp = VisualSteeringTarget(
        subtask_index=0,
        target_name="red_block",
        uv=(160, 112),
        arm="left",
        action_type="grasp",
        instruction="use the left arm to grasp red_block",
    )
    assert target_grasp.marker_color_rgb == (255, 0, 255) and target_grasp.marker_shape == "disc"

    target_release = VisualSteeringTarget(
        subtask_index=1,
        target_name="target_bin",
        uv=(200, 140),
        arm="right",
        action_type="release",
        instruction="use the right arm to release into target_bin",
    )
    assert target_release.marker_color_rgb == (0, 255, 255) and target_release.marker_shape == "cross"

    detector = StepEndDetector(timeout_sec=45.0)
    detector.reset(initial_gripper_width=1.0)
    assert detector.check_step_end(current_gripper_width=0.05, elapsed_sec=1.2, target=target_grasp).reason == "gripper_transition"
    detector.reset(initial_gripper_width=1.0)
    assert detector.check_step_end(current_gripper_width=0.9, elapsed_sec=2.5, target=target_grasp, distance_to_target_m=0.01).reason == "vlm_completion"
    detector.reset(initial_gripper_width=1.0)
    assert detector.check_step_end(current_gripper_width=0.9, elapsed_sec=45.5, target=target_grasp).reason == "timeout"

    # Closed-loop preemption inside execute_steered_subtask via fast VLM trigger
    vlm_calls = {"n": 0}

    def _fast_vlm(_frame, _tgt, elapsed):
        vlm_calls["n"] += 1
        return elapsed >= 0.08

    harness_preempt = VisualSteeringHarness(vlm_completion_fn=_fast_vlm)
    harness_preempt.step_detector.vlm_check_interval_sec = 0.05
    step_out = harness_preempt.execute_steered_subtask(target_grasp, max_steps=25)
    assert step_out["closed_loop_monitored"] is True
    assert step_out["ended"] is True
    assert step_out["preempted_at_step"] is not None and step_out["preempted_at_step"] < 25
    assert vlm_calls["n"] >= 1

    ep = VisualSteeringHarness().run_episode("Sort red_block and blue_cup into target_bin")
    assert ep["num_subtasks"] == 4 and ep["all_ended_cleanly"]


def test_unitree_g1_sonic_64d_fsq_real_mujoco_physics_and_live_s2_s1_s0() -> None:
    """Verify official GEAR SONIC 64-D FSQ (action=66, state=31), real MuJoCo G1 29-DoF physics & fall detection, and live S2->S1->S0."""
    cfg = UnitreeG1Config()
    assert cfg.sonic_latent_dim == 64
    assert cfg.action_dim == 66
    assert cfg.state_dim == 31
    assert cfg.action_horizon == 80
    assert cfg.sonic_hz == pytest.approx(50.0)
    assert cfg.pd_hz == pytest.approx(1000.0)

    # 1. Straight-through FSQ gradient flow & bounded quantization in [-1, 1] + full [0, L-1] codebook bijection
    fsq = FiniteScalarQuantizer(levels=32, num_dims=32)
    z_in = torch.randn(2, 10, 32, requires_grad=True)
    q_codes, int_codes = fsq(z_in)
    assert q_codes.shape == (2, 10, 32) and int_codes.shape == (2, 10, 32)
    assert float(q_codes.abs().max().item()) <= 1.0 + 1e-5
    assert int(int_codes.min().item()) >= 0 and int(int_codes.max().item()) <= 31
    q_codes.sum().backward()
    assert z_in.grad is not None and float(z_in.grad.abs().sum().item()) > 0.0
    # Extreme sweep must cover both ends 0 and L-1=31 without even-level half_width rounding collision
    z_sweep = torch.linspace(-10.0, 10.0, 200).unsqueeze(-1).expand(200, 32)
    q_sw, c_sw = fsq(z_sweep)
    assert float(q_sw.abs().max().item()) <= 1.0 + 1e-5
    assert int(c_sw.min().item()) == 0 and int(c_sw.max().item()) == 31

    # 2. Official 64-D SONICMotionTokenizer encode/decode shapes
    tokenizer = SONICMotionTokenizer(num_dof=cfg.num_body_dof, latent_dim=cfg.sonic_latent_dim)
    q_dummy = torch.randn(2, 80, 29) * 0.1
    z_sonic = tokenizer.encode(q_dummy)
    assert z_sonic.shape == (2, 80, 64)
    q_dec, dq_dec = tokenizer.decode(z_sonic)
    assert q_dec.shape == (2, 80, 29) and dq_dec.shape == (2, 80, 29)

    # 3. Real MuJoCo Unitree G1 29-DoF physics + real fall detection
    s0 = SONICWholeBodyController(config=cfg)
    try:
        assert s0.physics_backend.startswith("mujoco_")
        assert s0.mj_model.nv >= 35  # 6-DoF floating base + 29 body joints
        prop = s0.get_proprioceptive_state()
        assert prop["state_31d"].shape == (31,)
        assert s0.is_fallen() is False

        # Trigger real physical fall detection by dropping pelvis height below threshold
        s0.mj_data.qpos[2] = 0.25
        s0._sync_state_from_mujoco()
        assert s0.is_fallen() is True
        s0.reset()
        assert s0.is_fallen() is False

        # 4. Live S2 -> S1 (real neural GR00T2 Turbo WAM!) -> S0 (50 Hz / 1000 Hz MuJoCo PD)
        torch.manual_seed(17)
        wam_turbo = GR00T2WorldActionModel(GR00T2Config.debug(variant="turbo")).eval()
        coordinator = UnitreeG1LocoManipulationCoordinator(
            g1_config=cfg,
            sonic_controller=s0,
            wam_turbo_model=wam_turbo,
        )
        plans = coordinator.s2_plan_task("Walk to table and pick up red box")
        cyc = coordinator.step_1hz_cycle(plans[0], cycle_index=0)
        assert cyc["used_neural_s1"] is True
        assert cyc["s1_predicted_horizon"] == 80
        assert cyc["s1_action_dim"] == 66
        assert cyc["s0_executed_sonic_steps"] == 50
        assert cyc["pd_executed_substeps"] == 1000
        assert cyc["is_balanced"] is True and cyc["is_fallen"] is False
        assert cyc["physics_backend"].startswith("mujoco_")
    finally:
        s0.close()


def test_cma_es_real2sim_mujoco_physics_gate_discrimination_and_convergence() -> None:
    """Verify real MuJoCo CMA-ES 30-frame pull + 100-frame hold gate fails slippery/bad scenes and passes converged scenes."""
    opt = CMAESReal2SimOptimizer(population_size=48, seed=42)
    pop = opt.ask()
    assert pop.shape == (48, 9)

    # 1. Low-friction / misaligned scene MUST FAIL the real MuJoCo pull + hold validity gate!
    bad_scene = Real2SimSceneParams(
        table_height=0.60,
        table_xy_offset=(0.08, -0.08),
        object_scale=0.80,
        friction_coeff=0.05,
        contact_stiffness=800.0,
        wrist_mount_offset=(0.04, 0.04, 0.04),
    )
    bad_eval = opt.evaluate_candidate(bad_scene)
    assert bad_eval.physics_backend == "mujoco"
    assert bad_eval.passed_both is False, f"Bad slippery/misaligned scene should FAIL MuJoCo gate! {bad_eval}"

    # 2. Well-aligned high-friction scene matching reference grasp MUST PASS both 30-frame pull & 100-frame hold!
    good_scene = Real2SimSceneParams(
        table_height=opt.ground_truth.table_height,
        table_xy_offset=opt.ground_truth.table_xy_offset,
        object_scale=opt.ground_truth.object_scale,
        friction_coeff=1.20,
        contact_stiffness=opt.ground_truth.contact_stiffness,
        wrist_mount_offset=opt.ground_truth.wrist_mount_offset,
    )
    good_eval = opt.evaluate_candidate(good_scene)
    assert good_eval.physics_backend == "mujoco"
    assert good_eval.both_fingers_contact is True
    assert good_eval.lift_height_m >= 0.03
    assert good_eval.passed_both is True, f"Aligned high-friction scene should PASS MuJoCo gate! {good_eval}"

    # 3. CMA-ES optimization improves objective loss and passes real MuJoCo validity gate
    res = opt.optimize(num_generations=6)
    assert res["population_size"] == 48
    assert res["physics_backend"] == "mujoco"
    assert res["final_evaluation"].total_objective_loss <= res["initial_evaluation"].total_objective_loss
    assert res["passed_validity_gate"] is True


def test_deployment_serving_fp8_cuda_graph_async_prefetch_digest_http_rpc_and_waypoints() -> None:
    """Verify AcceleratorEngine telemetry, async prefetch, SHA-256 digest guard, HTTP RPC, WaypointBuffer, and live CUDA FP8+CUDAGraph."""
    torch.manual_seed(42)
    wam_cpu = GR00T2WorldActionModel(GR00T2Config.debug(variant="standard"))
    video_a = np.random.uniform(-1.0, 1.0, size=(1, 3, 5, 3, 224, 320)).astype(np.float32)
    video_b = np.random.uniform(-1.0, 1.0, size=(1, 3, 5, 3, 224, 320)).astype(np.float32)
    state = np.random.randn(1, 32).astype(np.float32)

    # 1. CPU AcceleratorEngine + PolicyServer + RobotClient + non-blocking prefetch + SHA-256 mismatch + HTTP RPC
    with AcceleratorEngine(
        model=wam_cpu,
        precision="fp32",
        use_cuda_graph=True,  # MUST honestly remain False on CPU!
        default_schedule="2v4a",
        device="cpu",
        offload_text_encoder_to_cpu=True,
    ) as engine:
        assert engine.cuda_graph_captured is False, "CPU engine falsely claimed CUDA Graph capture!"
        assert engine.text_encoder_device.type == "cpu"

        # Manifest validation
        manifest = engine.build_deployment_manifest()
        ok, mismatches = engine.validate_deployment_manifest(manifest, raise_on_mismatch=False)
        assert ok is True and mismatches == []
        bad_manifest = manifest.to_dict()
        bad_manifest["precision"] = "fp8"
        ok_bad, mm_bad = engine.validate_deployment_manifest(bad_manifest, raise_on_mismatch=False)
        assert ok_bad is False and len(mm_bad) >= 1

        with PolicyServer(engine=engine) as server:
            client = RobotClient(server=server, session_id="yam_0", embodiment="yam", default_schedule="2v4a")

            # Non-blocking async prefetch (`wait=False` default!)
            pf = client.prefetch_frames(video_a, wait=False)
            assert pf["status"] == "prefetch_submitted"
            assert pf["camera_digest"] == compute_camera_history_digest(video_a)
            assert "future" in pf

            resp = client.request_action_chunk(
                state=state,
                instruction="pick up red block",
                solver_schedule="2v4a",
                camera_digest=pf["camera_digest"],
            )
            assert resp["vae_prefetch_hit"] is True
            assert resp["prefetch_digest_verified"] is True
            assert resp["actions"].shape == (1, 48, 32)
            # Non-zero DiT joint & cached telemetry (verifying key fix!)
            assert resp["joint_steps"] == 2
            assert resp["cached_action_steps"] == 2

            telem = client.get_telemetry()
            assert telem["num_calls"] == 1
            assert telem["total_joint_steps"] == 2
            assert telem["total_cached_action_steps"] == 2
            assert telem["vae_prefetch_hit_rate"] == pytest.approx(1.0)

            # SHA-256 digest mismatch rejection: prefetch video_a, infer with different video_b!
            client.prefetch_frames(video_a, wait=True)
            resp_mm = client.request_action_chunk(
                state=state,
                history_video=video_b,
                instruction="pick up red block",
                solver_schedule="1v2a",
            )
            assert resp_mm["vae_prefetch_hit"] is False
            assert resp_mm["prefetch_digest_mismatch"] is True
            assert engine.prefetch_digest_mismatches >= 1

            # Local HTTP/JSON-RPC transport round-trip
            url = server.start_http_server(host="127.0.0.1", port=0)
            http_client = RobotClient(server_url=url, session_id="yam_http", embodiment="yam", default_schedule="1v2a")
            pf_http = http_client.prefetch_frames(video_a, wait=False)
            assert pf_http["status"] == "prefetch_submitted"
            resp_http = http_client.request_action_chunk(
                state=state,
                instruction="grasp cup over http",
                solver_schedule="1v2a",
                camera_digest=pf_http["camera_digest"],
            )
            assert resp_http["actions"].shape == (1, 48, 32)
            assert resp_http["vae_prefetch_hit"] is True
            http_client.close()

            # Timestamped WaypointBuffer expiration filtering (App. K.5.3)
            wp_buf = WaypointBuffer(control_hz=25.0, expiration_tolerance_s=0.002)
            wp_buf.load_chunk(resp["actions"], chunk_start_time_s=10.0)
            valid_wps, n_expired = wp_buf.filter_expired(current_time_s=10.16)  # 4 steps @ 0.04s elapsed
            assert n_expired == 4 and len(valid_wps) == 44
            assert valid_wps[0].step_index == 4

    # 2. LIVE CUDA FP8 + CUDAGraphDiTRunner + App. I.1 Numerical Fidelity Gate (runs on RTX 4060 Ti SM 8.9!)
    if torch.cuda.is_available():
        torch.manual_seed(99)
        wam_cuda = GR00T2WorldActionModel(GR00T2Config.debug(variant="standard"))
        with AcceleratorEngine(
            model=wam_cuda,
            precision="fp8",
            use_cuda_graph=True,
            default_schedule="2v4a",
            device="cuda",
            offload_text_encoder_to_cpu=True,
        ) as cuda_eng:
            assert cuda_eng.text_encoder_device.type == "cpu"
            fp8_info = cuda_eng.fp8_summary()
            assert fp8_info["fp8_enabled"] is True
            assert fp8_info["num_quantized_dit_linears"] > 0
            assert fp8_info["num_untouched_norm_layers"] > 0

            # Calibrate FP8 activation scales and re-capture CUDA graphs cleanly
            cal_info = cuda_eng.calibrate_fp8(num_synthetic_samples=2)
            assert cal_info["calibrated"] is True
            assert cuda_eng.enable_cuda_graph(solver_schedule="2v4a") is True
            assert cuda_eng.cuda_graph_captured is True
            assert cuda_eng.cuda_graph_stats["num_captured_graphs"] >= 2

            # Execute live accelerated CUDA inference and verify graph replay + telemetry
            z_hist_cuda = torch.randn(
                (1, 3, 2, wam_cuda.config.vae_latent_channels, wam_cuda.config.latent_height, wam_cuda.config.latent_width),
                device="cuda",
                dtype=torch.float32,
            )
            st_cuda = torch.randn((1, 32), device="cuda", dtype=torch.float32)
            out_cuda = cuda_eng.infer(
                history_video=z_hist_cuda,
                state=st_cuda,
                instructions="pick up red block on gpu",
                embodiment_tag="yam",
                solver_schedule="2v4a",
            )
            assert out_cuda["cuda_graph_replayed"] is True
            assert out_cuda["joint_steps"] == 2 and out_cuda["cached_action_steps"] == 2
            cg_stats = cuda_eng.cuda_graph_stats
            assert cg_stats["replay_joint_count"] > 0 and cg_stats["replay_cached_count"] > 0

            # App. I.1 Numerical Fidelity Gate vs eager BF16 baseline (MSE < 1e-3!)
            fidelity = cuda_eng.verify_numerical_fidelity(
                history_video=z_hist_cuda,
                state=st_cuda,
                instructions="pick up red block on gpu",
                embodiment_tag="yam",
                solver_schedule="2v4a",
                mse_threshold=1e-3,
                seed=777,
            )
            assert fidelity["passed"] is True, f"CUDA FP8+CUDAGraph fidelity gate failed: {fidelity}"
            assert fidelity["mse"] < 1e-3

            # Regression guard (#33): allocating & capturing a second CUDA Graph engine (`turbo`)
            # must NOT corrupt `cuda_eng`'s captured autocast weight buffers on subsequent replay!
            wam_turbo_cuda = GR00T2WorldActionModel(GR00T2Config.debug(variant="turbo"))
            with AcceleratorEngine(
                model=wam_turbo_cuda,
                precision="fp8",
                use_cuda_graph=True,
                default_schedule="1v2a",
                device="cuda",
            ) as cuda_eng_turbo:
                assert cuda_eng_turbo.cuda_graph_captured is True
                z_turbo_cuda = torch.randn(
                    (
                        1,
                        3,
                        2,
                        wam_turbo_cuda.config.vae_latent_channels,
                        wam_turbo_cuda.config.latent_height,
                        wam_turbo_cuda.config.latent_width,
                    ),
                    device="cuda",
                    dtype=torch.float32,
                )
                fid_turbo = cuda_eng_turbo.verify_numerical_fidelity(
                    history_video=z_turbo_cuda,
                    state=st_cuda,
                    instructions="turbo gpu test",
                    embodiment_tag="yam",
                    solver_schedule="1v2a",
                    mse_threshold=1e-3,
                    seed=888,
                )
                assert fid_turbo["passed"] is True and fid_turbo["mse"] < 1e-3

                # Now replay the FIRST engine AFTER second engine allocated/captured on CUDA!
                out_replay_after = cuda_eng.infer(
                    history_video=z_hist_cuda,
                    state=st_cuda,
                    instructions="replay after second engine",
                    embodiment_tag="yam",
                    solver_schedule="2v4a",
                )
                assert torch.isfinite(out_replay_after["actions"]).all()
                fid_after = cuda_eng.verify_numerical_fidelity(
                    history_video=z_hist_cuda,
                    state=st_cuda,
                    instructions="replay fidelity check",
                    embodiment_tag="yam",
                    solver_schedule="2v4a",
                    mse_threshold=1e-3,
                    seed=777,
                )
                assert fid_after["passed"] is True and fid_after["mse"] < 1e-3


def test_rtc_neural_wam_conditioning_c2_quintic_splice_cross_handoff_jerk_and_phase_retiming() -> None:
    """Verify neural WAM RTC conditioning, opt-in C2 quintic splice, exact 3-stencil handoff jerk, neural phase predictor, & C2 spline retiming."""
    torch.manual_seed(123)

    # 1. Exact 3-stencil cross-handoff jerk + canonical YAM gripper (9, 19) exclusion
    t_grid = np.linspace(0.0, 2.0, 50)[:, None]
    traj_32d = np.sin(2.0 * np.pi * t_grid) * np.ones((1, 32))
    traj_32d[24:, :] += 0.5  # jump at handoff b=24
    ho_base = compute_cross_handoff_jerk(traj_32d, handoff_indices=[24], dt=0.04, exclude_indices=YAM_GRIPPER_INDICES)
    assert ho_base["stencil_starts"] == [21, 22, 23]  # exact 3 crossing stencils {b-3, b-2, b-1}
    assert ho_base["num_stencils"] == 3

    # Inject a huge spike strictly on YAM gripper indices (9, 19) -> excluded jerk MUST remain identical!
    traj_grip_spike = traj_32d.copy()
    traj_grip_spike[23:26, [9, 19]] += 1000.0
    ho_spike = compute_cross_handoff_jerk(
        traj_grip_spike, handoff_indices=[24], dt=0.04, exclude_indices=YAM_GRIPPER_INDICES
    )
    assert ho_spike["peak_jerk"] == pytest.approx(ho_base["peak_jerk"], abs=1e-9)

    ep_agg = evaluate_episodes_handoff_jerk(
        [(traj_32d, [24]), (traj_32d * 1.2, [24])],
        dt=0.04,
        exclude_indices=YAM_GRIPPER_INDICES,
    )
    assert ep_agg["num_episodes"] == 2 and ep_agg["total_stencils"] == 6
    assert ep_agg["global_peak_jerk"] >= ep_agg["episode_weighted_p95_jerk"] > 0.0

    # 2. Live Neural WAM Noisy-Prefix RTC Conditioning (d=4 -> 160ms, d=8 -> 320ms @ 25Hz)
    wam = GR00T2WorldActionModel(GR00T2Config.debug(variant="standard")).eval()
    obs_seq = [
        {
            "history_video": torch.randn(1, 3, 2, wam.config.vae_latent_channels, wam.config.latent_height, wam.config.latent_width),
            "state": torch.randn(1, 32),
            "instruction": "pick and place block",
            "embodiment": "yam",
        }
        for _ in range(2)
    ]
    rtc_neural = NoisyPrefixRTCController(
        control_hz=25.0,
        delay_steps=4,
        chunk_horizon=48,
        execute_steps=16,
        model=wam,
        embodiment_tag="yam",
        solver_schedule="1v2a",
        gripper_indices=YAM_GRIPPER_INDICES,
    )
    assert rtc_neural.delay_ms == pytest.approx(160.0)
    neural_cmp = rtc_neural.compare_rtc_vs_naive(
        model=wam,
        observations=obs_seq,
        apply_c2_postfilter=False,
        replan_interval=16,
        seed=42,
    )
    assert neural_cmp["used_neural_wam_conditioning"] is True
    assert neural_cmp["applied_c2_postfilter"] is False
    assert neural_cmp["rtc_committed_prefixes"][1].shape == (4, 32)
    # Verify committed_action_prefix genuinely changed WAM output vs naive async (matched noise!)
    assert not np.allclose(neural_cmp["rtc_raw_chunks"][1], neural_cmp["naive_raw_chunks"][1], atol=1e-6)

    # 3. Explicit opt-in C2 quintic Hermite splice reduces handoff jerk for d=4 (160ms) & d=8 (320ms)
    t48 = np.linspace(0.0, 1.0, 48)[:, None]
    chunk_1 = np.sin(2.0 * np.pi * t48) * np.ones((1, 8))
    chunk_2 = (np.sin(2.0 * np.pi * (t48 + 0.5)) + 0.35) * np.ones((1, 8))
    spliced_direct = c2_quintic_hermite_splice(chunk_1[:4], chunk_2, crossfade_steps=6, dt=0.04)
    assert np.allclose(spliced_direct[:4], chunk_1[:4], atol=1e-12)

    for d_steps, expected_ms in [(4, 160.0), (8, 320.0)]:
        rtc_off = NoisyPrefixRTCController(control_hz=25.0, delay_steps=d_steps, chunk_horizon=48, execute_steps=24)
        assert rtc_off.delay_ms == pytest.approx(expected_ms)
        cmp_res = rtc_off.compare_rtc_vs_naive([chunk_1, chunk_2], apply_c2_postfilter=True)
        assert cmp_res["used_neural_wam_conditioning"] is False
        assert cmp_res["applied_c2_postfilter"] is True
        assert cmp_res["rtc_peak_jerk"] < cmp_res["naive_peak_jerk"]
        assert cmp_res["peak_jerk_reduction_pct"] > 10.0

    # 4. Pure-neural SubtaskPhasePredictor (no t/(H-1) leak!) + trainable fit_on_phase_annotations
    predictor = SubtaskPhasePredictor(embodiment="yam")
    # Constant-velocity straight-line chunk has identical local kinematics at every step (no artificial episode-progress bias!)
    const_vel_chunk = np.zeros((24, 32), dtype=np.float64)
    for t in range(24):
        const_vel_chunk[t, 0] = 0.05 * t
        const_vel_chunk[t, 9] = 1.0
        const_vel_chunk[t, 19] = 1.0
    pred_cv = predictor.predict_phases(const_vel_chunk)
    assert pred_cv["prediction_mode"] == "neural"
    assert np.allclose(pred_cv["logits"][2], pred_cv["logits"][-3], atol=1e-5), (
        "SubtaskPhasePredictor leaked temporal index t/(H-1) into constant-velocity chunk!"
    )

    # Trainable neural phase classifier converges cleanly on phase annotations
    rng = np.random.default_rng(19)
    n_per_cls = 12
    x_train = []
    y_train = []
    for cls_id in range(len(MANIPULATION_PHASES)):
        center = np.zeros(predictor.in_dim, dtype=np.float32)
        center[cls_id % predictor.in_dim] = 3.0
        center[(cls_id + 6) % predictor.in_dim] = -2.0
        x_train.append(center[None, :] + 0.15 * rng.standard_normal((n_per_cls, predictor.in_dim)).astype(np.float32))
        y_train.extend([cls_id] * n_per_cls)
    fit_res = predictor.fit_on_phase_annotations(np.concatenate(x_train, axis=0), y_train, steps=120, lr=1e-2)
    assert fit_res["final_loss"] < fit_res["initial_loss"]
    assert fit_res["train_accuracy"] >= 0.85

    # 5. True C2 Natural Cubic Spline interpolation + cross-chunk jerk optimization + AgenticSpeedScheduleSearcher
    t_knots = np.linspace(0.0, 2.0, 11)
    y_knots = np.stack([np.sin(t_knots), np.cos(t_knots)], axis=-1)
    y_at_knots = natural_cubic_spline_interp(t_knots, y_knots, t_knots)
    assert np.allclose(y_at_knots, y_knots, atol=1e-10)

    retimer = PhaseConditionedRetimer(control_hz=30.0)
    retime_out = retimer.retime_chunk(chunk_1)
    assert retime_out["prediction_mode"] == "neural"
    assert retime_out["spline_continuity"] == "C2_natural_cubic"
    assert set(retime_out["phase_names"]).issubset(set(MANIPULATION_PHASES))
    assert retime_out["retimed_steps"] < retime_out["original_steps"]
    assert 1.15 <= retime_out["effective_speedup"] <= 3.0

    # Cross-chunk jerk optimizer strictly lowers boundary jerk on discontinuous consecutive chunks
    prev_tail = chunk_1[-4:]
    raw_concat = np.concatenate([prev_tail, chunk_2], axis=0)
    opt_next = optimize_cross_chunk_jerk(prev_tail, chunk_2, window_steps=8, jerk_weight=20.0, track_weight=1.0)
    opt_concat = np.concatenate([prev_tail, opt_next], axis=0)
    j_raw = compute_cross_handoff_jerk(raw_concat, [4], dt=1.0 / 30.0)["peak_jerk"]
    j_opt = compute_cross_handoff_jerk(opt_concat, [4], dt=1.0 / 30.0)["peak_jerk"]
    assert j_opt < j_raw

    # AgenticSpeedScheduleSearcher speeds up safe phases & backs off on failing phase
    searcher = AgenticSpeedScheduleSearcher(
        locked_phases=("pre_grasp_alignment", "contact_grasp", "precision_place"),
        max_multiplier=3.0,
        step_up=0.5,
    )

    def _sim_eval(sched):
        if sched["transport"] > 2.0:
            return {"success": False, "completion_time_s": 99.0, "failed_phase": "transport"}
        comp_t = sum(1.0 / max(sched[p], 1.0) for p in MANIPULATION_PHASES)
        return {"success": True, "completion_time_s": comp_t}

    search_res = searcher.search(_sim_eval, max_iterations=10)
    assert search_res["best_schedule"]["transport"] <= 2.0
    assert search_res["best_schedule"]["free_space_transit"] > 1.0
    assert search_res["best_schedule"]["contact_grasp"] == pytest.approx(1.0)
    assert search_res["time_reduction_pct"] > 0.0


def test_gear_arena_anchor_weight_eq7_task_ci_withholding_and_eq21_binomial_ceiling() -> None:
    """Verify GearArena anchor_weight=1.0, exact Eq. (7) per-pair task weights, <3 tasks CI withholding, and Eq. (21) ceiling."""
    evaluator = GearArenaEvaluator(num_bootstrap_resamples=500, convergence_tol=1e-9, seed=42)
    assert evaluator.anchor_weight == pytest.approx(1.0)

    # 1. Exact Eq. (7) per-pair per-task weight normalization:
    # task_1 has 3 valid scenes for (gr00t2, pi0) -> each weight = 1/3 (sum = 1.0),
    # while (gr00t2, open_vla) has only 1 valid scene -> weight = 1.0!
    eq7_trials = [
        SharedSceneTrial("task_1", "s0", {"gr00t2": 1.0, "pi0": 0.0, "open_vla": 0.0}),
        SharedSceneTrial("task_1", "s1", {"gr00t2": 1.0, "pi0": 1.0}),
        SharedSceneTrial("task_1", "s2", {"gr00t2": 1.0, "pi0": 0.0}),
        SharedSceneTrial("task_1", "s3", {"gr00t2": 0.0, "pi0": 0.0}),  # 0-0 tie dropped!
    ]
    matches_eq7, _ = evaluator.expand_trials_to_matches(eq7_trials)
    g_pi_weights = [m.weight for m in matches_eq7 if {m.policy_i, m.policy_j} == {"gr00t2", "pi0"}]
    g_ov_weights = [m.weight for m in matches_eq7 if {m.policy_i, m.policy_j} == {"gr00t2", "open_vla"}]
    assert len(g_pi_weights) == 3 and all(w == pytest.approx(1.0 / 3.0) for w in g_pi_weights)
    assert sum(g_pi_weights) == pytest.approx(1.0)
    assert len(g_ov_weights) == 1 and g_ov_weights[0] == pytest.approx(1.0)

    # 2. App. D.4 < 3 tasks CI withholding rule: 2-task dataset MUST withhold CIs!
    trials_2_tasks = [
        SharedSceneTrial("task_1", "scene_0", {"gr00t2": 1.0, "pi0": 0.0, "open_vla": 0.0}),
        SharedSceneTrial("task_1", "scene_1", {"gr00t2": 1.0, "pi0": 1.0, "open_vla": 0.0}),
        SharedSceneTrial("task_1", "scene_2", {"gr00t2": 0.0, "pi0": 0.0, "open_vla": 0.0}),
        SharedSceneTrial("task_2", "scene_0", {"gr00t2": 1.0, "pi0": 0.0, "open_vla": 0.0}),
        SharedSceneTrial("task_2", "scene_1", {"gr00t2": 1.0, "pi0": 1.0, "open_vla": 0.0}),
    ]
    res_2t = evaluator.evaluate_leaderboard(trials_2_tasks)
    assert all(res_2t["ci_withheld"][p] is True for p in res_2t["policies"])
    assert all(res_2t["ci_95"][p] == (None, None) for p in res_2t["policies"])
    assert all(e.ci_withheld is True and e.ci_low is None and e.ci_high is None for e in res_2t["leaderboard"])

    # 3. >= 3 tasks dataset publishes both 95% and 90% CIs + clean "bootstrap_samples" key + Eq. (6) & Eq. (8)
    trials_3_tasks = trials_2_tasks + [
        SharedSceneTrial("task_3", "scene_0", {"gr00t2": 1.0, "pi0": 0.0, "open_vla": 0.0}),
        SharedSceneTrial("task_3", "scene_1", {"gr00t2": 1.0, "pi0": 1.0, "open_vla": 0.0}),
        SharedSceneTrial("task_3", "scene_2", {"gr00t2": 1.0, "pi0": 0.0, "open_vla": 1.0}),
    ]
    res_3t = evaluator.evaluate_leaderboard(trials_3_tasks)
    assert res_3t["mm_max_diff"] < 1e-9
    assert res_3t["num_bootstrap_resamples"] == 500
    assert res_3t["bootstrap_samples"].shape == (500, 3)
    assert all(res_3t["ci_withheld"][p] is False for p in res_3t["policies"])
    for p in res_3t["policies"]:
        lo95, hi95 = res_3t["ci_95"][p]
        lo90, hi90 = res_3t["ci_90"][p]
        assert lo95 is not None and hi95 is not None and lo90 is not None and hi90 is not None
        assert lo95 <= lo90 <= hi90 <= hi95

    elos = list(res_3t["elo"].values())
    assert np.mean(elos) == pytest.approx(1500.0, abs=1e-5)
    assert res_3t["leaderboard"][0].policy_name == "gr00t2"

    # Eq. (8) paired bootstrap comparison & Elo expected win probability symmetry
    paired = evaluator.paired_bootstrap_comparison(
        res_3t["bootstrap_samples"], res_3t["policies"], "gr00t2", "open_vla"
    )
    assert paired["prob_a_beats_b"] > 0.5
    p_ab = evaluator.expected_win_probability(res_3t["elo"]["gr00t2"], res_3t["elo"]["pi0"])
    p_ba = evaluator.expected_win_probability(res_3t["elo"]["pi0"], res_3t["elo"]["gr00t2"])
    assert p_ab + p_ba == pytest.approx(1.0)
    assert p_ab > 0.5

    # 4. Exact Eq. (21) 1,000-repetition median binomial noise ceiling (1D & 2D [C, T])
    p_grid = np.array(
        [
            [0.20, 0.30, 0.25],
            [0.45, 0.50, 0.40],
            [0.65, 0.60, 0.70],
            [0.80, 0.85, 0.75],
            [0.92, 0.90, 0.95],
        ],
        dtype=np.float64,
    )
    ceil_low_n = evaluator.compute_binomial_noise_ceiling_eq21(p_grid, n_ct=10, num_repetitions=1000, seed=42)
    ceil_high_n = evaluator.compute_binomial_noise_ceiling_eq21(p_grid, n_ct=200, num_repetitions=1000, seed=42)
    assert ceil_low_n["num_repetitions"] == 1000
    assert ceil_low_n["noise_ceiling"] == ceil_low_n["noise_ceiling_median"]
    assert 0.50 < ceil_low_n["noise_ceiling"] < ceil_high_n["noise_ceiling"] <= 1.0

    # Sim-vs-Real correlation & binomial noise ceiling wrapper
    p_sim = [0.25, 0.45, 0.62, 0.78, 0.88, 0.92]
    p_real = [0.22, 0.48, 0.58, 0.75, 0.85, 0.90]
    corr_res = evaluator.compute_sim_real_correlation_and_noise_ceiling(
        p_sim=p_sim, p_real=p_real, n_sim=50, n_real=20
    )
    assert 0.85 <= corr_res["pearson_r"] <= 1.0
    assert 0.70 <= corr_res["noise_ceiling"] <= 1.0
    assert corr_res["fraction_of_noise_ceiling"] > 0.85
