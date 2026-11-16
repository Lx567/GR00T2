"""
Unit and Integration Tests for Agentic GR00T 2, Unitree G1 Humanoid Control,
Real-Time Deployment (Serving, RTC, Phase-Retiming), and GearArena Evaluation (Eqs. 4-8, 21).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from groot2.agentic.aspire import ASPIREOrchestrator
from groot2.agentic.cap_primitives import (
    BimanualRobotState,
    CaPPrimitivesLibrary,
    SafetyWorkspaceConfig,
    move_to_joints,
    move_to_pose,
    nudge_object,
    open_both_grippers,
    retract_to_safe_pose,
    set_gripper,
    singulate_clutter,
)
from groot2.agentic.mcp_server import GR00T2MCPServer
from groot2.agentic.visual_steering_agent import (
    StepEndDetector,
    VisualSteeringHarness,
    VisualSteeringTarget,
)
from groot2.configs.model_config import GR00T2Config
from groot2.deployment.phase_retiming import (
    MANIPULATION_PHASES,
    PhaseConditionedRetimer,
    SubtaskPhasePredictor,
)
from groot2.deployment.rtc_controller import (
    NoisyPrefixRTCController,
    compute_third_difference_jerk,
)
from groot2.deployment.serving import AcceleratorEngine, PolicyServer, RobotClient
from groot2.evaluation.gear_arena import GearArenaEvaluator, SharedSceneTrial
from groot2.humanoid.cma_es_real2sim import CMAESReal2SimOptimizer, Real2SimSceneParams
from groot2.humanoid.loco_manipulation import UnitreeG1LocoManipulationCoordinator
from groot2.humanoid.sonic_controller import (
    SONICMotionTokenizer,
    SONICWholeBodyController,
    UnitreeG1Config,
)
from groot2.models.wam import GR00T2WorldActionModel


def test_cap_primitives_and_safety_guards() -> None:
    """Tests CaP primitives (`move_to_pose`, `move_to_joints`, `set_gripper`, `nudge_object`, `singulate_clutter`) and safety clamping."""
    safety = SafetyWorkspaceConfig()
    robot = BimanualRobotState(safety_config=safety)
    cap = CaPPrimitivesLibrary(robot=robot, safety_config=safety)

    # Out-of-bounds Cartesian target should be clamped safely
    res_oob = cap.move_to_pose([2.5, -1.8, 1.5, 0.0, np.pi, 0.0], arm="left")
    assert res_oob.success
    assert res_oob.was_clamped_by_safety_guard
    assert safety.validate_cartesian_pose(res_oob.final_pose)

    # Joint-space motion with joint-limit clamping
    res_j = move_to_joints([5.0, -5.0, 0.0, -1.5, 0.0, 1.2], arm="right", robot=robot)
    assert res_j.success
    assert res_j.was_clamped_by_safety_guard
    assert safety.validate_joints(res_j.final_joints)

    # Gripper open/close & recovery primitives
    res_g = set_gripper(0.0, arm="left", robot=robot)
    assert res_g.gripper_width == pytest.approx(0.0)
    res_open = open_both_grippers(robot=robot)
    assert res_open.success
    assert robot.left_gripper == pytest.approx(1.0)
    assert robot.right_gripper == pytest.approx(1.0)

    res_nudge = nudge_object([0.45, 0.12, 0.04], direction_xy=[1.0, 0.0], distance=0.05, arm="left", robot=robot)
    assert res_nudge.success
    res_sing = singulate_clutter(min_separation=0.10, arm="left", robot=robot)
    assert res_sing.success
    res_ret = retract_to_safe_pose(arm="both", robot=robot, open_grippers_first=True)
    assert res_ret.success


def test_mcp_server_tools_and_jsonrpc() -> None:
    """Tests `GR00T2MCPServer` core tools (`wam_act`, `stop_wam`, `get_image`, `get_robot_state`, `localize_object`)."""
    server = GR00T2MCPServer()
    tools = server.list_tools()
    tool_names = {t["name"] for t in tools}
    assert {"wam_act", "stop_wam", "get_image", "get_robot_state", "localize_object"}.issubset(tool_names)

    # JSON-RPC tools/list
    rpc_list = server.handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert len(rpc_list["result"]["tools"]) >= 5

    # get_image & get_robot_state
    img_res = server.call_tool("get_image", {"camera_name": "top"})["result"]
    assert img_res["shape"] == [224, 320, 3]
    state_res = server.call_tool("get_robot_state")["result"]
    assert state_res["proprio_32d"].shape == (32,)

    # localize_object & wam_act with visual steering target
    loc = server.call_tool("localize_object", {"query_text": "red_block", "camera_name": "top"})["result"]
    assert len(loc["uv"]) == 2
    assert len(loc["point_3d"]) == 3

    wam_res = server.call_tool(
        "wam_act",
        {
            "instruction": "grasp the red_block",
            "visual_target_uv": list(loc["uv"]),
            "arm": "left",
            "action_type": "grasp",
            "max_steps": 15,
        },
    )["result"]
    assert wam_res["success"]
    assert wam_res["overlay_image"].shape == (224, 320, 3)

    stop_res = server.call_tool("stop_wam")["result"]
    assert stop_res["stopped"]


def test_aspire_orchestrator_and_fault_recovery() -> None:
    """Tests `ASPIREOrchestrator` hybrid task decomposition and closed-loop CaP fault recovery."""
    aspire = ASPIREOrchestrator()
    # Clean execution on Grocery Bagger
    report_clean = aspire.execute_task("Grocery Bagger")
    assert report_clean.success
    assert report_clean.completed_subtasks == report_clean.total_subtasks

    # Injected grasp_slip fault at step 1 on Box Sorting triggers CaP recovery and retry success
    report_recovery = aspire.execute_task("Box Sorting", inject_fault_at_step=1, fault_type="grasp_slip")
    assert report_recovery.success
    assert report_recovery.num_recoveries >= 1
    assert report_recovery.recovery_events[0].anomaly_type == "grasp_slip"


def test_visual_steering_and_step_end_detector() -> None:
    """Tests `VisualSteeringHarness` Magenta/Cyan disc/cross overlays and `StepEndDetector` 3 termination criteria."""
    harness = VisualSteeringHarness()
    target_grasp = VisualSteeringTarget(
        subtask_index=0,
        target_name="red_block",
        uv=(160, 112),
        arm="left",
        action_type="grasp",
        instruction="use left arm to grasp red_block",
    )
    assert target_grasp.marker_color_rgb == (255, 0, 255)  # Magenta
    assert target_grasp.marker_shape == "disc"

    target_release = VisualSteeringTarget(
        subtask_index=1,
        target_name="target_bin",
        uv=(200, 140),
        arm="right",
        action_type="release",
        instruction="use right arm to release into target_bin",
    )
    assert target_release.marker_color_rgb == (0, 255, 255)  # Cyan
    assert target_release.marker_shape == "cross"

    # Test all 3 StepEndDetector reasons: gripper_transition, vlm_completion, timeout
    detector = StepEndDetector(timeout_sec=45.0)
    detector.reset(initial_gripper_width=1.0)
    r_grip = detector.check_step_end(current_gripper_width=0.05, elapsed_sec=1.2, target=target_grasp)
    assert r_grip.ended and r_grip.reason == "gripper_transition"

    detector.reset(initial_gripper_width=1.0)
    r_vlm = detector.check_step_end(
        current_gripper_width=0.9, elapsed_sec=2.5, target=target_grasp, distance_to_target_m=0.01
    )
    assert r_vlm.ended and r_vlm.reason == "vlm_completion"

    detector.reset(initial_gripper_width=1.0)
    r_timeout = detector.check_step_end(current_gripper_width=0.9, elapsed_sec=45.5, target=target_grasp)
    assert r_timeout.ended and r_timeout.reason == "timeout"

    ep = harness.run_episode("Sort red_block and blue_cup into target_bin")
    assert ep["num_subtasks"] == 4
    assert ep["all_ended_cleanly"]


def test_unitree_g1_sonic_and_s2_s1_s0_hierarchy() -> None:
    """Tests 29-DoF Unitree G1 `SONICMotionTokenizer`, `SONICWholeBodyController` (50 Hz / 1000 Hz PD), and S2-S1-S0 coordinator."""
    cfg = UnitreeG1Config()
    tokenizer = SONICMotionTokenizer(num_dof=cfg.num_body_dof, latent_dim=cfg.sonic_latent_dim)
    q_dummy = torch.randn(2, 80, 29) * 0.1
    z_sonic = tokenizer.encode(q_dummy)
    assert z_sonic.shape == (2, 80, 62)
    q_dec, dq_dec = tokenizer.decode(z_sonic)
    assert q_dec.shape == (2, 80, 29)
    assert dq_dec.shape == (2, 80, 29)

    # S2 -> S1 (1 Hz, 80 steps = 1.6s) -> S0 (50 Hz, 50 steps = 1.0s) -> PD (1000 Hz, 1000 steps)
    coordinator = UnitreeG1LocoManipulationCoordinator(g1_config=cfg)
    ep = coordinator.run_episode("Walk to table and pick up red box")
    assert ep["s1_chunk_horizon_steps"] == 80
    assert ep["total_s0_50hz_steps"] == ep["num_s1_1hz_cycles"] * 50
    assert ep["total_pd_1000hz_steps"] == ep["num_s1_1hz_cycles"] * 1000
    assert ep["all_balanced"]


def test_cma_es_real2sim_optimizer() -> None:
    """Tests `CMAESReal2SimOptimizer` with population size 48 and 2-stage physical validity gate (30-frame pull + 100-frame hold)."""
    opt = CMAESReal2SimOptimizer(population_size=48, seed=42)
    pop = opt.ask()
    assert pop.shape == (48, 9)

    res = opt.optimize(num_generations=8)
    assert res["population_size"] == 48
    assert res["final_evaluation"].total_objective_loss <= res["initial_evaluation"].total_objective_loss
    assert res["passed_validity_gate"]


def test_policy_serving_rtc_and_phase_retiming() -> None:
    """Tests `PolicyServer`/`RobotClient` with VAE prefetch, `NoisyPrefixRTCController` jerk reduction, and `PhaseConditionedRetimer`."""
    torch.manual_seed(42)
    wam = GR00T2WorldActionModel(GR00T2Config.tiny())
    engine = AcceleratorEngine(model=wam, precision="fp32", default_schedule="2v4a")
    server = PolicyServer(engine=engine)
    client = RobotClient(server=server, session_id="yam_0", embodiment="yam", default_schedule="2v4a")

    video = np.random.uniform(-1.0, 1.0, size=(1, 3, 5, 3, 224, 320)).astype(np.float32)
    state = np.random.randn(1, 32).astype(np.float32)

    # Prefetch camera frames then infer with cache hit
    client.prefetch_frames(video)
    resp = client.request_action_chunk(state=state, instruction="pick up red block", solver_schedule="1v2a")
    assert resp["vae_prefetch_hit"] is True
    assert resp["actions"].shape == (1, 48, 32)
    telem = client.get_telemetry()
    assert telem["num_calls"] == 1
    assert telem["vae_prefetch_hit_rate"] == pytest.approx(1.0)

    # Noisy-Prefix RTC Controller for d=4 (160ms @ 25Hz) and d=8 (320ms @ 25Hz)
    t_grid = np.linspace(0.0, 1.0, 48)[:, None]
    chunk_1 = np.sin(2.0 * np.pi * t_grid) * np.ones((1, 8))
    chunk_2 = (np.sin(2.0 * np.pi * (t_grid + 0.5)) + 0.35) * np.ones((1, 8))

    for d_steps, expected_ms in [(4, 160.0), (8, 320.0)]:
        rtc = NoisyPrefixRTCController(control_hz=25.0, delay_steps=d_steps, chunk_horizon=48, execute_steps=24)
        assert rtc.delay_ms == pytest.approx(expected_ms)
        cmp_res = rtc.compare_rtc_vs_naive([chunk_1, chunk_2])
        assert cmp_res["rtc_peak_jerk"] < cmp_res["naive_peak_jerk"]
        assert cmp_res["peak_jerk_reduction_pct"] > 10.0

    # Phase-Conditioned Action Chunk Retiming (1.5x - 3.0x speedup on transit/transport/retract)
    retimer = PhaseConditionedRetimer(control_hz=30.0)
    retime_out = retimer.retime_chunk(chunk_1)
    assert set(retime_out["phase_names"]).issubset(set(MANIPULATION_PHASES))
    assert retime_out["retimed_steps"] < retime_out["original_steps"]
    assert 1.15 <= retime_out["effective_speedup"] <= 3.0


def test_gear_arena_bradley_terry_elo_and_sim_real_correlation() -> None:
    """Tests GearArena Eqs. (4)-(8) Bradley-Terry MM Elo + 500-resample bootstrap CI and Eq. (21) Sim-vs-Real noise ceiling."""
    evaluator = GearArenaEvaluator(num_bootstrap_resamples=500, convergence_tol=1e-9, seed=42)
    trials = [
        SharedSceneTrial("task_1", "scene_0", {"gr00t2": 1.0, "pi0": 0.0, "open_vla": 0.0}),
        SharedSceneTrial("task_1", "scene_1", {"gr00t2": 1.0, "pi0": 1.0, "open_vla": 0.0}),
        SharedSceneTrial("task_1", "scene_2", {"gr00t2": 0.0, "pi0": 0.0, "open_vla": 0.0}),  # 0-0 tie dropped
        SharedSceneTrial("task_2", "scene_0", {"gr00t2": 1.0, "pi0": 0.0, "open_vla": 0.0}),
        SharedSceneTrial("task_2", "scene_1", {"gr00t2": 1.0, "pi0": 1.0, "open_vla": 0.0}),
        SharedSceneTrial("task_2", "scene_2", {"gr00t2": 1.0, "pi0": 0.0, "open_vla": 1.0}),
    ]

    result = evaluator.evaluate_leaderboard(trials)
    assert result["mm_max_diff"] < 1e-9
    assert result["num_bootstrap_resamples"] == 500
    assert result[" bootstrap_samples".strip()].shape == (500, 3)

    # Centered Elo mean should be 1500.0 (Eq. 6) and gr00t2 should rank #1
    elos = list(result["elo"].values())
    assert np.mean(elos) == pytest.approx(1500.0, abs=1e-5)
    assert result["leaderboard"][0].policy_name == "gr00t2"

    # Expected win probability symmetry (Eq. 8): P(A > B) + P(B > A) == 1.0
    p_ab = evaluator.expected_win_probability(result["elo"]["gr00t2"], result["elo"]["pi0"])
    p_ba = evaluator.expected_win_probability(result["elo"]["pi0"], result["elo"]["gr00t2"])
    assert p_ab + p_ba == pytest.approx(1.0)
    assert p_ab > 0.5

    # Sim-vs-Real correlation & binomial noise ceiling (Eq. 21)
    p_sim = [0.25, 0.45, 0.62, 0.78, 0.88, 0.92]
    p_real = [0.22, 0.48, 0.58, 0.75, 0.85, 0.90]
    corr_res = evaluator.compute_sim_real_correlation_and_noise_ceiling(
        p_sim=p_sim, p_real=p_real, n_sim=50, n_real=20
    )
    assert 0.85 <= corr_res["pearson_r"] <= 1.0
    assert 0.70 <= corr_res["noise_ceiling"] <= 1.0
    assert corr_res["fraction_of_noise_ceiling"] > 0.85
