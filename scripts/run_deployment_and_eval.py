"""End-to-End CLI Script for GR00T 2 Real-Time Deployment & GearArena Evaluation (Sec. 4.6 & App. D/I/J/K).

Executes:
  1. `AcceleratorEngine` + `PolicyServer` + `RobotClient`:
     - Standard YAM (`2v4a`) & Turbo 48-ch Unitree G1 (`1v2a`, `[1, 80, 66]`) with non-zero K/V telemetry
     - Non-blocking async VAE prefetch (`wait=False`) + SHA-256 camera-history digest validation
     - Live `torch.cuda.CUDAGraph` + calibrated FP8 vs BF16 numerical fidelity gate when `--device cuda`
  2. Real Neural WAM Noisy-Prefix RTC (`d=4 / 160ms` & `d=8 / 320ms` @ 25 Hz) + exact 3-stencil cross-handoff jerk
  3. Trained pure-neural `SubtaskPhasePredictor` + `C^2` natural cubic spline `PhaseConditionedRetimer` + `AgenticSpeedScheduleSearcher`
  4. `GearArenaEvaluator` MM Elo (`B=500` task-clustered bootstrap) + `<3`-task CI withholding + exact Eq. (21) median noise ceiling

Usage:
    python -m groot2.scripts.run_deployment_and_eval [--device cpu|cuda] [--num-bootstrap 500]
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List

import numpy as np
import torch

from groot2.configs.model_config import EmbodimentTag, GR00T2Config
from groot2.deployment.phase_retiming import (
    MANIPULATION_PHASES,
    AgenticSpeedScheduleSearcher,
    PhaseConditionedRetimer,
    SubtaskPhasePredictor,
)
from groot2.deployment.rtc_controller import NoisyPrefixRTCController
from groot2.deployment.serving import (
    AcceleratorEngine,
    PolicyServer,
    RobotClient,
    compute_camera_history_digest,
)
from groot2.evaluation.gear_arena import GearArenaEvaluator, SharedSceneTrial
from groot2.models.wam import GR00T2TurboModel, GR00T2WorldActionModel


def run_deployment_and_eval_pipeline(
    preset: str = "debug",
    device: str = "cpu",
    num_bootstrap: int = 500,
) -> Dict[str, Any]:
    """Execute Policy Serving, Neural WAM RTC, Pure-Neural Phase Retiming, and GearArena Evaluation."""
    print("=" * 80)
    print("[GR00T 2] Pipeline 5: Real-Time Deployment (Serving, RTC, Retiming) & GearArena Elo")
    print("=" * 80)

    torch.manual_seed(42)
    np.random.seed(42)
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    dev = torch.device(device if use_cuda else "cpu")

    # 1. Client-Server Policy Serving: Standard YAM (2v4a) & Turbo 48-ch Unitree G1 (1v2a)
    wam_std = GR00T2WorldActionModel(GR00T2Config.from_preset(preset=preset, variant="standard")).to(dev)
    wam_std.eval()
    wam_turbo = GR00T2TurboModel(config=GR00T2Config.from_preset(preset=preset, variant="turbo")).to(dev)
    wam_turbo.eval()

    engine_std = AcceleratorEngine(
        model=wam_std,
        precision="fp8" if use_cuda else "bf16",
        use_cuda_graph=use_cuda,
        default_schedule="2v4a",
        device=dev,
    )
    engine_turbo = AcceleratorEngine(
        model=wam_turbo,
        precision="fp8" if use_cuda else "bf16",
        use_cuda_graph=use_cuda,
        default_schedule="1v2a",
        device=dev,
    )

    yam_frames = np.random.uniform(-1.0, 1.0, size=(1, 4, 5, 3, 224, 320)).astype(np.float32)
    yam_state = np.random.randn(1, 32).astype(np.float32)
    yam_digest = compute_camera_history_digest(yam_frames)

    g1_frames = np.random.uniform(-1.0, 1.0, size=(1, 3, 5, 3, 224, 320)).astype(np.float32)
    g1_state = np.random.randn(1, 31).astype(np.float32)
    g1_digest = compute_camera_history_digest(g1_frames)

    with PolicyServer(engine=engine_std) as server_std:
        client_yam = RobotClient(
            server=server_std, session_id="yam_deploy_0", embodiment="yam", default_schedule="2v4a"
        )
        # Non-blocking async prefetch (wait=False) + matching SHA-256 camera digest
        client_yam.prefetch_frames(yam_frames, wait=False)
        out_2v4a = client_yam.request_action_chunk(
            state=yam_state,
            instruction="pick up the red block and place it in the bin",
            solver_schedule="2v4a",
            camera_digest=yam_digest,
        )
        # Verify stale SHA-256 digest rejection
        client_yam.prefetch_frames(yam_frames, wait=True)
        out_stale = client_yam.request_action_chunk(
            state=yam_state,
            history_video=yam_frames,
            instruction="pick up the red block and place it in the bin",
            solver_schedule="2v4a",
            camera_digest="0" * 64,
        )
        telem_std = client_yam.get_telemetry()
        print(
            f"  [1/4] Standard YAM PolicyServer (2v4a): actions={list(out_2v4a['actions'].shape)}, "
            f"joint={telem_std['total_joint_steps']}, cached={telem_std['total_cached_action_steps']}, "
            f"prefetch_hit={out_2v4a['vae_prefetch_hit']}, stale_digest_rejected={not out_stale['vae_prefetch_hit']}, "
            f"cuda_graph_captured={telem_std['cuda_graph_captured']}"
        )

    with PolicyServer(engine=engine_turbo) as server_turbo:
        client_g1 = RobotClient(
            server=server_turbo, session_id="g1_turbo_0", embodiment="g1", default_schedule="1v2a"
        )
        client_g1.prefetch_frames(g1_frames, wait=False)
        out_1v2a = client_g1.request_action_chunk(
            state=g1_state,
            instruction="walk to table and pick up box",
            solver_schedule="1v2a",
            camera_digest=g1_digest,
        )
        telem_turbo = client_g1.get_telemetry()
        print(
            f"        Turbo 48-ch G1 PolicyServer (1v2a): actions={list(out_1v2a['actions'].shape)}, "
            f"joint={telem_turbo['total_joint_steps']}, cached={telem_turbo['total_cached_action_steps']}, "
            f"latency={out_1v2a['latency_ms']:.2f}ms, cuda_graph_captured={telem_turbo['cuda_graph_captured']}"
        )

    fidelity_report: Dict[str, Any] = {"ran_cuda_fp8_graph_gate": False}
    if use_cuda:
        fid_yam = engine_std.verify_numerical_fidelity(
            history_video=yam_frames,
            state=yam_state,
            instructions="pick up red block",
            embodiment_tag=EmbodimentTag.YAM,
            solver_schedule="2v4a",
        )
        fid_g1 = engine_turbo.verify_numerical_fidelity(
            history_video=g1_frames,
            state=g1_state,
            instructions="walk and grasp",
            embodiment_tag=EmbodimentTag.G1,
            solver_schedule="1v2a",
        )
        fidelity_report = {
            "ran_cuda_fp8_graph_gate": True,
            "yam_fp8_graph_mse": float(fid_yam["mse"]),
            "yam_passed": bool(fid_yam["passed"]),
            "g1_fp8_graph_mse": float(fid_g1["mse"]),
            "g1_passed": bool(fid_g1["passed"]),
        }
        print(
            f"        CUDA Graph + FP8 Fidelity Gate: YAM MSE={fid_yam['mse']:.2e} (pass={fid_yam['passed']}), "
            f"G1 Turbo MSE={fid_g1['mse']:.2e} (pass={fid_g1['passed']})"
        )

    # 2. REAL Neural WAM Noisy-Prefix RTC (d=4 / 160ms & d=8 / 320ms @ 25Hz) + Exact 3-Stencil Cross-Handoff Jerk
    rtc_observations: List[Dict[str, Any]] = [
        {
            "history_video": torch.from_numpy(yam_frames).to(dev),
            "state": torch.from_numpy(yam_state + 0.02 * step_i).to(dev),
            "instruction": "pick up the red block and place it in the bin",
            "embodiment_tag": EmbodimentTag.YAM,
            "solver_schedule": "1v2a",
        }
        for step_i in range(3)
    ]
    rtc_results: Dict[str, Any] = {}
    for d_steps in (4, 8):
        rtc = NoisyPrefixRTCController(
            control_hz=25.0,
            delay_steps=d_steps,
            chunk_horizon=48,
            execute_steps=24,
            model=wam_turbo,
        )
        cmp_out = rtc.compare_rtc_vs_naive(
            model=wam_turbo,
            observations=rtc_observations,
            apply_c2_postfilter=False,
            seed=42,
        )
        rtc_results[f"d={d_steps}"] = {
            "delay_ms": float(cmp_out["delay_ms"]),
            "used_neural_wam_conditioning": bool(cmp_out["used_neural_wam_conditioning"]),
            "evaluation_mode": str(cmp_out["evaluation_mode"]),
            "naive_peak_jerk": float(cmp_out["naive_peak_jerk"]),
            "rtc_peak_jerk": float(cmp_out["rtc_peak_jerk"]),
            "naive_handoff_peak_jerk": float(cmp_out["naive_handoff_peak_jerk"]),
            "rtc_handoff_peak_jerk": float(cmp_out["rtc_handoff_peak_jerk"]),
            "peak_jerk_reduction_pct": float(cmp_out["peak_jerk_reduction_pct"]),
            "p95_jerk_reduction_pct": float(cmp_out["p95_jerk_reduction_pct"]),
            "handoff_peak_jerk_reduction_pct": float(cmp_out["handoff_peak_jerk_reduction_pct"]),
        }
        print(
            f"  [2/4] Neural WAM Noisy-Prefix RTC (d={d_steps}, {cmp_out['delay_ms']:.0f}ms @ 25Hz): "
            f"neural={cmp_out['used_neural_wam_conditioning']}, "
            f"3-stencil handoff peak jerk {cmp_out['naive_handoff_peak_jerk']:.1f} -> "
            f"{cmp_out['rtc_handoff_peak_jerk']:.1f}"
        )

    # 3. Trained Pure-Neural SubtaskPhasePredictor + C^2 Cubic Spline Retimer + AgenticSpeedScheduleSearcher
    sample_chunk = np.asarray(out_2v4a["actions"][0], dtype=np.float64)  # [48, 32]
    predictor = SubtaskPhasePredictor(hidden_dim=32, embodiment="yam")
    step_feats, _ = predictor.build_step_features(sample_chunk)
    # Create clean structured phase labels across the 48-step chunk & fit the neural network
    h_len = sample_chunk.shape[0]
    phase_labels = np.array(
        [min(int(i * len(MANIPULATION_PHASES) // h_len), len(MANIPULATION_PHASES) - 1) for i in range(h_len)],
        dtype=np.int64,
    )
    fit_stats = predictor.fit_on_phase_annotations(step_feats, phase_labels, steps=150, lr=5e-3)

    retimer = PhaseConditionedRetimer(predictor=predictor, control_hz=30.0)
    retime_out = retimer.retime_chunk(sample_chunk, kinematic_prior_mode=False)

    searcher = AgenticSpeedScheduleSearcher()

    def _schedule_eval(multipliers: Dict[str, float]) -> Dict[str, Any]:
        mean_mult = float(np.mean(list(multipliers.values())))
        max_mult = float(np.max(list(multipliers.values())))
        # Simulate precision breakdown if non-locked phases exceed 2.5x
        failed = [p for p, v in multipliers.items() if v > 2.6]
        return {
            "success": len(failed) == 0,
            "completion_time_s": 10.0 / max(mean_mult, 1.0),
            "failed_phase": failed[0] if failed else None,
            "peak_jerk": 400.0 * max_mult,
        }

    search_out = searcher.search(_schedule_eval, max_iterations=8)
    print(
        f"  [3/4] Pure-Neural Phase Retiming (fit_acc={fit_stats['train_accuracy']*100:.1f}%): "
        f"steps {retime_out['original_steps']} -> {retime_out['retimed_steps']} "
        f"(speedup={retime_out['effective_speedup']:.2f}x, time_saved={retime_out['time_saved_pct']:.1f}%), "
        f"AgenticSearcher time_reduction={search_out['time_reduction_pct']:.1f}%"
    )

    # 4. GearArena Blind A/B Leaderboard (Eqs. 4-8, <3 Task CI Withholding) & Exact Eq. (21) Ceiling
    evaluator = GearArenaEvaluator(num_bootstrap_resamples=num_bootstrap, convergence_tol=1e-9, seed=42)
    arena_trials = []
    rng = np.random.default_rng(42)
    policy_true_rates = {"GR00T-2-2B": 0.84, "GR00T-2-Turbo": 0.80, "Pi0-Fast": 0.62, "OpenVLA-OFT": 0.48}
    for task_idx in range(4):
        for scene_idx in range(12):
            outcomes = {name: float(rng.random() < rate) for name, rate in policy_true_rates.items()}
            arena_trials.append(
                SharedSceneTrial(task_id=f"task_{task_idx}", scene_id=f"scene_{scene_idx}", outcomes=outcomes)
            )

    lb_res = evaluator.evaluate_leaderboard(arena_trials)
    top_entry = lb_res["leaderboard"][0]

    # Explicitly verify App. D.4 <3 tasks CI withholding
    two_task_trials = [tr for tr in arena_trials if tr.task_id in ("task_0", "task_1")]
    two_task_lb = evaluator.evaluate_leaderboard(two_task_trials)
    ci_withheld_verified = all(bool(e.ci_withheld) for e in two_task_lb["leaderboard"])

    print(
        f"  [4/4] GearArena Leaderboard (MM iters={lb_res['mm_iterations']}, diff={lb_res['mm_max_diff']:.2e}, "
        f"bootstrap={lb_res['num_bootstrap_resamples']}, <3_task_ci_withheld={ci_withheld_verified}):"
    )
    for entry in lb_res["leaderboard"]:
        print(
            f"        #{entry.rank} {entry.policy_name:<15} Elo={entry.elo:6.1f} "
            f"[95% CI: {entry.ci_lower_95:6.1f}, {entry.ci_upper_95:6.1f}] "
            f"win_rate={entry.raw_win_rate * 100:5.1f}%"
        )

    sim_rates = [0.30, 0.48, 0.64, 0.76, 0.84, 0.91]
    real_rates = [0.28, 0.45, 0.66, 0.74, 0.82, 0.89]
    corr_res = evaluator.compute_sim_real_correlation_and_noise_ceiling(
        p_sim=sim_rates, p_real=real_rates, n_sim=50, n_real=20, num_mc_samples=1000, seed=42
    )
    print(
        f"        Exact Eq. (21) Sim-vs-Real Correlation: r={corr_res['pearson_r']:.4f}, "
        f"median_noise_ceiling={corr_res['noise_ceiling']:.4f} "
        f"({corr_res['fraction_of_noise_ceiling'] * 100:.1f}% of ceiling)"
    )

    return {
        "serving_telemetry_std": telem_std,
        "serving_telemetry_turbo": telem_turbo,
        "stale_digest_rejected": not bool(out_stale["vae_prefetch_hit"]),
        "cuda_fp8_fidelity": fidelity_report,
        "rtc_evaluation": rtc_results,
        "phase_retiming": {
            "neural_predictor_train_accuracy": float(fit_stats["train_accuracy"]),
            "original_steps": int(retime_out["original_steps"]),
            "retimed_steps": int(retime_out["retimed_steps"]),
            "effective_speedup": float(retime_out["effective_speedup"]),
            "time_saved_pct": float(retime_out["time_saved_pct"]),
            "agentic_search_time_reduction_pct": float(search_out["time_reduction_pct"]),
        },
        "gear_arena": {
            "top_policy": top_entry.policy_name,
            "top_elo": float(top_entry.elo),
            "mm_max_diff": float(lb_res["mm_max_diff"]),
            "ci_withheld_below_3_tasks": ci_withheld_verified,
            "elo_table": lb_res["elo"],
            "sim_real_correlation": corr_res,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GR00T 2 Deployment & GearArena Evaluation Pipeline.")
    parser.add_argument("--preset", type=str, default="debug", choices=["debug", "tiny", "small", "2B"])
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--num-bootstrap", type=int, default=500, help="Bootstrap resamples for GearArena 95% CIs.")
    args = parser.parse_args()
    run_deployment_and_eval_pipeline(
        preset=args.preset,
        device=args.device,
        num_bootstrap=args.num_bootstrap,
    )


if __name__ == "__main__":
    main()
