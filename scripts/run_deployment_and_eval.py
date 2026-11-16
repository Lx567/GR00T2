"""
End-to-End CLI Script for GR00T 2 Real-Time Deployment (PolicyServer/RobotClient with
2v4a/1v2a K/V Caching & Streaming VAE Latent Prefetch, Noisy-Prefix RTC & Jerk Evaluation,
Phase-Conditioned Action Chunk Retiming) and GearArena Leaderboard Statistical Evaluation (Eqs. 4-8, 21).

Usage:
    python -m groot2.scripts.run_deployment_and_eval
"""

from __future__ import annotations

import argparse
from typing import Any, Dict
import numpy as np
import torch

from groot2.configs.model_config import GR00T2Config
from groot2.deployment.phase_retiming import PhaseConditionedRetimer
from groot2.deployment.rtc_controller import NoisyPrefixRTCController
from groot2.deployment.serving import AcceleratorEngine, PolicyServer, RobotClient
from groot2.evaluation.gear_arena import GearArenaEvaluator, SharedSceneTrial
from groot2.models.wam import GR00T2WorldActionModel


def run_deployment_and_eval_pipeline(
    num_bootstrap: int = 500,
) -> Dict[str, Any]:
    """Executes Policy Serving, Noisy-Prefix RTC, Phase Retiming, and GearArena Evaluation."""
    print("=" * 80)
    print("[GR00T 2] Pipeline 5: Real-Time Deployment (Serving, RTC, Retiming) & GearArena Elo")
    print("=" * 80)

    torch.manual_seed(42)
    np.random.seed(42)

    # 1. Client-Server Policy Serving with Streaming VAE Latent Prefetch & 2v4a / 1v2a K/V Caching
    wam_model = GR00T2WorldActionModel(GR00T2Config.tiny())
    engine = AcceleratorEngine(model=wam_model, precision="bf16", default_schedule="2v4a")
    server = PolicyServer(engine=engine)
    client = RobotClient(server=server, session_id="yam_deploy_0", embodiment="yam", default_schedule="2v4a")

    video_frames = np.random.uniform(-1.0, 1.0, size=(1, 3, 5, 3, 224, 320)).astype(np.float32)
    proprio_state = np.random.randn(1, 32).astype(np.float32)

    for schedule in ("4v4a", "2v4a", "1v2a"):
        client.prefetch_frames(video_frames)
        out = client.request_action_chunk(
            state=proprio_state,
            instruction="pick up the red block and place it in the bin",
            solver_schedule=schedule,
        )
        print(
            f"  [1/4] PolicyServer ({schedule}): actions={list(out['actions'].shape)}, "
            f"latency={out['latency_ms']:.2f}ms, vae_prefetch_hit={out['vae_prefetch_hit']}"
        )

    telem = client.get_telemetry()

    # 2. Noisy-Prefix Real-Time Chunking (RTC) & Third-Difference Jerk Reduction (d=4 / 160ms & d=8 / 320ms)
    t_grid = np.linspace(0.0, 1.0, 48)[:, None]
    raw_chunks = [
        np.sin(2.0 * np.pi * (t_grid + 0.25 * k)) * np.ones((1, 14)) + 0.28 * (k % 2)
        for k in range(4)
    ]
    rtc_results: Dict[str, Any] = {}
    for d_steps in (4, 8):
        rtc = NoisyPrefixRTCController(control_hz=25.0, delay_steps=d_steps, chunk_horizon=48, execute_steps=24)
        cmp_out = rtc.compare_rtc_vs_naive(raw_chunks)
        rtc_results[f"d={d_steps}"] = {
            "delay_ms": cmp_out["delay_ms"],
            "naive_peak_jerk": cmp_out["naive_peak_jerk"],
            "rtc_peak_jerk": cmp_out["rtc_peak_jerk"],
            "peak_jerk_reduction_pct": cmp_out["peak_jerk_reduction_pct"],
            "p95_jerk_reduction_pct": cmp_out["p95_jerk_reduction_pct"],
        }
        print(
            f"  [2/4] Noisy-Prefix RTC (d={d_steps}, {cmp_out['delay_ms']:.0f}ms @ 25Hz): "
            f"peak_jerk {cmp_out['naive_peak_jerk']:.1f} -> {cmp_out['rtc_peak_jerk']:.1f} "
            f"(-{cmp_out['peak_jerk_reduction_pct']:.1f}%), p95 (-{cmp_out['p95_jerk_reduction_pct']:.1f}%)"
        )

    # 3. Phase-Conditioned Action Chunk Retiming (1.5x - 3.0x Speedup)
    retimer = PhaseConditionedRetimer(control_hz=30.0)
    retime_out = retimer.retime_chunk(raw_chunks[0])
    print(
        f"  [3/4] Phase-Conditioned Retiming: steps {retime_out['original_steps']} -> {retime_out['retimed_steps']} "
        f"(effective speedup={retime_out['effective_speedup']:.2f}x, time saved={retime_out['time_saved_pct']:.1f}%)"
    )

    # 4. GearArena Blind A/B Leaderboard (Eqs. 4-8, 500-resample Bootstrap CI) & Sim-vs-Real (Eq. 21)
    evaluator = GearArenaEvaluator(num_bootstrap_resamples=num_bootstrap, convergence_tol=1e-9, seed=42)
    arena_trials = []
    rng = np.random.default_rng(42)
    policy_true_rates = {"GR00T-2-2B": 0.84, "GR00T-2-Turbo": 0.80, "Pi0-Fast": 0.62, "OpenVLA-OFT": 0.48}
    for task_idx in range(4):
        for scene_idx in range(12):
            outcomes = {
                name: float(rng.random() < rate) for name, rate in policy_true_rates.items()
            }
            arena_trials.append(
                SharedSceneTrial(
                    task_id=f"task_{task_idx}",
                    scene_id=f"scene_{scene_idx}",
                    outcomes=outcomes,
                )
            )

    lb_res = evaluator.evaluate_leaderboard(arena_trials)
    top_entry = lb_res["leaderboard"][0]
    print(
        f"  [4/4] GearArena Leaderboard (MM iters={lb_res['mm_iterations']}, diff={lb_res['mm_max_diff']:.2e}, "
        f"bootstrap={lb_res['num_bootstrap_resamples']}):"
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
        p_sim=sim_rates, p_real=real_rates, n_sim=50, n_real=20
    )
    print(
        f"        Sim-vs-Real Correlation (Eq. 21): r={corr_res['pearson_r']:.4f}, "
        f"noise_ceiling={corr_res['noise_ceiling']:.4f} ({corr_res['fraction_of_noise_ceiling'] * 100:.1f}% of ceiling)"
    )

    return {
        "serving_telemetry": telem,
        "rtc_evaluation": rtc_results,
        "phase_retiming": {
            "original_steps": retime_out["original_steps"],
            "retimed_steps": retime_out["retimed_steps"],
            "effective_speedup": retime_out["effective_speedup"],
            "time_saved_pct": retime_out["time_saved_pct"],
        },
        "gear_arena": {
            "top_policy": top_entry.policy_name,
            "top_elo": top_entry.elo,
            "mm_max_diff": lb_res["mm_max_diff"],
            "elo_table": lb_res["elo"],
            "sim_real_correlation": corr_res,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GR00T 2 Deployment & GearArena Evaluation Pipeline.")
    parser.add_argument("--num-bootstrap", type=int, default=500, help="Bootstrap resamples for GearArena 95% CIs.")
    args = parser.parse_args()
    run_deployment_and_eval_pipeline(num_bootstrap=args.num_bootstrap)


if __name__ == "__main__":
    main()
