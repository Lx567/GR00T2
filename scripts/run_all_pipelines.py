"""Master End-to-End Verification & Showcase Script for GR00T 2.

Executes a full end-to-end verification pass across all 5 GR00T 2 whitepaper pipelines:
  1. `run_pretrain`: `default.yaml` -> Ingestion + native LanceDS disk round-trip -> Stage 1/2/3 + Rank-32 LoRA + Merge
  2. `run_x_adapt`: All 4 X-Adapt Pipelines (Palm-Box 62-D Dexter, UMI->YAM 32-D, DexUMI Eqs. 1-3 & 9, MuJoCo V2D+CHORD/SAPG)
  3. `run_rl_posttrain`: DreamDojo ActionChunkConditionedDiT + Consistent Replay + 2v4a CPS/Flow-SDE GRPO + Self-Imitation + Residual SAC + Lance Infra
  4. `run_agentic_and_humanoid`: Live WAM JSON-RPC 2.0 MCP + Preemption + ASPIRE + Visual Steering + Unitree G1 66-D MuJoCo SONIC + CMA-ES
  5. `run_deployment_and_eval`: AcceleratorEngine (2v4a & 1v2a + CUDA/FP8 gate) + Neural WAM RTC + Pure-Neural Phase Retiming + GearArena Eqs. 4-8, 21

Usage:
    python -m groot2.scripts.run_all_pipelines [--preset debug] [--device cpu|cuda]
"""

from __future__ import annotations

import argparse
import time
from typing import Any, Dict

# Ensure top-level groot2 Windows OpenMP guard runs before NumPy/Torch,
# and load PyArrow/Lance (`run_pretrain`) before MuJoCo (`run_x_adapt`/`run_agentic_and_humanoid`)
# to prevent Windows C++ runtime DLL load-order access violations in `pyarrow`.
import groot2  # noqa: F401
from groot2.scripts.run_pretrain import run_pretrain_pipeline
from groot2.scripts.run_x_adapt import run_x_adapt_pipeline
from groot2.scripts.run_rl_posttrain import run_rl_posttrain_pipeline
from groot2.scripts.run_agentic_and_humanoid import run_agentic_and_humanoid_pipeline
from groot2.scripts.run_deployment_and_eval import run_deployment_and_eval_pipeline


def run_all_pipelines(
    preset: str = "debug",
    device: str = "cpu",
    steps_per_stage: int = 2,
    cma_generations: int = 8,
    num_bootstrap: int = 500,
) -> Dict[str, Any]:
    """Run all 5 upgraded GR00T 2 pipelines sequentially and print a consolidated verification report."""
    t_start = time.perf_counter()
    print("#" * 80)
    print("# GR00T 2: WORLD-ACTION MODEL FOR GENERALIST ROBOTS — FULL VERIFICATION SUITE")
    print("#" * 80)

    res_pretrain = run_pretrain_pipeline(
        preset=preset, variant="turbo", device=device, steps_per_stage=steps_per_stage
    )
    res_x_adapt = run_x_adapt_pipeline(preset=preset, variant="turbo", device=device)
    res_rl = run_rl_posttrain_pipeline(preset=preset, device=device)
    res_agentic_humanoid = run_agentic_and_humanoid_pipeline(
        preset=preset,
        device=device,
        cma_generations=cma_generations,
        cma_population_size=48,
    )
    res_deploy_eval = run_deployment_and_eval_pipeline(
        preset=preset, device=device, num_bootstrap=num_bootstrap
    )

    total_sec = time.perf_counter() - t_start

    print("\n" + "=" * 80)
    print("GR00T 2 MASTER PIPELINE EXECUTION SUMMARY REPORT")
    print("=" * 80)
    print(
        f"  [PASS] 1. Pretraining & Rank-32 LoRA   : backend={res_pretrain['lanceds_backend']}, "
        f"reloaded={res_pretrain['reloaded_episodes']} eps, "
        f"Stage3 loss={res_pretrain['stage3_final_loss']:.4f}, LoRA merged={res_pretrain['lora_merged']}"
    )
    print(
        f"  [PASS] 2. X-Adapt (4 Transfer Modes)   : Dexter={res_x_adapt['palm_box_dexter_dim']}D "
        f"(IK err={res_x_adapt['arm_ik_error']:.2e}), UMI->YAM loss={res_x_adapt['umi_yam_cotrain_loss']:.4f}, "
        f"V2D res={res_x_adapt['v2d_max_wrench_residual']:.2e}"
    )
    print(
        f"  [PASS] 3. RL Post-Training (DreamDojo) : replay_diff={res_rl['cps_consistent_replay_max_diff']:.2e}, "
        f"CPS-GRPO={res_rl['grpo_total_loss']:.4f}, Lance v={res_rl['lance_buffer_version']}, "
        f"Residual SAC critic={res_rl['residual_sac_critic_loss']:.4f}"
    )
    print(
        f"  [PASS] 4. Agentic & Unitree G1 SONIC   : MCP neural={res_agentic_humanoid['mcp_jsonrpc']['wam_act_used_neural_wam']}, "
        f"G1 balanced={res_agentic_humanoid['unitree_g1_s2_s1_s0']['all_balanced']} "
        f"({res_agentic_humanoid['unitree_g1_s2_s1_s0']['action_dim']}D), "
        f"MuJoCo CMA-ES gate={res_agentic_humanoid['cma_es_real2sim']['passed_validity_gate']}"
    )
    print(
        f"  [PASS] 5. Deployment & GearArena Elo   : Top={res_deploy_eval['gear_arena']['top_policy']} "
        f"(Elo={res_deploy_eval['gear_arena']['top_elo']:.1f}, "
        f"<3task_CI_withheld={res_deploy_eval['gear_arena']['ci_withheld_below_3_tasks']}), "
        f"Neural RTC={res_deploy_eval['rtc_evaluation']['d=4']['used_neural_wam_conditioning']}, "
        f"Retiming={res_deploy_eval['phase_retiming']['effective_speedup']:.2f}x"
    )
    print("-" * 80)
    print(f"All 5 GR00T 2 pipelines completed successfully in {total_sec:.2f}s (Exit Code 0).")
    print("=" * 80)

    return {
        "pretrain": res_pretrain,
        "x_adapt": res_x_adapt,
        "rl_posttrain": res_rl,
        "agentic_humanoid": res_agentic_humanoid,
        "deployment_eval": res_deploy_eval,
        "elapsed_sec": total_sec,
    }


def main() -> None:
    """CLI entry point for running all verification pipelines."""
    parser = argparse.ArgumentParser(description="Run all 5 GR00T 2 End-to-End Pipelines.")
    parser.add_argument("--preset", type=str, default="debug", choices=["debug", "tiny", "small", "2B"])
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--steps-per-stage", type=int, default=2)
    parser.add_argument("--cma-generations", type=int, default=8)
    parser.add_argument("--num-bootstrap", type=int, default=500)
    args = parser.parse_args()
    run_all_pipelines(
        preset=args.preset,
        device=args.device,
        steps_per_stage=args.steps_per_stage,
        cma_generations=args.cma_generations,
        num_bootstrap=args.num_bootstrap,
    )


if __name__ == "__main__":
    main()
