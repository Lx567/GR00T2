"""
End-to-End CLI Script for Agentic GR00T 2 (System 2 MCP + CaP + ASPIRE + Visual Steering)
and Unitree G1 Humanoid Whole-Body Loco-Manipulation (S2-S1-S0 SONIC + CMA-ES Real-to-Sim).

Usage:
    python -m groot2.scripts.run_agentic_and_humanoid
"""

from __future__ import annotations

import argparse
from typing import Any, Dict

from groot2.agentic.aspire import ASPIREOrchestrator
from groot2.agentic.mcp_server import GR00T2MCPServer
from groot2.agentic.visual_steering_agent import VisualSteeringHarness
from groot2.humanoid.cma_es_real2sim import CMAESReal2SimOptimizer
from groot2.humanoid.loco_manipulation import UnitreeG1LocoManipulationCoordinator
from groot2.humanoid.sonic_controller import UnitreeG1Config


def run_agentic_and_humanoid_pipeline(
    cma_generations: int = 8,
    cma_population_size: int = 48,
) -> Dict[str, Any]:
    """Executes both Agentic System 2 and Unitree G1 Humanoid pipelines and returns structured metrics."""
    print("=" * 80)
    print("[GR00T 2] Pipeline 4: Agentic System 2 (MCP + ASPIRE + Visual Steering) & Unitree G1 SONIC")
    print("=" * 80)

    # 1. Agentic MCP Server & ASPIRE Hybrid Long-Horizon Execution with CaP Fault Recovery
    mcp_server = GR00T2MCPServer()
    aspire = ASPIREOrchestrator(mcp_server=mcp_server)

    bagger_report = aspire.execute_task("Grocery Bagger")
    sorting_recovery_report = aspire.execute_task(
        "Box Sorting",
        inject_fault_at_step=1,
        fault_type="grasp_slip",
    )
    print(
        f"  [1/4] ASPIRE Hybrid Execution: GroceryBagger={bagger_report.completed_subtasks}/{bagger_report.total_subtasks} "
        f"| BoxSorting (with Grasp-Slip CaP Recovery)={sorting_recovery_report.completed_subtasks}/"
        f"{sorting_recovery_report.total_subtasks} (recoveries={sorting_recovery_report.num_recoveries})"
    )

    # 2. Closed-Loop Visual Steering Harness (Magenta/Cyan Disc/Cross Overlays + Step-End Detector)
    vs_harness = VisualSteeringHarness(mcp_server=mcp_server)
    vs_episode = vs_harness.run_episode("Sort the red_block and blue_cup into target_bin")
    reasons = [s["step_end_reason"] for s in vs_episode["subtasks"]]
    print(
        f"  [2/4] Visual Steering Harness: subtasks={vs_episode['num_subtasks']}, "
        f"all_ended_cleanly={vs_episode['all_ended_cleanly']}, step_end_reasons={reasons}"
    )

    # 3. Unitree G1 S2 -> S1 (GR00T 2 Turbo @ 1 Hz) -> S0 (SONIC @ 50 Hz / PD @ 1000 Hz)
    g1_cfg = UnitreeG1Config()
    g1_coordinator = UnitreeG1LocoManipulationCoordinator(g1_config=g1_cfg)
    g1_episode = g1_coordinator.run_episode(
        "Walk to table, pick up red box with left hand, and place into bin"
    )
    print(
        f"  [3/4] Unitree G1 S2-S1-S0 Stack: S1_cycles={g1_episode['num_s1_1hz_cycles']} (@1Hz, 80-step/1.6s chunk), "
        f"S0_SONIC_steps={g1_episode['total_s0_50hz_steps']} (@50Hz), "
        f"PD_steps={g1_episode['total_pd_1000hz_steps']} (@1000Hz), "
        f"RMS_err={g1_episode['mean_rms_tracking_error_rad']:.4f} rad, balanced={g1_episode['all_balanced']}"
    )

    # 4. Motion-Centric Real-to-Sim CMA-ES Calibration (Pop=48, 30-frame pull test + 100-frame grasp hold check)
    cma_optimizer = CMAESReal2SimOptimizer(population_size=cma_population_size, seed=42)
    cma_result = cma_optimizer.optimize(num_generations=cma_generations)
    init_ev = cma_result["initial_evaluation"]
    final_ev = cma_result["final_evaluation"]
    print(
        f"  [4/4] CMA-ES Real-to-Sim (pop={cma_population_size}, gens={cma_generations}): "
        f"loss {init_ev.total_objective_loss:.4f} -> {final_ev.total_objective_loss:.4f}, "
        f"30f_pull_mse={final_ev.pull_test_30frame_mse:.6f}, "
        f"100f_slip={final_ev.grasp_hold_100frame_slip_m:.5f}m, "
        f"validity_gate_passed={cma_result['passed_validity_gate']}"
    )

    return {
        "aspire_grocery_bagger": bagger_report.to_dict(),
        "aspire_box_sorting_recovery": sorting_recovery_report.to_dict(),
        "visual_steering": {
            "num_subtasks": vs_episode["num_subtasks"],
            "all_ended_cleanly": vs_episode["all_ended_cleanly"],
            "step_end_reasons": reasons,
        },
        "unitree_g1_s2_s1_s0": {
            "num_s1_1hz_cycles": g1_episode["num_s1_1hz_cycles"],
            "total_s0_50hz_steps": g1_episode["total_s0_50hz_steps"],
            "total_pd_1000hz_steps": g1_episode["total_pd_1000hz_steps"],
            "mean_rms_tracking_error_rad": g1_episode["mean_rms_tracking_error_rad"],
            "all_balanced": g1_episode["all_balanced"],
        },
        "cma_es_real2sim": {
            "population_size": cma_result["population_size"],
            "initial_loss": init_ev.total_objective_loss,
            "final_loss": final_ev.total_objective_loss,
            "passed_validity_gate": cma_result["passed_validity_gate"],
            "calibrated_params": cma_result["calibrated_params_dict"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Agentic GR00T 2 and Unitree G1 Humanoid Pipelines.")
    parser.add_argument("--cma-generations", type=int, default=8, help="Number of CMA-ES generations.")
    parser.add_argument("--cma-pop-size", type=int, default=48, help="CMA-ES population size (default 48).")
    args = parser.parse_args()
    run_agentic_and_humanoid_pipeline(
        cma_generations=args.cma_generations,
        cma_population_size=args.cma_pop_size,
    )


if __name__ == "__main__":
    main()
