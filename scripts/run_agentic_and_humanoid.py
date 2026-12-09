"""End-to-End CLI Script for Agentic GR00T 2 (JSON-RPC 2.0 MCP + CaP + ASPIRE + Visual Steering)
and Unitree G1 Humanoid Whole-Body Loco-Manipulation (GR00T 2 Turbo 66-D + MuJoCo SONIC + CMA-ES).

Usage:
    python -m groot2.scripts.run_agentic_and_humanoid
"""

from __future__ import annotations

import argparse
from typing import Any, Dict

import torch

from groot2.agentic.aspire import ASPIREOrchestrator
from groot2.agentic.mcp_server import GR00T2MCPServer
from groot2.agentic.visual_steering_agent import VisualSteeringHarness
from groot2.configs.model_config import GR00T2Config
from groot2.humanoid.cma_es_real2sim import CMAESReal2SimOptimizer
from groot2.humanoid.loco_manipulation import UnitreeG1LocoManipulationCoordinator
from groot2.humanoid.sonic_controller import UnitreeG1Config
from groot2.models.wam import GR00T2TurboModel, GR00T2WorldActionModel


def run_agentic_and_humanoid_pipeline(
    preset: str = "debug",
    device: str = "cpu",
    cma_generations: int = 8,
    cma_population_size: int = 48,
) -> Dict[str, Any]:
    """Execute Agentic System 2 (live WAM MCP + ASPIRE + Visual Steering) & Unitree G1 MuJoCo pipelines."""
    print("=" * 80)
    print("[GR00T 2] Pipeline 4: Agentic System 2 (MCP + ASPIRE + Visual Steering) & Unitree G1 SONIC")
    print("=" * 80)

    torch.manual_seed(42)
    dev = torch.device(device)

    # Instantiate REAL GR00T 2 models for live MCP `wam_act` (YAM 32-D) & Unitree G1 Turbo (66-D)
    wam_yam = GR00T2WorldActionModel(GR00T2Config.from_preset(preset=preset, variant="turbo")).to(dev)
    wam_yam.eval()
    wam_g1_turbo = GR00T2TurboModel(config=GR00T2Config.from_preset(preset=preset, variant="turbo")).to(dev)
    wam_g1_turbo.eval()

    # 1. JSON-RPC 2.0 MCP Server with live neural `wam_act` + mid-chunk `stop_wam` preemption
    mcp_neural = GR00T2MCPServer(wam_model=wam_yam)
    init_resp = mcp_neural.handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    tools_resp = mcp_neural.handle_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    num_mcp_tools = len(tools_resp.get("result", {}).get("tools", []))

    # Execute neural WAM via JSON-RPC `tools/call` and verify `used_neural_wam=True`
    wam_rpc_resp = mcp_neural.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "wam_act",
                "arguments": {
                    "instruction": "use the left arm to pick up the red_block",
                    "arm": "left",
                    "action_type": "grasp",
                    "max_steps": 6,
                    "solver_schedule": "1v2a",
                },
            },
        }
    )
    wam_rpc_result = wam_rpc_resp.get("result", {}).get("structuredContent", {})

    # Verify mid-chunk preemption via `stop_wam()` invoked inside `step_callback`
    def _preempt_at_step_3(step_idx: int, _state: Dict[str, Any], _action: Any) -> None:
        if step_idx == 2:
            mcp_neural.stop_wam()

    preempt_out = mcp_neural.wam_act(
        instruction="use the right arm to place the blue_cup",
        arm="right",
        action_type="release",
        max_steps=20,
        solver_schedule="1v2a",
        step_callback=_preempt_at_step_3,
    )

    # 2. ASPIRE Dynamic Synthesis, Dev-Seed Executor Selection & Honest Fault Recovery Verification
    mcp_sim = GR00T2MCPServer()
    aspire = ASPIREOrchestrator(mcp_server=mcp_sim)
    bagger_report = aspire.execute_task("Grocery Bagger")
    sorting_recovery_report = aspire.execute_task(
        "Box Sorting",
        inject_fault_at_step=1,
        fault_type="grasp_slip",
    )
    print(
        f"  [1/4] MCP JSON-RPC ({num_mcp_tools} tools, neural_wam={wam_rpc_result.get('used_neural_wam')}, "
        f"preempted={preempt_out.get('preempted')}@{preempt_out.get('executed_steps')}/20) | ASPIRE: "
        f"GroceryBagger={bagger_report.completed_subtasks}/{bagger_report.total_subtasks}, "
        f"BoxSorting={sorting_recovery_report.completed_subtasks}/{sorting_recovery_report.total_subtasks} "
        f"(recoveries={sorting_recovery_report.num_recoveries})"
    )

    # 3. Closed-Loop Visual Steering Harness (Canonical Magenta/Cyan Disc/Cross + Closed-Loop Step-End)
    vs_harness = VisualSteeringHarness(mcp_server=mcp_sim)
    vs_episode = vs_harness.run_episode("Sort the red_block and blue_cup into target_bin")
    reasons = [s["step_end_reason"] for s in vs_episode["subtasks"]]
    print(
        f"  [2/4] Visual Steering Harness: subtasks={vs_episode['num_subtasks']}, "
        f"all_ended_cleanly={vs_episode['all_ended_cleanly']}, step_end_reasons={reasons}"
    )

    # 4. Unitree G1 S2 -> S1 (GR00T 2 Turbo 66-D @ 1 Hz) -> S0 (SONIC 64-D FSQ @ 50 Hz / MuJoCo 1000 Hz PD)
    g1_cfg = UnitreeG1Config()
    g1_coordinator = UnitreeG1LocoManipulationCoordinator(
        g1_config=g1_cfg,
        wam_turbo_model=wam_g1_turbo,
        device=str(dev),
    )
    g1_episode = g1_coordinator.run_episode(
        "Walk to table, pick up red box with left hand, and place into bin"
    )
    print(
        f"  [3/4] Unitree G1 S2-S1-S0 MuJoCo Stack: S1_cycles={g1_episode['num_s1_1hz_cycles']} "
        f"(@1Hz, 80x66-D), S0_SONIC_steps={g1_episode['total_s0_50hz_steps']} (@50Hz), "
        f"PD_steps={g1_episode['total_pd_1000hz_steps']} (@1000Hz), "
        f"RMS_err={g1_episode['mean_rms_tracking_error_rad']:.4f} rad, balanced={g1_episode['all_balanced']}"
    )

    # 5. Motion-Centric Real-to-Sim MuJoCo CMA-ES Calibration (Pop=48, 30-frame pull + 100-frame hold)
    cma_optimizer = CMAESReal2SimOptimizer(population_size=cma_population_size, seed=42)
    cma_result = cma_optimizer.optimize(num_generations=cma_generations)
    init_ev = cma_result["initial_evaluation"]
    final_ev = cma_result["final_evaluation"]
    print(
        f"  [4/4] MuJoCo CMA-ES Real-to-Sim (pop={cma_population_size}, gens={cma_generations}): "
        f"loss {init_ev.total_objective_loss:.4f} -> {final_ev.total_objective_loss:.4f}, "
        f"30f_pull_mse={final_ev.pull_test_30frame_mse:.6f}, "
        f"100f_slip={final_ev.grasp_hold_100frame_slip_m:.5f}m, "
        f"validity_gate_passed={cma_result['passed_validity_gate']}"
    )

    return {
        "mcp_jsonrpc": {
            "protocol_version": init_resp.get("result", {}).get("protocolVersion"),
            "num_tools": num_mcp_tools,
            "wam_act_used_neural_wam": bool(wam_rpc_result.get("used_neural_wam", False)),
            "preempted_steps": int(preempt_out.get("executed_steps", 0)),
            "preempted": bool(preempt_out.get("preempted", False)),
        },
        "aspire_grocery_bagger": bagger_report.to_dict(),
        "aspire_box_sorting_recovery": sorting_recovery_report.to_dict(),
        "visual_steering": {
            "num_subtasks": vs_episode["num_subtasks"],
            "all_ended_cleanly": vs_episode["all_ended_cleanly"],
            "step_end_reasons": reasons,
        },
        "unitree_g1_s2_s1_s0": {
            "sonic_latent_dim": g1_cfg.sonic_latent_dim,
            "action_dim": g1_cfg.action_dim,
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
            "30f_pull_mse": final_ev.pull_test_30frame_mse,
            "100f_slip_m": final_ev.grasp_hold_100frame_slip_m,
            "passed_validity_gate": cma_result["passed_validity_gate"],
            "calibrated_params": cma_result["calibrated_params_dict"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Agentic GR00T 2 and Unitree G1 Humanoid Pipelines.")
    parser.add_argument("--preset", type=str, default="debug", choices=["debug", "tiny", "small", "2B"])
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--cma-generations", type=int, default=8, help="Number of CMA-ES generations.")
    parser.add_argument("--cma-pop-size", type=int, default=48, help="CMA-ES population size (default 48).")
    args = parser.parse_args()
    run_agentic_and_humanoid_pipeline(
        preset=args.preset,
        device=args.device,
        cma_generations=args.cma_generations,
        cma_population_size=args.cma_pop_size,
    )


if __name__ == "__main__":
    main()
