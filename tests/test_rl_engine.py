"""Comprehensive unit tests for GR00T 2 RL Post-Training Suite (Sec. 6 & App. F, Eqs. 10-20)."""

from __future__ import annotations

import copy
import math

import pytest
import torch
import torch.nn as nn

from groot2.configs.model_config import GR00T2Config
from groot2.models.wam import GR00T2WorldActionModel
from groot2.rl import (
    BoundedResidualAccumulator,
    CoefficientsPreservingSampler,
    ConditioningLatentNoiseAugmenter,
    DeltaWeightSync,
    DreamDojoEnv,
    DreamDojoLatentWorldModel,
    DynamicGPUPoolAllocator,
    EnsembleQCritic,
    FlowSDESampler,
    GRPOCPSTrainer,
    GRPORolloutTrajectory,
    JointVelocityPolicyAdapter,
    MultiViewCanvasTiler,
    OnlineResidualSACTrainer,
    PersistentContextMemoryTable,
    ResidualGaussianActor,
    ResidualTransition,
    RolloutChunkStep,
    SelfImitationTrainer,
    SharedExperienceBuffer,
    StatefulRLRecoveryManager,
    VideoMAERewardDetector,
    compute_demo_regularized_actor_loss,
    compute_early_success_mask,
    compute_flow_data_and_noise_estimates,
    decoupled_2v4a_cps_rollout_step,
    so3_exp_map,
    so3_log_map,
    update_context_sliding_tail,
    verify_consistent_replay,
)
from groot2.rl.online_infra import _HAS_LANCE


def test_cps_and_flow_sde_samplers_eq10_eq11_deterministic_and_active_mask():
    """Verify Eq. (10)-(11) CPS & Flow-SDE: zero s_k on det/eta=0/sigma_next=0, tail det, active_action_mask."""
    torch.manual_seed(0)
    a_k = torch.randn(2, 16, 8)
    v_k = torch.randn(2, 16, 8)
    sigma_k = 0.75
    sigma_next = 0.50

    a_hat_data, eps_hat = compute_flow_data_and_noise_estimates(a_k, v_k, sigma_k)
    assert torch.allclose(a_hat_data, a_k - sigma_k * v_k, atol=1e-6)
    assert torch.allclose(eps_hat, a_k + (1.0 - sigma_k) * v_k, atol=1e-6)
    recon = (1.0 - sigma_k) * a_hat_data + sigma_k * eps_hat
    assert torch.allclose(recon, a_k, atol=1e-6)

    # Active mask: mask out last 2 action coordinates (padded dims)
    active_mask = torch.tensor([1, 1, 1, 1, 1, 1, 0, 0], dtype=torch.float32)

    # 1. CoefficientsPreservingSampler
    cps = CoefficientsPreservingSampler(eta=0.5, s_min=0.05, s_max=0.5, executed_horizon=8)
    step_cps = cps.step(
        a_k, v_k, sigma_k=sigma_k, sigma_next=sigma_next, executed_horizon=8, active_action_mask=active_mask
    )
    assert step_cps.a_next.shape == (2, 16, 8)
    assert step_cps.a_next_exec.shape == (2, 8, 8)
    assert step_cps.log_prob_exec.shape == (2,)
    # Unexecuted tail [8:16] must evolve deterministically (eta=0)
    expected_tail = (1.0 - sigma_next) * a_hat_data[:, 8:] + sigma_next * eps_hat[:, 8:]
    assert torch.allclose(step_cps.a_next[:, 8:], expected_tail, atol=1e-6)
    # Inactive padded dims [:, :8, 6:] must have ZERO stochastic noise added!
    assert torch.allclose(step_cps.a_next_exec[:, :, 6:], step_cps.mu_next_exec[:, :, 6:], atol=1e-6)

    log_p_eval = cps.evaluate_transition_log_prob(
        a_k,
        step_cps.a_next_exec,
        v_k,
        sigma_k=sigma_k,
        sigma_next=sigma_next,
        executed_horizon=8,
        active_action_mask=active_mask,
    )
    assert torch.allclose(log_p_eval, step_cps.log_prob_exec, atol=1e-5)

    # Perturbing inactive dims in a_next_exec must NOT change masked log-prob
    a_next_pert = step_cps.a_next_exec.clone()
    a_next_pert[:, :, 6:] += 50.0
    log_p_pert = cps.evaluate_transition_log_prob(
        a_k,
        a_next_pert,
        v_k,
        sigma_k=sigma_k,
        sigma_next=sigma_next,
        executed_horizon=8,
        active_action_mask=active_mask,
    )
    assert torch.allclose(log_p_pert, log_p_eval, atol=1e-6)

    # CPS s_k MUST be strictly 0.0 (NEVER clamped to s_min=0.05!) for det=True, eta=0, sigma_next=0
    for kwargs in (
        {"sigma_k": 0.75, "sigma_next": 0.50, "deterministic": True},
        {"sigma_k": 0.75, "sigma_next": 0.50, "eta": 0.0},
        {"sigma_k": 0.25, "sigma_next": 0.0, "deterministic": False},
    ):
        det_out = cps.step(a_k, v_k, executed_horizon=8, **kwargs)
        assert float(det_out.std_k.abs().max().item()) == 0.0, f"CPS clamped std_k on {kwargs}"
        assert torch.allclose(det_out.a_next, det_out.mu_next, atol=1e-6)
        assert float(det_out.log_prob_exec.abs().max().item()) == 0.0

    # 2. FlowSDESampler
    sde = FlowSDESampler(noise_level=0.7, s_min=0.05, s_max=0.5, executed_horizon=8)
    step_sde = sde.step(
        a_k, v_k, sigma_k=sigma_k, sigma_next=sigma_next, executed_horizon=8, active_action_mask=active_mask
    )
    assert step_sde.a_next.shape == (2, 16, 8)
    assert torch.allclose(step_sde.a_next[:, 8:], expected_tail, atol=1e-6)
    assert torch.allclose(step_sde.a_next_exec[:, :, 6:], step_sde.mu_next_exec[:, :, 6:], atol=1e-6)
    log_p_sde_eval = sde.evaluate_transition_log_prob(
        a_k,
        step_sde.a_next_exec,
        v_k,
        sigma_k=sigma_k,
        sigma_next=sigma_next,
        executed_horizon=8,
        active_action_mask=active_mask,
    )
    assert torch.allclose(log_p_sde_eval, step_sde.log_prob_exec, atol=1e-5)

    # Flow-SDE s_k MUST be strictly 0.0 for det=True, noise_level=0, sigma_next=0
    for kwargs in (
        {"sigma_k": 0.75, "sigma_next": 0.50, "deterministic": True},
        {"sigma_k": 0.75, "sigma_next": 0.50, "noise_level": 0.0},
        {"sigma_k": 0.25, "sigma_next": 0.0, "deterministic": False},
    ):
        det_sde = sde.step(a_k, v_k, executed_horizon=8, **kwargs)
        assert float(det_sde.std_k.abs().max().item()) == 0.0, f"FlowSDE clamped std_k on {kwargs}"
        assert torch.allclose(det_sde.a_next, det_sde.mu_next, atol=1e-6)


def test_context_memory_table_eq12_eq13_eq14_and_early_success_mask():
    """Verify Eqs. (12)-(14) context memory baseline + App. F.5 early-success chunk masking."""
    mem = PersistentContextMemoryTable(alpha_ema=0.25, subsequent_h_g=2.0, default_m_g=0.0)
    g_key = "taskA::scene1::seed0"

    # First visit: h_g = 0 -> pure leave-one-out baseline b_{g,i} = sum_{j!=i} R_{g,j} / (N_g - 1)
    returns_v1 = [1.0, 0.0, 1.0]
    adv1, base1 = mem.compute_group_raw_advantages(g_key, returns_v1)
    assert torch.allclose(base1, torch.tensor([0.5, 1.0, 0.5]), atol=1e-6)
    assert torch.allclose(adv1, torch.tensor([0.5, -1.0, 0.5]), atol=1e-6)

    # Eq. (14) EMA update: m_g <- 0.25 * (2/3) + 0.75 * 0.0 = 1/6
    m_g_after = mem.update_group_memory(g_key, returns_v1)
    assert math.isclose(m_g_after, 2.0 / 12.0, rel_tol=1e-5)

    # Second visit: h_g = 2.0 -> b_{g,i} = (2 * m_g + sum_{j!=i} R_{g,j}) / (2 + N_g - 1)
    returns_v2 = [1.0, 0.0]
    adv2, base2 = mem.compute_group_raw_advantages(g_key, returns_v2)
    expected_b0 = (2.0 * m_g_after + 0.0) / 3.0
    expected_b1 = (2.0 * m_g_after + 1.0) / 3.0
    assert torch.allclose(base2, torch.tensor([expected_b0, expected_b1]), atol=1e-6)

    # Eq. (13) Length-normalized batch advantage rescaling
    step_advs, raw_advs, scale_c = mem.compute_batch_advantages(
        group_keys=[g_key, g_key],
        returns=[1.0, 0.0],
        lengths=[4, 6],
        update_memory=True,
    )
    assert len(step_advs) == 2 and step_advs[0].shape == (4,) and step_advs[1].shape == (6,)
    assert scale_c > 0.0

    # Early-success chunk masking (App. F.5 p. 95): chunks AFTER first confirmed success are masked out!
    dummy_action = torch.zeros(1, 4, 8)
    traj_early = GRPORolloutTrajectory(
        group_key=g_key,
        steps=[
            RolloutChunkStep(obs={}, executed_action=dummy_action, full_action=dummy_action, reward=0.0, confirmed_success=False),
            RolloutChunkStep(obs={}, executed_action=dummy_action, full_action=dummy_action, reward=1.0, confirmed_success=True),
            RolloutChunkStep(obs={}, executed_action=dummy_action, full_action=dummy_action, reward=1.0, confirmed_success=True),
            RolloutChunkStep(obs={}, executed_action=dummy_action, full_action=dummy_action, reward=0.0, confirmed_success=False),
        ],
        episode_return=1.0,
        success=True,
    )
    assert compute_early_success_mask(traj_early).tolist() == [True, True, False, False]

    traj_fail = GRPORolloutTrajectory(
        group_key=g_key,
        steps=[
            RolloutChunkStep(obs={}, executed_action=dummy_action, full_action=dummy_action, reward=0.0, confirmed_success=False),
            RolloutChunkStep(obs={}, executed_action=dummy_action, full_action=dummy_action, reward=0.0, confirmed_success=False),
        ],
        episode_return=0.0,
        success=False,
    )
    assert compute_early_success_mask(traj_fail).tolist() == [True, True]


@pytest.mark.parametrize("variant", ["standard", "turbo"])
def test_joint_velocity_adapter_sensitivity_missing_obs_guard_and_true_2v4a_kv_cache(variant):
    """Verify non-zero WAM sensitivity to z_hist, z_k, proprio; missing-obs ValueError; and TRUE 2v4a KV cache."""
    torch.manual_seed(11)
    cfg = GR00T2Config.debug(variant=variant)
    policy = GR00T2WorldActionModel(cfg).eval()
    adapter = JointVelocityPolicyAdapter(policy)

    env = DreamDojoEnv(
        mode="YAM",
        action_dim=8,
        action_horizon=8,
        state_dim=8,
        latent_channels=cfg.vae_latent_channels,
        latent_hw=(4, 4),
        max_episode_chunks=2,
        wam_config=cfg,
    )
    obs = env.reset(seed=3, task_id="grasp", scene_id="s0")

    a_k = torch.randn(1, 8, 8)
    z_k = torch.randn(1, cfg.vae_latent_channels, 2, 4, 4)

    with torch.no_grad():
        v_a_base, v_z_base = adapter.predict_joint_velocities(obs, a_k, z_k, sigma_k=0.75, sigma_video=0.75)

        # 1. Perturb z_hist / history_video -> action & video velocity MUST change!
        obs_hist_pert = copy.deepcopy(obs)
        obs_hist_pert["history_video"] = obs["history_video"] + 5.0
        obs_hist_pert["z_hist"] = obs["z_hist"] + 5.0
        v_a_hp, _ = adapter.predict_joint_velocities(obs_hist_pert, a_k, z_k, sigma_k=0.75, sigma_video=0.75)
        assert float((v_a_hp - v_a_base).abs().max().item()) > 1e-4, (
            f"WAM ({variant}) ignored z_hist perturbation!"
        )

        # 2. Perturb noisy future latent z_k -> velocity MUST change!
        v_a_zp, v_z_zp = adapter.predict_joint_velocities(
            obs, a_k, z_k + 5.0, sigma_k=0.75, sigma_video=0.75
        )
        assert float((v_z_zp - v_z_base).abs().max().item()) > 1e-4, (
            f"WAM ({variant}) ignored z_k perturbation!"
        )
        assert float((v_a_zp - v_a_base).abs().max().item()) > 1e-5, (
            f"WAM ({variant}) action branch ignored z_k perturbation!"
        )

        # 3. Perturb proprio_state -> action velocity MUST change!
        obs_prop_pert = copy.deepcopy(obs)
        obs_prop_pert["proprio_state"] = obs["proprio_state"] + 5.0
        v_a_pp, _ = adapter.predict_joint_velocities(obs_prop_pert, a_k, z_k, sigma_k=0.75, sigma_video=0.75)
        assert float((v_a_pp - v_a_base).abs().max().item()) > 1e-4, (
            f"WAM ({variant}) ignored proprio_state perturbation!"
        )

    # 4. Missing visual or proprio observation MUST raise ValueError (ZERO silent zero-tensor fabrication!)
    with pytest.raises(ValueError):
        adapter.predict_joint_velocities({"proprio_state": obs["proprio_state"]}, a_k, z_k, 0.75, 0.75)
    with pytest.raises(ValueError):
        adapter.predict_joint_velocities({"history_video": obs["history_video"]}, a_k, z_k, 0.75, 0.75)

    # 5. TRUE K/V-cached 2v4a CPS rollout telemetry
    cps = CoefficientsPreservingSampler(eta=0.5, s_min=1e-3, s_max=0.5, executed_horizon=4)
    chunk_step = decoupled_2v4a_cps_rollout_step(
        adapter=adapter,
        cps_sampler=cps,
        obs=obs,
        action_shape=(1, 8, 8),
        video_latent_shape=(1, cfg.vae_latent_channels, 2, 4, 4),
        executed_horizon=4,
    )
    assert chunk_step.telemetry == {"joint_passes": 2, "cached_passes": 2}
    assert chunk_step.step_modes == ["joint", "action_only_cached", "joint", "action_only_cached"]
    assert [jt.step_k for jt in chunk_step.joint_transitions] == [0, 2]


@pytest.mark.parametrize("sampler_type", ["cps", "flow_sde"])
def test_grpo_cps_and_flow_sde_consistent_replay_cpu_anchor_and_self_imitation_eq16(sampler_type):
    """Verify GRPO (CPS & Flow-SDE) consistent replay, CPU anchor, early masking, and Self-Imitation Eq. (16)."""
    torch.manual_seed(21)
    cfg = GR00T2Config.debug(variant="turbo")
    policy = GR00T2WorldActionModel(cfg)
    env = DreamDojoEnv(
        mode="YAM",
        action_dim=8,
        action_horizon=8,
        state_dim=8,
        latent_channels=cfg.vae_latent_channels,
        latent_hw=(4, 4),
        max_episode_chunks=3,
        wam_config=cfg,
    )

    trainer = GRPOCPSTrainer(
        policy=policy,
        action_horizon=8,
        executed_horizon=4,
        action_dim=8,
        video_latent_shape=(1, cfg.vae_latent_channels, 1, 4, 4),
        lr=1e-4,
        sampler_type=sampler_type,
        alternate_joint_pass=True,
        apply_early_success_mask=True,
    )

    # Pretrained anchor parameters MUST stay on CPU (avoiding GPU VRAM doubling)
    assert len(trainer.pretrained_params) > 0
    assert all(p.device.type == "cpu" for p in trainer.pretrained_params.values())

    traj1 = trainer.collect_episode(env, task_id="pick", scene_id="s0", seed=0, max_chunks=3)
    traj2 = trainer.collect_episode(env, task_id="pick", scene_id="s0", seed=0, max_chunks=3)

    # Consistent replay check BEFORE any weight update: MUST match rollout log-probs within < 1e-4!
    replay_res = verify_consistent_replay(
        adapter=trainer.adapter,
        sampler=trainer.cps_sampler,
        trajectories=[traj1, traj2],
        atol=1e-4,
    )
    assert replay_res["passed"] is True, f"Consistent replay failed for {sampler_type}: {replay_res}"
    assert replay_res["max_abs_diff"] < 1e-4

    # Force early success on chunk 0 of traj1 (so chunks 1..end are masked out by early_success_mask!)
    traj1.episode_return = 1.0
    traj1.success = True
    if len(traj1.steps) >= 2:
        traj1.steps[0].confirmed_success = True
        traj1.steps[0].reward = 1.0
    traj2.episode_return = 0.0
    traj2.success = False
    for s in traj2.steps:
        s.confirmed_success = False

    w_before = next(p for p in policy.parameters() if p.requires_grad).detach().clone()
    grpo_metrics = trainer.update_from_trajectories(
        [traj1, traj2],
        ppo_epochs=2,
        verify_replay=True,
        replay_atol=1e-4,
    )
    assert grpo_metrics["replay_verification"]["passed"] is True
    assert grpo_metrics["selected_joint_passes"] == [(0,), (2,)]
    if len(traj1.steps) >= 2:
        assert grpo_metrics["masked_out_chunks"] >= len(traj1.steps) - 1
    w_after = next(p for p in policy.parameters() if p.requires_grad).detach()
    assert not torch.allclose(w_before, w_after, atol=1e-9), "GRPO update did not change weights!"

    # Eq. (16) Self-Imitation:
    # 1) Test snapshot & reset_to_sft_init()
    si_policy = copy.deepcopy(policy)
    sft_init_snapshot = {k: v.detach().clone() for k, v in si_policy.state_dict().items()}
    si_trainer = SelfImitationTrainer(sft_policy=si_policy, lambda_v=1.0, lambda_a=1.0, lr=1e-3)

    # 2) Valid video targets -> video_loss > 0
    added_valid = si_trainer.ingest_trajectories([traj1, traj2])
    assert added_valid == traj1.length
    m_valid = si_trainer.train_step(batch_size=2)
    assert m_valid["num_samples"] > 0
    assert m_valid["num_valid_video_samples"] > 0
    assert m_valid["video_loss"] > 0.0
    assert m_valid["action_loss"] > 0.0

    # 3) reset_to_sft_init() MUST restore bit-identical SFT initialization weights!
    si_trainer.reset_to_sft_init()
    for k, v_init in sft_init_snapshot.items():
        assert torch.equal(si_policy.state_dict()[k].cpu(), v_init.cpu()), f"reset_to_sft_init mismatch on {k}"

    # 4) Missing video targets -> has_valid_video_target=False & video_loss == 0.0 (ZERO fabricated zero targets!)
    traj_novid = copy.deepcopy(traj1)
    for st in traj_novid.steps:
        st.target_video_latents = None
    si_trainer_novid = SelfImitationTrainer(sft_policy=copy.deepcopy(policy), lambda_v=1.0, lambda_a=1.0)
    si_trainer_novid.ingest_trajectories([traj_novid])
    assert all(not s.has_valid_video_target and s.target_video_latents is None for s in si_trainer_novid.successful_buffer)
    m_novid = si_trainer_novid.train_step(batch_size=2)
    assert m_novid["num_valid_video_samples"] == 0.0
    assert m_novid["video_loss"] == 0.0, f"Expected 0.0 video_loss when targets missing, got {m_novid['video_loss']}"
    assert m_novid["action_loss"] > 0.0


def test_residual_sac_eq17_eq18_squashed_bc_convergence_ensemble_critic_and_so3_log():
    """Verify SO(3) log near pi, Eq. (17) wired accumulator, EnsembleQCritic, and Eq. (18) squashed BC convergence."""
    torch.manual_seed(33)

    # 1. Exact SO(3) log/exp round-trip across [1e-6 .. pi - 1e-3] including axes with zero components!
    test_axes = [
        torch.tensor([1.0, 0.0, 0.0]),
        torch.tensor([0.0, 1.0, 0.0]),
        torch.tensor([0.0, 0.0, 1.0]),
        torch.tensor([0.0, 1.0, 1.0]) / math.sqrt(2.0),
        torch.tensor([1.0, -2.0, 3.0]) / math.sqrt(14.0),
    ]
    test_angles = [1e-6, 0.35, 1.8, math.pi - 1e-3, math.pi - 1e-5]
    for axis in test_axes:
        for angle in test_angles:
            w = (axis * angle).unsqueeze(0)
            R = so3_exp_map(w)
            w_rec = so3_log_map(R)
            R_rec = so3_exp_map(w_rec)
            assert torch.allclose(R_rec, R, atol=1e-5), f"SO(3) round-trip failed for angle={angle}, axis={axis}"
            if angle < math.pi - 1e-4:
                assert torch.allclose(w_rec, w, atol=1e-4)

    # 2. Eq. (17) BoundedResidualAccumulator (Euclidean & SE(3))
    acc_euc = BoundedResidualAccumulator(action_dim=8, gamma_res=0.5, bound=0.1, composition_mode="euclidean")
    x_base = torch.zeros(2, 4, 8)
    delta_chunk = torch.ones(2, 4, 8) * 0.5
    x_cmd, offsets = acc_euc.rollout_chunk(x_base, delta_chunk)
    assert x_cmd.shape == (2, 4, 8)
    assert torch.all(offsets.abs() <= 0.1 + 1e-6)

    acc_se3 = BoundedResidualAccumulator(action_dim=8, gamma_res=0.5, bound=0.1, composition_mode="se3")
    x_cmd_se3, offsets_se3 = acc_se3.rollout_chunk(x_base, delta_chunk)
    assert x_cmd_se3.shape == (2, 4, 8)
    assert torch.all(offsets_se3.abs() <= 0.1 + 1e-6)

    # 3. CRITICAL Eq. (18) Squashed-Mean BC Anchor Convergence Proof (catches 10x scale bug!)
    # If BC wrongly regularized raw `mu` instead of `max_delta * tanh(mu)`, converging to delta_star=0.06
    # with max_delta=0.1 would only yield squashed_mean = 0.1 * tanh(0.06) ~= 0.006 (10x too small!).
    actor = ResidualGaussianActor(z_dim=8, action_dim=4, hidden_dim=32, max_delta=0.1)
    critic = EnsembleQCritic(z_dim=8, action_dim=4, hidden_dim=32, num_critics=3)
    opt = torch.optim.AdamW(actor.parameters(), lr=2e-2)

    z_fixed = torch.randn(16, 8)
    a_base_fixed = torch.zeros(16, 4)
    delta_star = torch.full((16, 4), 0.06)
    a_demo_fixed = a_base_fixed + delta_star

    for _ in range(150):
        opt.zero_grad()
        out = compute_demo_regularized_actor_loss(
            actor=actor,
            critic=critic,
            z_combined=z_fixed,
            z_demo=z_fixed,
            a_base_demo=a_base_fixed,
            a_demo_target=a_demo_fixed,
            alpha_ent=0.0,
            lambda_0=0.0,
            lambda_bc=10.0,
            lambda_q=0.0,
        )
        out.total_loss.backward()
        opt.step()

    with torch.no_grad():
        mu_sq_final = actor.squashed_mean(z_fixed)
    err = float((mu_sq_final - delta_star).abs().mean().item())
    assert err < 0.015, (
        f"Eq. (18) BC anchor failed to converge squashed_mean to 0.06 (got {mu_sq_final.mean().item():.4f}, err={err:.4f})"
    )

    # 4. OnlineResidualSACTrainer: wired accumulator + num_critics=3 + include_offset_in_obs + auto_alpha
    sac_trainer = OnlineResidualSACTrainer(
        z_dim=16,
        action_dim=8,
        hidden_dim=32,
        num_critics=3,
        include_offset_in_obs=True,
        auto_alpha=True,
        residual_bound=0.1,
    )
    assert len(sac_trainer.critic.critics) == 3

    roll = sac_trainer.rollout_chunk(torch.randn(4, 16), torch.zeros(4, 8), deterministic=False)
    assert roll["x_cmd"].shape == (4, 8) and roll["offsets"].shape == (4, 8)
    assert torch.all(roll["offsets"].abs() <= 0.1 + 1e-6)

    sac_trainer.reset_chunk(batch_size=1)
    for step_i in range(6):
        z = torch.randn(16)
        a_b = torch.randn(8)
        act_out = sac_trainer.act_step(z, a_b, deterministic=False)
        sac_trainer.record_transition(
            z=z,
            a_base=a_b,
            delta_a=act_out["delta_a"],
            reward=1.0,
            next_z=z,
            done=False,
            offset=act_out["offset_prev"],
            next_offset=act_out["offset_next"],
            x_cmd=act_out["x_cmd"],
            is_demo=False,
        )
        sac_trainer.record_transition(
            z=z,
            a_base=a_b,
            delta_a=act_out["delta_a"],
            reward=1.0,
            next_z=z,
            done=False,
            offset=act_out["offset_prev"],
            next_offset=act_out["offset_next"],
            x_cmd=act_out["x_cmd"],
            is_demo=True,
            a_demo=a_b + act_out["delta_a"],
        )

    alpha_before = sac_trainer.alpha_ent
    sac_metrics = sac_trainer.update_step(batch_size=8)
    assert "actor_loss" in sac_metrics and "critic_loss" in sac_metrics
    assert math.isfinite(sac_metrics["actor_loss"]) and math.isfinite(sac_metrics["critic_loss"])
    assert sac_trainer.alpha_ent != alpha_before


def test_dreamdojo_dit_action_order_sensitivity_videomae_3d_pos_and_lance_online_infra(tmp_path):
    """Verify DreamDojo ActionChunkConditionedDiT temporal order sensitivity, VideoMAE 3D pos, and Lance RL infra."""
    torch.manual_seed(44)

    # 1. Multi-View Canvas Tiler (YAM & DROID) + Eq. (19) + Eq. (20)
    tiler_yam = MultiViewCanvasTiler(mode="YAM")
    canvas_yam = tiler_yam.tile(torch.rand(1, 4, 3, 240, 320))
    assert canvas_yam.shape == (1, 3, 480, 640)

    tiler_droid = MultiViewCanvasTiler(mode="DROID")
    canvas_droid = tiler_droid.tile(torch.rand(1, 3, 3, 180, 320))
    assert canvas_droid.shape == (1, 3, 192, 960)
    assert canvas_droid.shape[-2] % 16 == 0 and canvas_droid.shape[-1] % 16 == 0

    c_r = torch.randn(2, 16, 2, 4, 4)
    f_r = torch.randn(2, 16, 12, 4, 4)
    c_next = update_context_sliding_tail(c_r, f_r, n_context=2, time_dim=2)
    assert torch.equal(c_next, f_r[:, :, -2:, :, :])

    aug = ConditioningLatentNoiseAugmenter()
    c_tilde, sigmas = aug.augment(c_r)
    assert c_tilde.shape == c_r.shape
    allowed = {0.0, 0.0245, 0.0480, 0.0925}
    assert all(round(float(s.item()), 4) in allowed for s in sigmas)

    # 2. DreamDojoLatentWorldModel temporal action-order sensitivity (ZERO mean-pooling!)
    wm = DreamDojoLatentWorldModel(
        latent_channels=16,
        n_context=2,
        n_future=3,
        action_dim=8,
        preset="debug",
        mode="YAM",
        temporal_compression_ratio=4,
        num_denoising_steps=2,
        use_kv_cache=True,
    )
    ctx_lat = torch.randn(1, 16, 2, 4, 4)
    noisy_fut = torch.randn(1, 16, 3, 4, 4)
    # Build two action chunks with IDENTICAL temporal mean (0.0) but REVERSED temporal order!
    ramp = torch.linspace(-1.0, 1.0, 12).view(1, 12, 1).expand(1, 12, 8).contiguous()
    ramp_rev = ramp.flip(dims=[1]).contiguous()
    assert torch.allclose(ramp.mean(dim=1), ramp_rev.mean(dim=1), atol=1e-6)

    wm.eval()
    with torch.no_grad():
        v_fwd = wm.predict_velocity(ctx_lat, noisy_fut, ramp, sigma_future=0.5, use_kv_cache=False)
        v_rev = wm.predict_velocity(ctx_lat, noisy_fut, ramp_rev, sigma_future=0.5, use_kv_cache=False)
    order_diff = float((v_fwd - v_rev).abs().max().item())
    assert order_diff > 1e-4, f"DreamDojoLatentWorldModel collapsed temporal action order! diff={order_diff}"

    # Streaming KV cache across 2 autoregressive rounds
    wm.reset_caches()
    fut0, ctx1, _ = wm.forward_chunk(ctx_lat, ramp, apply_noise_aug=False, use_kv_cache=True)
    fut1, ctx2, _ = wm.forward_chunk(ctx1, ramp_rev, apply_noise_aug=False, use_kv_cache=True)
    assert fut0.shape == (1, 16, 3, 4, 4) and fut1.shape == (1, 16, 3, 4, 4) and ctx2.shape == (1, 16, 2, 4, 4)

    # Training loss gradient flow
    wm.train()
    loss_dict = wm.compute_training_loss(ctx_lat, noisy_fut, ramp, apply_noise_aug=True)
    loss_dict["loss"].backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in wm.dit.parameters())

    # 3. VideoMAERewardDetector 3D spatiotemporal pos embedding + multi-instruction head
    detector = VideoMAERewardDetector(eval_hw=(32, 32), tubelet_size=(2, 16, 16), num_instructions=9).eval()
    vid_asym = torch.zeros(1, 3, 4, 32, 32)
    vid_asym[:, :, :2] = 1.0   # bright early frames
    vid_asym[:, :, 2:] = -1.0  # dark late frames
    vid_rev = vid_asym.flip(dims=[2]).contiguous()
    with torch.no_grad():
        logits_all_fwd = detector.forward_logits(vid_asym)
        logits_all_rev = detector.forward_logits(vid_rev)
        logit_inst2 = detector.forward_logits(vid_asym, instruction_id=2)
    assert logits_all_fwd.shape == (1, 9)
    assert logit_inst2.shape == (1,)
    assert torch.allclose(logit_inst2, logits_all_fwd[:, 2], atol=1e-6)
    pos_diff = float((logits_all_fwd - logits_all_rev).abs().max().item())
    assert pos_diff > 1e-5, f"VideoMAERewardDetector is permutation-invariant in time! diff={pos_diff}"

    # 4. Native Lance SharedExperienceBuffer: monotonic record_id, eviction-safe update_priorities, version pinning
    assert _HAS_LANCE is True, "Expected native pylance (`lance`) to be installed in environment"
    lance_uri = tmp_path / "rl_experience.lance"
    exp_buf = SharedExperienceBuffer(max_trajectories=2, min_group_size=1, lance_uri=lance_uri)

    t0 = GRPORolloutTrajectory(group_key="g0", task_id="t", scene_id="s0", seed=0, episode_return=0.2)
    t1 = GRPORolloutTrajectory(group_key="g0", task_id="t", scene_id="s0", seed=1, episode_return=0.5)
    t2 = GRPORolloutTrajectory(group_key="g1", task_id="t", scene_id="s1", seed=2, episode_return=1.0, success=True)

    rid0 = exp_buf.push_trajectory(t0, priority=1.0, policy_version=1)
    rid1 = exp_buf.push_trajectory(t1, priority=2.0, policy_version=1)
    assert rid1 > rid0
    v1 = exp_buf.flush_to_lance()
    assert v1 is not None and lance_uri.exists()

    # Push 3rd trajectory into capacity-2 buffer -> evicts rid0!
    rid2 = exp_buf.push_trajectory(t2, priority=3.0, policy_version=2)
    assert exp_buf.get_entry(rid0) is None
    assert exp_buf.get_entry(rid1) is not None and exp_buf.get_entry(rid2) is not None

    # Eviction-safe update_priorities: passing stale rid0 alongside active rid1 & rid2 must update ONLY rid1, rid2!
    n_upd = exp_buf.update_priorities([rid0, rid1, rid2], [99.0, 5.5, 7.5])
    assert n_upd == 2
    assert math.isclose(exp_buf.get_entry(rid1).priority, 5.5, rel_tol=1e-6)  # type: ignore[union-attr]
    assert math.isclose(exp_buf.get_entry(rid2).priority, 7.5, rel_tol=1e-6)  # type: ignore[union-attr]

    v2 = exp_buf.flush_to_lance()
    assert v2 is not None and v2 > v1

    # Pin immutable version 1 and verify selective column read + reload returns exact v1 subset
    pinned = exp_buf.pin_version(v1)
    assert pinned == v1
    col_tbl = exp_buf.read_columns_from_lance(["record_id", "priority"], version=v1)
    assert sorted(col_tbl.to_pydict()["record_id"]) == [rid0, rid1]

    exp_buf_reloaded = SharedExperienceBuffer(max_trajectories=10, lance_uri=lance_uri)
    n_loaded = exp_buf_reloaded.load_from_lance(version=v1, replace=True)
    assert n_loaded == 2 and exp_buf_reloaded.get_entry(rid0) is not None

    # 5. DeltaWeightSync: transfers ONLY trainable weights & restores worker weights
    src_model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
    dst_model = copy.deepcopy(src_model)
    for p in src_model[0].parameters():
        p.requires_grad = False
    with torch.no_grad():
        src_model[1].weight.add_(0.25)
    delta = DeltaWeightSync.extract_delta(src_model, only_trainable=True, policy_version=3)
    assert 0.0 < delta["transfer_fraction"] < 1.0
    raw_bytes = DeltaWeightSync.serialize_delta(delta)
    delta_rt = DeltaWeightSync.deserialize_delta(raw_bytes)
    apply_res = DeltaWeightSync.apply_delta(dst_model, delta_rt)
    assert apply_res["policy_version"] == 3 and apply_res["missing_keys"] == []
    assert torch.allclose(src_model[1].weight, dst_model[1].weight, atol=1e-6)

    # 6. DynamicGPUPoolAllocator (App. F.3 Fig. 48B)
    alloc = DynamicGPUPoolAllocator(total_gpus=80, shared_pool_size=40, eval_pool_size=40)
    a1 = alloc.allocate_phase("rollout_and_eval")
    assert len(a1["rollout"]) == 40 and len(a1["evaluation"]) == 40 and len(a1["training"]) == 0
    a2 = alloc.allocate_phase("train_and_eval")
    assert len(a2["training"]) == 40 and len(a2["evaluation"]) == 40
    a3 = alloc.reallocate("evaluation", "training", 8)
    assert len(a3["training"]) == 48 and len(a3["evaluation"]) == 32
    assert math.isclose(alloc.pool_summary()["utilization"], 1.0, rel_tol=1e-6)

    # 7. StatefulRLRecoveryManager: CPU + CUDA RNG restore & Fig. 48D 3-way record classification!
    rec_buf = SharedExperienceBuffer(max_trajectories=16)
    r_reflected = rec_buf.push_trajectory(t0, policy_version=1)
    r_eligible = rec_buf.push_trajectory(t1, policy_version=1)
    rec_buf.mark_records_consumed([r_reflected], step=5)

    mem_table = PersistentContextMemoryTable()
    mem_table.update_group_memory("g0", [1.0, 0.5])
    dummy_model = nn.Linear(4, 4)
    dummy_opt = torch.optim.AdamW(dummy_model.parameters(), lr=1e-3)
    recovery = StatefulRLRecoveryManager(checkpoint_dir=tmp_path / "ckpts")

    ckpt_path = recovery.save_snapshot(
        step=7,
        model=dummy_model,
        optimizer=dummy_opt,
        experience_buffer=rec_buf,
        context_memory=mem_table,
        policy_version=1,
        reflected_record_ids=[r_reflected],
    )
    # Draw post-snapshot RNG samples & push an uncommitted post-crash policy_version=2 record
    expected_cpu_draw = torch.randn(4)
    expected_cuda_draw = torch.randn(4, device="cuda") if torch.cuda.is_available() else None

    r_discarded = rec_buf.push_trajectory(t2, policy_version=2)  # newer than restored policy_version=1!
    _ = torch.randn(100)  # advance RNG state
    if torch.cuda.is_available():
        _ = torch.randn(100, device="cuda")

    restored = recovery.restore_snapshot(
        model=dummy_model,
        optimizer=dummy_opt,
        experience_buffer=rec_buf,
        context_memory=mem_table,
        checkpoint_path=ckpt_path,
        preserve_live_buffer=True,
    )
    assert restored["step"] == 7
    assert torch.equal(torch.randn(4), expected_cpu_draw), "CPU RNG state was not restored exactly!"
    if torch.cuda.is_available():
        assert restored["cuda_rng_restored"] is True
        assert torch.equal(torch.randn(4, device="cuda"), expected_cuda_draw), "CUDA RNG state was not restored!"

    cls = restored["record_classification"]
    assert cls is not None
    assert r_reflected in cls.reflected
    assert r_discarded in cls.discarded
    assert r_eligible in cls.eligible
