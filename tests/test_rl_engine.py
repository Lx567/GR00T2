"""Comprehensive unit tests for GR00T 2 RL Post-Training Suite (Sec. 6 & App. F, Eqs. 10-20)."""

from __future__ import annotations

import math
import torch

from groot2.configs.model_config import GR00T2Config
from groot2.models.wam import GR00T2WorldActionModel
from groot2.rl import (
    BoundedResidualAccumulator,
    CoefficientsPreservingSampler,
    ConditioningLatentNoiseAugmenter,
    DreamDojoEnv,
    FrozenGR00T2FeatureAssembler,
    GRPOCPSTrainer,
    MultiViewCanvasTiler,
    OnlineResidualSACTrainer,
    PersistentContextMemoryTable,
    ResidualTransition,
    SelfImitationTrainer,
    SharedExperienceBuffer,
    StatefulRLRecoveryManager,
    VideoMAERewardDetector,
    compute_flow_data_and_noise_estimates,
    update_context_sliding_tail,
)


def test_cps_eq10_and_eq11_stochastic_sampling():
    """Verify Eq. (10) clean/noise estimates and Eq. (11) Coefficients-Preserving Sampling on H_e."""
    a_k = torch.randn(2, 16, 8)
    v_k = torch.randn(2, 16, 8)
    sigma_k = 0.75
    sigma_next = 0.50

    a_hat_data, eps_hat = compute_flow_data_and_noise_estimates(a_k, v_k, sigma_k)
    assert torch.allclose(a_hat_data, a_k - sigma_k * v_k, atol=1e-6)
    assert torch.allclose(eps_hat, a_k + (1.0 - sigma_k) * v_k, atol=1e-6)
    # Identity: (1 - sigma_k) * a_hat_data + sigma_k * eps_hat == a_k
    recon = (1.0 - sigma_k) * a_hat_data + sigma_k * eps_hat
    assert torch.allclose(recon, a_k, atol=1e-6)

    sampler = CoefficientsPreservingSampler(eta=0.5, s_min=0.01, s_max=0.5, executed_horizon=8)
    step_out = sampler.step(a_k, v_k, sigma_k=sigma_k, sigma_next=sigma_next, executed_horizon=8)
    assert step_out.a_next.shape == (2, 16, 8)
    assert step_out.a_next_exec.shape == (2, 8, 8)
    assert step_out.log_prob_exec.shape == (2,)
    # Unexecuted tail [8:16] must evolve deterministically (eta=0):
    expected_tail = (1.0 - sigma_next) * a_hat_data[:, 8:] + sigma_next * eps_hat[:, 8:]
    assert torch.allclose(step_out.a_next[:, 8:], expected_tail, atol=1e-6)

    log_p_eval = sampler.evaluate_transition_log_prob(
        a_k, step_out.a_next_exec, v_k, sigma_k=sigma_k, sigma_next=sigma_next, executed_horizon=8
    )
    assert torch.allclose(log_p_eval, step_out.log_prob_exec, atol=1e-5)


def test_context_memory_table_eq12_eq13_eq14():
    """Verify Eqs. (12)-(14): h_g=0 on first visit, h_g=2 on subsequent visits, length norm & EMA."""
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
    assert len(step_advs) == 2
    assert step_advs[0].shape == (4,)
    assert step_advs[1].shape == (6,)
    assert scale_c > 0.0


def test_grpo_cps_eq15_and_self_imitation_eq16():
    """Verify Eq. (15) Clipped Surrogate on K_joint={0, 2} and Eq. (16) Self-Imitation."""
    cfg = GR00T2Config.debug(variant="turbo")
    policy = GR00T2WorldActionModel(cfg)
    env = DreamDojoEnv(mode="YAM", action_dim=8, action_horizon=8, state_dim=8, max_episode_chunks=2)

    trainer = GRPOCPSTrainer(
        policy=policy,
        action_horizon=8,
        executed_horizon=4,
        action_dim=8,
        lr=1e-4,
    )
    traj1 = trainer.collect_episode(env, task_id="pick", scene_id="s0", seed=0, max_chunks=2)
    traj2 = trainer.collect_episode(env, task_id="pick", scene_id="s0", seed=0, max_chunks=2)
    # Force one trajectory to be successful for advantage contrast & Self-Imitation filtering
    traj1.episode_return = 1.0
    traj1.success = True
    traj2.episode_return = 0.0
    traj2.success = False

    # Verify each chunk step recorded exactly 2 joint transitions (k=0 and k=2)
    for step in traj1.steps:
        assert [jt.step_k for jt in step.joint_transitions] == [0, 2]

    grpo_metrics = trainer.update_from_trajectories([traj1, traj2], ppo_epochs=1)
    assert "total_loss" in grpo_metrics
    assert grpo_metrics["num_joint_transitions"] == (traj1.length + traj2.length) * 2

    # Eq. (16) Self-Imitation on successful trajectories D_succ = {tau : R(tau) == 1}
    si_trainer = SelfImitationTrainer(sft_policy=policy, lambda_v=1.0, lambda_a=1.0)
    added = si_trainer.ingest_trajectories([traj1, traj2])
    assert added == traj1.length
    si_metrics = si_trainer.train_step(batch_size=2)
    assert si_metrics["num_samples"] > 0


def test_residual_sac_eq17_and_eq18():
    """Verify Eq. (17) bounded residual accumulation (Euclidean & SE(3)) and Eq. (18) 50/50 Demo-SAC."""
    acc_euc = BoundedResidualAccumulator(action_dim=8, gamma_res=0.5, bound=0.1, composition_mode="euclidean")
    x_base = torch.zeros(2, 4, 8)
    delta_chunk = torch.ones(2, 4, 8) * 0.5
    x_cmd, offsets = acc_euc.rollout_chunk(x_base, delta_chunk)
    assert x_cmd.shape == (2, 4, 8)
    assert torch.all(offsets.abs() <= 0.1 + 1e-6)

    acc_se3 = BoundedResidualAccumulator(action_dim=8, gamma_res=0.5, bound=0.1, composition_mode="se3")
    x_cmd_se3, _ = acc_se3.rollout_chunk(x_base, delta_chunk)
    assert x_cmd_se3.shape == (2, 4, 8)

    sac_trainer = OnlineResidualSACTrainer(z_dim=16, action_dim=8, hidden_dim=32)
    for _ in range(6):
        z = torch.randn(16)
        a_b = torch.randn(8)
        d_a = torch.randn(8) * 0.02
        sac_trainer.replay_buffer.add_online(
            ResidualTransition(z=z, a_base=a_b, delta_a=d_a, reward=1.0, next_z=z, done=False)
        )
        sac_trainer.replay_buffer.add_demo(
            ResidualTransition(
                z=z, a_base=a_b, delta_a=d_a, reward=1.0, next_z=z, done=False, a_demo=a_b + d_a
            )
        )
    sac_metrics = sac_trainer.update_step(batch_size=8)
    assert "actor_loss" in sac_metrics and "critic_loss" in sac_metrics


def test_dreamdojo_env_eq19_eq20_and_online_infra(tmp_path):
    """Verify DreamDojo canvas tiler, Eq. (19) sliding tail, Eq. (20) noise levels, and online infra."""
    tiler_yam = MultiViewCanvasTiler(mode="YAM")
    views_yam = torch.rand(1, 4, 3, 240, 320)
    canvas_yam = tiler_yam.tile(views_yam)
    assert canvas_yam.shape == (1, 3, 480, 640)

    tiler_droid = MultiViewCanvasTiler(mode="DROID")
    views_droid = torch.rand(1, 3, 3, 180, 320)
    canvas_droid = tiler_droid.tile(views_droid)
    assert canvas_droid.shape == (1, 3, 192, 960)
    assert canvas_droid.shape[-2] % 16 == 0 and canvas_droid.shape[-1] % 16 == 0

    # Eq. (19): N_c=2, N_f=12 -> Tail_2([C_r, F_r])
    c_r = torch.randn(2, 16, 2, 6, 8)
    f_r = torch.randn(2, 16, 12, 6, 8)
    c_next = update_context_sliding_tail(c_r, f_r, n_context=2, time_dim=2)
    assert c_next.shape == (2, 16, 2, 6, 8)
    assert torch.equal(c_next, f_r[:, :, -2:, :, :])

    # Eq. (20): discrete noise levels {0.0, 0.0245, 0.0480, 0.0925} with probs {0.2, 0.2, 0.4, 0.2}
    aug = ConditioningLatentNoiseAugmenter()
    c_tilde, sigmas = aug.augment(c_r)
    assert c_tilde.shape == c_r.shape
    allowed = {0.0, 0.0245, 0.0480, 0.0925}
    assert all(round(float(s.item()), 4) in allowed for s in sigmas)

    detector = VideoMAERewardDetector()
    p_succ, is_succ = detector.predict_success(torch.randn(2, 3, 4, 64, 64))
    assert p_succ.shape == (2,) and is_succ.shape == (2,)

    # Online infra: SharedExperienceBuffer + StatefulRLRecoveryManager
    exp_buf = SharedExperienceBuffer(max_trajectories=32)
    mem_table = PersistentContextMemoryTable()
    mem_table.update_group_memory("g0", [1.0, 0.5])
    dummy_model = torch.nn.Linear(4, 4)
    dummy_opt = torch.optim.AdamW(dummy_model.parameters(), lr=1e-3)
    recovery = StatefulRLRecoveryManager(checkpoint_dir=tmp_path)
    ckpt_path = recovery.save_snapshot(
        step=7,
        model=dummy_model,
        optimizer=dummy_opt,
        experience_buffer=exp_buf,
        context_memory=mem_table,
    )
    restored = recovery.restore_snapshot(
        model=dummy_model,
        optimizer=dummy_opt,
        experience_buffer=exp_buf,
        context_memory=mem_table,
        checkpoint_path=ckpt_path,
    )
    assert restored["step"] == 7
