"""Comprehensive unit tests for GR00T 2 Core Model Architecture (Sec. 4 & App. A)."""

from __future__ import annotations

import unittest
import torch

from groot2.configs.model_config import (
    DEFAULT_EMBODIMENT_SPECS,
    EmbodimentTag,
    GR00T2Config,
    get_embodiment_spec,
)
from groot2.models.dit import (
    AdaLNZeroModulator,
    DualPathJointAttention,
    GR00T2DiTBackbone,
    TimestepEmbedder,
)
from groot2.models.encoders import (
    CosmosReason1TextEncoder,
    EmbodimentRouter,
    UnifiedSequenceAssembler,
)
from groot2.models.vae import CameraViewEmbedding, FrozenVideoVAE
from groot2.models.wam import (
    GR00T2TurboModel,
    GR00T2WorldActionModel,
    LoRALinear,
    apply_lora_to_dit,
    merge_lora_weights,
)


def test_wan21_and_wan22_turbo_vae_token_counts_and_bypass():
    """Verify Wan 2.1 (280 tokens/frame/cam) and Wan 2.2 Turbo (70 tokens/frame/cam) VAEs."""
    cfg_std = GR00T2Config.debug(variant="standard")
    cfg_turbo = GR00T2Config.debug(variant="turbo")

    assert cfg_std.tokens_per_latent_frame_per_camera == 280
    assert cfg_turbo.tokens_per_latent_frame_per_camera == 70

    vae_std = FrozenVideoVAE(cfg_std)
    vae_turbo = FrozenVideoVAE(cfg_turbo)

    # 2 cameras, 5 history frames at 224x320 -> T_lat = 2
    frames = torch.randn(1, 2, 5, 3, 224, 320)
    z_std, tok_std = vae_std.encode_video(frames, camera_names=["top", "left_wrist"])
    z_turbo, tok_turbo = vae_turbo.encode_video(frames, camera_names=["top", "left_wrist"])

    assert z_std.shape == (1, 2, 2, 16, 28, 40)
    assert tok_std.shape == (1, 2 * 2 * 280, cfg_std.hidden_dim)

    assert z_turbo.shape == (1, 2, 2, 16, 14, 20)
    assert tok_turbo.shape == (1, 2 * 2 * 70, cfg_turbo.hidden_dim)

    # Real-time control bypass skips pixel decoding
    assert vae_turbo.decode_latents(z_turbo, bypass=True) is None
    recon = vae_turbo.decode_latents(z_turbo[:, :, :1], bypass=False, target_num_frames=4)
    assert recon is not None
    assert recon.shape == (1, 2, 4, 3, 224, 320)


def test_camera_view_embedding():
    """Verify CameraViewEmbedding differentiates camera views and adds 3D positional embeddings."""
    view_emb = CameraViewEmbedding(hidden_dim=64, max_cameras=8)
    v_top = view_emb.get_view_vector("top", device=torch.device("cpu"), dtype=torch.float32)
    v_lw = view_emb.get_view_vector("left_wrist", device=torch.device("cpu"), dtype=torch.float32)
    assert v_top.shape == (1, 1, 64)
    assert not torch.allclose(v_top, v_lw)

    tokens = torch.zeros(2, 3, 2 * 7 * 10, 64)
    out = view_emb(
        tokens,
        num_cameras=3,
        num_latent_frames=2,
        patch_grid_h=7,
        patch_grid_w=10,
        camera_names=["head", "left_wrist", "right_wrist"],
    )
    assert out.shape == (2, 3, 140, 64)
    assert not torch.allclose(out[:, 0], out[:, 1])


def test_cosmos_reason1_instruction_cache():
    """Verify O(1) instruction embedding cache across denoising steps and repeated calls."""
    cfg = GR00T2Config.debug(variant="turbo")
    encoder = CosmosReason1TextEncoder(cfg)
    encoder.clear_cache()

    prompt = "Pick up the red apple with the left arm"
    h1 = encoder(prompt, batch_size=2)
    assert h1.shape == (2, cfg.max_text_len, cfg.hidden_dim)
    assert encoder.cache_misses == 1
    assert encoder.cache_hits == 0

    h2 = encoder(prompt, batch_size=2)
    assert encoder.cache_misses == 1
    assert encoder.cache_hits == 1
    assert torch.equal(h1, h2)


def test_embodiment_router_and_sequence_assembler():
    """Verify EmbodimentRouter across YAM, DEXTER, DEXUMI, G1, and DROID specs."""
    cfg = GR00T2Config.debug(variant="turbo")
    router = EmbodimentRouter(cfg)
    assembler = UnifiedSequenceAssembler()

    for tag in [
        EmbodimentTag.YAM,
        EmbodimentTag.DEXTER,
        EmbodimentTag.DEXUMI,
        EmbodimentTag.G1,
        EmbodimentTag.DROID,
    ]:
        spec = get_embodiment_spec(tag)
        state = torch.randn(2, spec.state_dim)
        actions = torch.randn(2, spec.action_horizon, spec.action_dim)
        prefix = torch.randn(2, 4, spec.action_dim)

        s_tok = router.encode_state(state, tag)
        a_tok = router.encode_action(
            actions, tag, committed_prefix=prefix, inject_rtc_noise=True
        )
        assert s_tok.shape == (2, 1, cfg.hidden_dim)
        assert a_tok.shape == (2, spec.action_horizon, cfg.hidden_dim)

        z_hist = torch.randn(2, 140, cfg.hidden_dim)
        z_fut = torch.randn(2, 70, cfg.hidden_dim)
        unified_x, layout = assembler.assemble(z_hist, z_fut, s_tok, a_tok)
        assert unified_x.shape == (2, 140 + 70 + 1 + spec.action_horizon, cfg.hidden_dim)

        zh, zf, st, at = assembler.split_sequence(unified_x, layout)
        assert zh.shape == z_hist.shape
        assert zf.shape == z_fut.shape
        assert st is not None and st.shape == s_tok.shape
        assert at is not None and at.shape == a_tok.shape

        decoded = router.decode_action(at, tag)
        assert decoded.shape == (2, spec.action_horizon, spec.action_dim)


def test_adaln_zero_9_vector_modulation_and_dual_path_attention():
    """Verify AdaLN-Zero 9-vector zero initialization and DualPathJointAttention K/V caching."""
    d = 128
    modulator = AdaLNZeroModulator(hidden_dim=d)
    h_time = torch.randn(2, d)
    vecs = modulator(h_time)
    assert len(vecs) == 9
    for v in vecs:
        assert v.shape == (2, d)
        assert torch.allclose(v, torch.zeros_like(v))

    attn = DualPathJointAttention(hidden_dim=d, num_heads=4)
    n_video = 40
    n_action = 16
    x = torch.randn(2, n_video + n_action, d)

    out_joint, kv_cache = attn(x, n_video_tokens=n_video, mode="joint")
    assert out_joint.shape == (2, n_video + n_action, d)
    assert kv_cache[0].shape == (2, 4, n_video, d // 4)
    assert attn.joint_pass_count == 1
    assert attn.cached_pass_count == 0

    out_cached, kv_cache_2 = attn(
        x, n_video_tokens=n_video, mode="action_only_cached", cached_kv_v=kv_cache
    )
    assert out_cached.shape == (2, n_video + n_action, d)
    assert torch.allclose(out_cached[:, :n_video, :], torch.zeros_like(out_cached[:, :n_video, :]))
    assert attn.cached_pass_count == 1
    assert torch.equal(kv_cache[0], kv_cache_2[0])


def test_wam_flow_matching_and_decoupled_solver_schedules():
    """Verify Stage 1/2/3 Flow Matching loss and 4v4a / 2v4a / 1v2a K/V cached inference."""
    cfg = GR00T2Config.debug(variant="turbo")
    model = GR00T2WorldActionModel(cfg)

    hist_video = torch.randn(2, 3, 5, 3, 224, 320)
    fut_video = torch.randn(2, 3, 4, 3, 224, 320)
    state = torch.randn(2, 32)
    actions = torch.randn(2, 48, 32)

    # Stage 1: video-only flow matching (lambda_action=0)
    out_s1 = model(
        history_video=hist_video[:, :1],
        future_video=fut_video[:, :1],
        instructions="human picking object",
        embodiment_tag=EmbodimentTag.HUMAN_1M,
        lambda_video=1.0,
        lambda_action=0.0,
    )
    assert out_s1["loss"].requires_grad
    assert float(out_s1["loss_action"].item()) == 0.0

    # Stage 2/3: joint video + action flow matching with RTC prefix
    prefix = actions[:, :4, :].clone()
    out_s3 = model(
        history_video=hist_video,
        future_video=fut_video,
        instructions=["fold towel", "place cup"],
        state=state,
        actions=actions,
        embodiment_tag=EmbodimentTag.YAM,
        committed_action_prefix=prefix,
        inject_rtc_noise=True,
    )
    assert out_s3["loss"].requires_grad
    assert float(out_s3["loss_video"].item()) > 0.0
    assert float(out_s3["loss_action"].item()) > 0.0

    # Verify solver schedules: 4v4a, 2v4a, 1v2a
    s_4v4a = model.sample_actions_and_video(
        history_video=hist_video[:1],
        state=state[:1],
        embodiment_tag=EmbodimentTag.YAM,
        solver_schedule="4v4a",
        decode_video=False,
    )
    assert s_4v4a["telemetry"] == {"joint_passes": 4, "cached_passes": 0}
    assert s_4v4a["predicted_video"] is None
    assert s_4v4a["actions"].shape == (1, 48, 32)

    s_2v4a = model.sample_actions_and_video(
        history_video=hist_video[:1],
        state=state[:1],
        embodiment_tag=EmbodimentTag.YAM,
        solver_schedule="2v4a",
        committed_action_prefix=prefix[:1],
        decode_video=False,
    )
    assert s_2v4a["telemetry"] == {"joint_passes": 2, "cached_passes": 2}
    assert torch.allclose(s_2v4a["actions"][:, :4, :], prefix[:1])

    s_1v2a = model.sample_actions_and_video(
        history_video=hist_video[:1],
        state=state[:1],
        embodiment_tag=EmbodimentTag.YAM,
        solver_schedule="1v2a",
        decode_video=True,
    )
    assert s_1v2a["telemetry"] == {"joint_passes": 1, "cached_passes": 1}
    assert s_1v2a["predicted_video"] is not None


def test_rank32_lora_injection_and_exact_weight_merging():
    """Verify Rank-32 LoRA attachment, parameter freezing, training step, and exact merge."""
    cfg = GR00T2Config.debug(variant="turbo")
    model = GR00T2TurboModel(config=cfg)
    apply_lora_to_dit(model, rank=32, alpha=32.0)

    assert model.lora_applied
    assert getattr(model, "num_lora_layers", 0) > 0

    # Ensure only LoRA parameters are trainable
    trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert len(trainable_names) > 0
    assert all("lora_A" in n or "lora_B" in n for n in trainable_names)

    # Perturb lora_B so LoRA adapter has a non-zero effect
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(mean=0.0, std=0.05)

    model.eval()
    hist_video = torch.randn(1, 3, 5, 3, 224, 320)
    state = torch.randn(1, 32)
    init_v = torch.randn(1, 3, 1, 16, 14, 20)
    init_a = torch.randn(1, 48, 32)

    out_before_merge = model.sample_actions_and_video(
        history_video=hist_video,
        state=state,
        embodiment_tag=EmbodimentTag.YAM,
        solver_schedule="1v2a",
        initial_video_noise=init_v,
        initial_action_noise=init_a,
    )

    merge_lora_weights(model, unwrap_linear=True)
    assert model.lora_merged

    out_after_merge = model.sample_actions_and_video(
        history_video=hist_video,
        state=state,
        embodiment_tag=EmbodimentTag.YAM,
        solver_schedule="1v2a",
        initial_video_noise=init_v,
        initial_action_noise=init_a,
    )

    assert torch.allclose(
        out_before_merge["actions"], out_after_merge["actions"], atol=1e-5
    )
    assert torch.allclose(
        out_before_merge["video_latents"], out_after_merge["video_latents"], atol=1e-5
    )
