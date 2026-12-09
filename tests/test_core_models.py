"""Comprehensive unit tests for GR00T 2 Core Model Architecture (Sec. 4 & App. A)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import List, Tuple

import pytest
import torch

from groot2.configs.model_config import (
    DEFAULT_EMBODIMENT_SPECS,
    EmbodimentTag,
    GR00T2Config,
    get_embodiment_spec,
)
from groot2.models.dit import (
    ActionChunkConditionedDiT,
    AdaLNZeroModulator,
    AttentionOpWithKVCache,
    DualPathJointAttention,
    GR00T2DiTBackbone,
    KVCacheConfig,
    LanguageCrossAttention,
    MultiCameraVideoRopePosition3DEmb,
    TimestepEmbedder,
    VideoSeqPos,
    build_packed_asymmetric_mask,
)
from groot2.models.encoders import (
    CosmosReason1TextEncoder,
    EmbodimentRouter,
    UnifiedSequenceAssembler,
)
from groot2.models.vae import (
    WAN21_MEAN,
    WAN21_STD,
    WAN22_MEAN,
    WAN22_STD,
    CameraViewEmbedding,
    FrozenVideoVAE,
    Wan21VAEModel,
    Wan22VAEModel,
)
from groot2.models.wam import (
    FlowUniPCMultistepScheduler,
    GR00T2TurboModel,
    GR00T2WorldActionModel,
    LoRALinear,
    RectifiedFlowSchedule,
    apply_lora_to_dit,
    merge_lora_weights,
)


def test_config_yaml_consistency_and_canonical_embodiments(tmp_path: Path):
    """Verify default.yaml matches GR00T2Config presets, to_yaml/from_yaml round-trip, and canonical specs."""
    yaml_path = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    assert yaml_path.exists()

    cfg_2b_yaml = GR00T2Config.from_yaml(yaml_path, preset="2B")
    cfg_2b_code = GR00T2Config.standard_2b()
    assert cfg_2b_yaml.hidden_dim == cfg_2b_code.hidden_dim == 2048
    assert cfg_2b_yaml.num_layers == cfg_2b_code.num_layers == 28
    assert cfg_2b_yaml.num_heads == cfg_2b_code.num_heads == 16
    assert cfg_2b_yaml.vae_latent_channels == 16
    assert cfg_2b_yaml.tokens_per_latent_frame_per_camera == 280
    assert cfg_2b_yaml.crossattn_proj_in_channels == 100352

    cfg_turbo_yaml = GR00T2Config.from_yaml(yaml_path, preset="turbo")
    cfg_turbo_code = GR00T2Config.turbo_2b()
    assert cfg_turbo_yaml.variant == cfg_turbo_code.variant == "turbo"
    assert cfg_turbo_yaml.vae_type == "wan2.2"
    assert cfg_turbo_yaml.vae_latent_channels == 48
    assert cfg_turbo_yaml.tokens_per_latent_frame_per_camera == 70

    # Flat YAML round-trip
    out_yaml = tmp_path / "roundtrip.yaml"
    cfg_turbo_yaml.to_yaml(out_yaml)
    cfg_rt = GR00T2Config.from_yaml(out_yaml)
    assert cfg_rt.hidden_dim == 2048
    assert cfg_rt.vae_latent_channels == 48
    assert cfg_rt.variant == "turbo"
    assert cfg_rt.embodiment_specs[EmbodimentTag.YAM].gripper_indices == (9, 19)

    # Canonical embodiment dimensions & layouts
    yam = DEFAULT_EMBODIMENT_SPECS[EmbodimentTag.YAM]
    assert yam.state_dim == 32 and yam.action_dim == 32 and yam.gripper_indices == (9, 19)
    assert yam.camera_names == ("top", "bottom", "left_wrist", "right_wrist")

    umi = DEFAULT_EMBODIMENT_SPECS[EmbodimentTag.UMI_GRIPPER]
    assert umi.state_dim == 20 and umi.action_dim == 20 and umi.gripper_indices == (9, 19)

    dexter = DEFAULT_EMBODIMENT_SPECS[EmbodimentTag.DEXTER]
    assert dexter.state_dim == 62 and dexter.action_dim == 62 and dexter.num_cameras == 3

    dexumi = DEFAULT_EMBODIMENT_SPECS[EmbodimentTag.DEXUMI]
    assert dexumi.state_dim == 34 and dexumi.action_dim == 50
    assert dexumi.action_horizon == 40 and dexumi.control_hz == pytest.approx(22.5)

    wuji = DEFAULT_EMBODIMENT_SPECS[EmbodimentTag.WUJI]
    assert wuji.state_dim == 58 and wuji.action_dim == 58

    g1 = DEFAULT_EMBODIMENT_SPECS[EmbodimentTag.G1]
    assert g1.state_dim == 31 and g1.action_dim == 66
    assert g1.action_horizon == 80 and g1.control_hz == pytest.approx(50.0)
    assert g1.gripper_indices == (64, 65)

    droid = DEFAULT_EMBODIMENT_SPECS[EmbodimentTag.DROID]
    assert droid.state_dim == 14 and droid.action_dim == 14 and droid.dreamdojo_action_dim == 8

    h1m = DEFAULT_EMBODIMENT_SPECS[EmbodimentTag.HUMAN_1M]
    assert h1m.state_dim == 132 and h1m.action_dim == 132 and h1m.num_cameras == 1


def test_full_2b_dit_param_counts_cosmos_572_keys_and_checkpoint_loading(tmp_path: Path):
    """Verify full 2B Standard/Turbo parameter counts, 572/572 Cosmos-Predict2.5 keys, and checkpoint loading."""
    with torch.device("meta"):
        dit_std = GR00T2DiTBackbone(GR00T2Config.standard_2b())
        dit_turbo = GR00T2DiTBackbone(GR00T2Config.turbo_2b())

    std_params = sum(p.numel() for p in dit_std.parameters())
    turbo_params = sum(p.numel() for p in dit_turbo.parameters())
    assert std_params == 2_059_174_912, f"Unexpected 2B standard param count: {std_params}"
    assert turbo_params == 2_059_699_200, f"Unexpected 2B turbo param count: {turbo_params}"

    std_sd = dit_std.state_dict()
    turbo_sd = dit_turbo.state_dict()
    assert len(std_sd) == 572
    assert len(turbo_sd) == 572

    expected_cosmos_keys = {
        "x_embedder.proj.1.weight",
        "t_embedder.1.linear_1.weight",
        "t_embedder.1.linear_2.weight",
        "t_embedding_norm.weight",
        "crossattn_proj.0.weight",
        "final_layer.linear.weight",
        "final_layer.adaln_modulation.1.weight",
        "final_layer.adaln_modulation.2.weight",
        "blocks.0.self_attn.q_proj.weight",
        "blocks.0.self_attn.q_norm.weight",
        "blocks.0.self_attn.k_proj.weight",
        "blocks.0.self_attn.k_norm.weight",
        "blocks.0.self_attn.v_proj.weight",
        "blocks.0.self_attn.output_proj.weight",
        "blocks.0.cross_attn.q_proj.weight",
        "blocks.0.mlp.layer1.weight",
        "blocks.0.mlp.layer2.weight",
        "blocks.0.adaln_modulation_self_attn.1.weight",
        "blocks.27.adaln_modulation_mlp.2.weight",
    }
    assert expected_cosmos_keys.issubset(set(std_sd.keys()))

    # Verify load_cosmos_predict25_checkpoint: prefix stripping, _extra_state dropping, EMA preference, and Wan2.2 adaptation
    torch.manual_seed(0)
    src_std = GR00T2DiTBackbone(GR00T2Config.debug(variant="standard"))
    dst_std = GR00T2DiTBackbone(GR00T2Config.debug(variant="standard"))
    dst_turbo = GR00T2DiTBackbone(GR00T2Config.debug(variant="turbo"))

    # Construct synthetic Cosmos checkpoint with BOTH `net.` (wrong zeros) and `net_ema.` (true weights) + `_extra_state`
    raw_ckpt = {}
    for k, v in src_std.state_dict().items():
        raw_ckpt[f"net_ema.{k}"] = v.clone()
        raw_ckpt[f"net.{k}"] = torch.zeros_like(v)
    raw_ckpt["net_ema.blocks.0.self_attn._extra_state"] = torch.tensor([1, 2, 3])

    ckpt_file = tmp_path / "cosmos_predict25_debug_ema.pt"
    torch.save(raw_ckpt, ckpt_file)

    report_std = dst_std.load_cosmos_predict25_checkpoint(ckpt_file, strict=True)
    assert len(report_std["matched"]) == len(dst_std.state_dict())
    assert len(report_std["missing"]) == 0
    assert len(report_std["unexpected"]) == 0
    assert len(report_std["shape_mismatched"]) == 0
    for k, v in src_std.state_dict().items():
        assert torch.equal(dst_std.state_dict()[k], v)

    # Loading 16-ch standard checkpoint into 48-ch Wan 2.2 Turbo skips only shape-mismatched patch I/O layers
    report_turbo = dst_turbo.load_cosmos_predict25_checkpoint(ckpt_file, strict=False)
    assert len(report_turbo["matched"]) == len(dst_turbo.state_dict()) - 2
    assert len(report_turbo["shape_mismatched"]) == 2
    assert any("x_embedder.proj.1.weight" in m for m in report_turbo["shape_mismatched"])
    assert any("final_layer.linear.weight" in m for m in report_turbo["shape_mismatched"])
    assert torch.equal(
        dst_turbo.state_dict()["blocks.0.self_attn.q_proj.weight"],
        src_std.state_dict()["blocks.0.self_attn.q_proj.weight"],
    )


def test_wan21_and_wan22_turbo_vae_architecture_streaming_and_bypass(tmp_path: Path):
    """Verify full-scale Wan 2.1/2.2 keys & params, pure-latent encode, bypass, and bit-exact CACHE_T=2 streaming."""
    # Full-scale architecture parity on meta device
    with torch.device("meta"):
        full_wan21 = Wan21VAEModel()
        full_wan22 = Wan22VAEModel()

    assert len(full_wan21.state_dict()) == 194
    assert sum(p.numel() for p in full_wan21.parameters()) == 126_892_531
    assert len(full_wan22.state_dict()) == 196
    assert sum(p.numel() for p in full_wan22.parameters()) == 704_688_668
    assert len(WAN21_MEAN) == 16 and len(WAN21_STD) == 16
    assert len(WAN22_MEAN) == 48 and len(WAN22_STD) == 48

    cfg_std = GR00T2Config.debug(variant="standard")
    cfg_turbo = GR00T2Config.debug(variant="turbo")
    assert cfg_std.tokens_per_latent_frame_per_camera == 280
    assert cfg_turbo.tokens_per_latent_frame_per_camera == 70

    torch.manual_seed(1)
    vae_std = FrozenVideoVAE(cfg_std)
    vae_turbo = FrozenVideoVAE(cfg_turbo)

    # Strictly frozen and stays eval() even if train(True) is called
    vae_std.train(True)
    vae_turbo.train(True)
    assert not vae_std.training and not vae_turbo.training
    assert all(not p.requires_grad for p in vae_std.parameters())
    assert all(not p.requires_grad for p in vae_turbo.parameters())

    # 2 cameras, 5 history frames at 224x320 -> T_lat = 2
    frames5 = torch.randn(1, 2, 5, 3, 224, 320).clamp(-1.0, 1.0)
    z_std = vae_std.encode_video(frames5, camera_names=["top", "left_wrist"])
    z_turbo = vae_turbo.encode_video(frames5, camera_names=["top", "left_wrist"])

    assert isinstance(z_std, torch.Tensor) and isinstance(z_turbo, torch.Tensor)
    assert z_std.shape == (1, 2, 2, 16, 28, 40)
    assert z_turbo.shape == (1, 2, 2, 48, 14, 20)

    # Real-time control bypass skips pixel decoding; non-bypass returns exact 1 + (T_lat - 1) * 4 frames
    assert vae_turbo.decode_latents(z_turbo, bypass=True) is None
    recon_1 = vae_turbo.decode_latents(z_turbo[:, :, :1], bypass=False)
    recon_2 = vae_turbo.decode_latents(z_turbo, bypass=False)
    assert recon_1 is not None and recon_1.shape == (1, 2, 1, 3, 224, 320)
    assert recon_2 is not None and recon_2.shape == (1, 2, 5, 3, 224, 320)

    # Bit-exact CACHE_T=2 streaming encode AND decode on 9-frame clip (T_lat = 3) for BOTH Wan 2.1 & Wan 2.2
    clip9 = torch.randn(1, 1, 9, 3, 64, 64).clamp(-1.0, 1.0)
    for vae in (vae_std, vae_turbo):
        z_full = vae.encode_video(clip9)
        assert z_full.shape[2] == 3

        enc_cache = None
        z_chunks = []
        for s_idx, e_idx in ((0, 1), (1, 5), (5, 9)):
            zc, enc_cache = vae.encode_streaming_step(clip9[:, :, s_idx:e_idx], feat_cache=enc_cache)
            z_chunks.append(zc)
        z_stream = torch.cat(z_chunks, dim=2)
        assert torch.allclose(z_full, z_stream, atol=1e-5, rtol=1e-5), (
            f"Streaming encode mismatch for {vae.vae_type}: max_diff={(z_full - z_stream).abs().max().item()}"
        )

        # Full decode vs streaming decode_streaming_step AND stateful decode_latents(use_cache=True)
        r_full = vae.decode_latents(z_full, bypass=False, clamp=False)
        assert r_full is not None and r_full.shape[2] == 9

        dec_cache = None
        r_chunks = []
        for t_i in range(3):
            rc, dec_cache = vae.decode_streaming_step(
                z_full[:, :, t_i : t_i + 1], feat_cache=dec_cache, clamp=False
            )
            r_chunks.append(rc)
        r_stream = torch.cat(r_chunks, dim=2)
        assert torch.allclose(r_full, r_stream, atol=1e-5, rtol=1e-5), (
            f"Streaming decode mismatch for {vae.vae_type}: max_diff={(r_full - r_stream).abs().max().item()}"
        )

        vae.reset_cache()
        r_stateful = torch.cat(
            [
                vae.decode_latents(z_full[:, :, t_i : t_i + 1], bypass=False, use_cache=True, clamp=False)
                for t_i in range(3)
            ],
            dim=2,
        )
        vae.reset_cache()
        assert torch.allclose(r_full, r_stateful, atol=1e-5, rtol=1e-5)

    # Checkpoint save & load_pretrained_checkpoint with `vae.` prefix stripping
    vae_ckpt = tmp_path / "wan22_debug.pt"
    torch.save({f"vae.{k}": v for k, v in vae_turbo.vae.state_dict().items()}, vae_ckpt)
    vae_turbo_reloaded = FrozenVideoVAE(cfg_turbo)
    vae_turbo_reloaded.load_pretrained_checkpoint(str(vae_ckpt), strict=True)
    assert all(not p.requires_grad for p in vae_turbo_reloaded.parameters())
    assert torch.allclose(vae_turbo_reloaded.encode_video(clip9), vae_turbo.encode_video(clip9), atol=1e-6)


def test_camera_view_embedding_deterministic_sha256():
    """Verify CameraViewEmbedding differentiates views and uses deterministic SHA-256 for unknown camera names."""
    view_emb = CameraViewEmbedding(hidden_dim=64, max_cameras=16)
    v_top = view_emb.get_view_vector("top", device=torch.device("cpu"), dtype=torch.float32)
    v_lw = view_emb.get_view_vector("left_wrist", device=torch.device("cpu"), dtype=torch.float32)
    assert v_top.shape == (1, 1, 64)
    assert not torch.allclose(v_top, v_lw)

    # Verify unknown camera index matches exact SHA-256 big-endian modulo formula (process-independent)
    unknown = "custom_shoulder_cam_03"
    expected_idx = int.from_bytes(hashlib.sha256(unknown.encode("utf-8")).digest()[:8], "big") % 16
    assert view_emb.get_view_index(unknown) == expected_idx
    assert view_emb.get_view_index("  CUSTOM_SHOULDER_CAM_03 ") == expected_idx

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


def test_cosmos_reason1_instruction_cache_and_zero_pad_leakage():
    """Verify bounded LRU cache, attention mask generation, and strict zero PAD leakage in cross-attention."""
    cfg = GR00T2Config.debug(variant="turbo")
    encoder = CosmosReason1TextEncoder(cfg, max_cache_size=2)
    encoder.clear_cache()

    prompt = "Pick up the red apple with the left arm"
    h1, mask1 = encoder.encode_with_mask(prompt, batch_size=2)
    assert h1.shape == (2, cfg.max_text_len, cfg.hidden_dim)
    assert mask1.shape == (2, cfg.max_text_len)
    assert mask1.dtype == torch.bool
    assert mask1[:, 0].all() and (~mask1[:, -1]).all()  # valid tokens at start, PAD at tail
    assert encoder.cache_misses == 1 and encoder.cache_hits == 0

    h2, mask2 = encoder.encode_with_mask(prompt, batch_size=2)
    assert encoder.cache_misses == 1 and encoder.cache_hits == 1
    assert torch.equal(h1, h2) and torch.equal(mask1, mask2)

    # Bounded LRU eviction
    encoder("second prompt")
    encoder("third prompt")
    assert encoder.cache_size <= 2

    # Strict ZERO PAD leakage in cross-attention: corrupt PAD slots by +1e5 and verify invariance
    torch.manual_seed(7)
    cross_attn = LanguageCrossAttention(hidden_dim=cfg.hidden_dim, num_heads=cfg.num_heads)
    cross_attn.eval()
    q = torch.randn(2, 12, cfg.hidden_dim)

    h_corrupted = h1.clone()
    h_corrupted[~mask1] = 1e5 * torch.randn_like(h_corrupted[~mask1]) + 1e5

    out_clean = cross_attn(q, h1, text_attention_mask=mask1)
    out_corrupted = cross_attn(q, h_corrupted, text_attention_mask=mask1)
    assert torch.allclose(out_clean, out_corrupted, atol=1e-6, rtol=1e-5), (
        f"Cross-attn leaked PAD tokens! max_diff={(out_clean - out_corrupted).abs().max().item()}"
    )


def test_embodiment_router_and_sequence_assembler_mixed_batch():
    """Verify EmbodimentRouter across canonical embodiments including heterogeneous mixed-embodiment batches."""
    cfg = GR00T2Config.debug(variant="turbo")
    router = EmbodimentRouter(cfg)
    assembler = UnifiedSequenceAssembler()

    for tag in [
        EmbodimentTag.YAM,
        EmbodimentTag.UMI_GRIPPER,
        EmbodimentTag.DEXTER,
        EmbodimentTag.DEXUMI,
        EmbodimentTag.WUJI,
        EmbodimentTag.G1,
        EmbodimentTag.DROID,
    ]:
        spec = get_embodiment_spec(tag)
        state = torch.randn(2, spec.state_dim)
        actions = torch.randn(2, spec.action_horizon, spec.action_dim)
        prefix = torch.randn(2, 4, spec.action_dim)

        s_tok = router.encode_state(state, tag)
        a_tok, p_mask = router.encode_action(
            actions, tag, committed_prefix=prefix, inject_rtc_noise=True, return_prefix_mask=True
        )
        assert s_tok.shape == (2, 1, cfg.hidden_dim)
        assert a_tok.shape == (2, spec.action_horizon, cfg.hidden_dim)
        assert p_mask is not None and p_mask[:, :4].all() and (~p_mask[:, 4:]).all()

        z_hist = torch.randn(2, 140, cfg.hidden_dim)
        z_fut = torch.randn(2, 70, cfg.hidden_dim)
        unified_x, layout = assembler.assemble(z_hist, z_fut, s_tok, a_tok, n_action_prefix=4)
        assert unified_x.shape == (2, 140 + 70 + 1 + spec.action_horizon, cfg.hidden_dim)
        assert layout.n_video_and_state == 211

        zh, zf, st, at = assembler.split_sequence(unified_x, layout)
        assert zh.shape == z_hist.shape and zf.shape == z_fut.shape
        assert st is not None and st.shape == s_tok.shape
        assert at is not None and at.shape == a_tok.shape

        decoded = router.decode_action(at, tag)
        assert decoded.shape == (2, spec.action_horizon, spec.action_dim)

    # Heterogeneous mixed batch: [YAM (32D), DEXTER (62D)]
    s_mix = [torch.randn(32), torch.randn(62)]
    a_mix = [torch.randn(48, 32), torch.randn(48, 62)]
    tags_mix = [EmbodimentTag.YAM, EmbodimentTag.DEXTER]
    s_tok_mix = router.encode_state(s_mix, tags_mix)
    a_tok_mix = router.encode_action(a_mix, tags_mix)
    assert s_tok_mix.shape == (2, 1, cfg.hidden_dim)
    assert a_tok_mix.shape == (2, 48, cfg.hidden_dim)
    dec_list = router.decode_action(a_tok_mix, tags_mix, pad_mixed_output=False)
    assert isinstance(dec_list, list) and dec_list[0].shape == (48, 32) and dec_list[1].shape == (48, 62)


def test_3d_ntk_rope_monotonicity_clean_hist_tau0_asymmetric_attn_and_packed_varlen():
    """Verify 3D RoPE monotonicity, clean z_hist tau=0, asymmetric masking, and 32k packed varlen isolation."""
    torch.manual_seed(11)
    cfg = GR00T2Config.debug(variant="turbo")
    dit = GR00T2DiTBackbone(cfg)
    dit.eval()

    # 1. 3D NTK RoPE strictly monotonic across [z_hist (t=0..1) | z_fut (t=2..3)] with zero aliasing
    rope = MultiCameraVideoRopePosition3DEmb(head_dim=cfg.head_dim, len_h=16, len_w=16, len_t=16, n_cameras=2)
    em = rope.generate_multicam_embeddings(num_cameras=2, t_hist=2, t_fut=2, h=4, w=5)
    per_frame = 4 * 5
    em_hist_cam0_t0 = em[0:per_frame]
    em_hist_cam0_t1 = em[per_frame : 2 * per_frame]
    em_hist_cam1_t0 = em[2 * per_frame : 3 * per_frame]
    em_fut_cam0_t2 = em[4 * per_frame : 5 * per_frame]
    em_fut_cam0_t3 = em[5 * per_frame : 6 * per_frame]

    assert torch.equal(em_hist_cam0_t0, em_hist_cam1_t0), "Aligned views must share (t, h, w) RoPE coords"
    assert not torch.allclose(em_hist_cam0_t0, em_fut_cam0_t2), "z_fut t=2 must NEVER alias z_hist t=0"
    assert not torch.allclose(em_hist_cam0_t1, em_fut_cam0_t2), "z_fut t=2 must NEVER alias z_hist t=1"
    assert not torch.allclose(em_fut_cam0_t2, em_fut_cam0_t3), "Consecutive future frames must have distinct RoPE"

    # 2. Asymmetric Self-Attention Invariance: perturbing action tokens NEVER alters video+state outputs
    assembler = UnifiedSequenceAssembler()
    n_cam, t_h, t_f, gh, gw = 2, 1, 1, 4, 5
    n_hist = n_cam * t_h * gh * gw
    n_fut = n_cam * t_f * gh * gw
    z_hist = torch.randn(1, n_hist, cfg.hidden_dim)
    z_fut = torch.randn(1, n_fut, cfg.hidden_dim)
    s_tok = torch.randn(1, 1, cfg.hidden_dim)
    a_tok = torch.randn(1, 16, cfg.hidden_dim)
    h_text = torch.randn(1, 8, cfg.hidden_dim)
    text_mask = torch.tensor([[True, True, True, True, False, False, False, False]])

    x1, layout = assembler.assemble(
        z_hist, z_fut, s_tok, a_tok,
        num_cameras=n_cam, num_hist_latent_frames=t_h, num_fut_latent_frames=t_f,
        patch_grid_h=gh, patch_grid_w=gw,
    )
    x2, _ = assembler.assemble(
        z_hist, z_fut, s_tok, a_tok + 50.0 * torch.randn_like(a_tok),
        num_cameras=n_cam, num_hist_latent_frames=t_h, num_fut_latent_frames=t_f,
        patch_grid_h=gh, patch_grid_w=gw,
    )

    out1, kv1 = dit(x1, tau=0.6, tau_action=0.4, h_text=h_text, layout=layout, mode="joint", text_attention_mask=text_mask)
    out2, kv2 = dit(x2, tau=0.6, tau_action=0.4, h_text=h_text, layout=layout, mode="joint", text_attention_mask=text_mask)

    n_vs = layout.n_video_and_state
    assert torch.allclose(out1[:, :n_vs, :], out2[:, :n_vs, :], atol=1e-5), (
        f"Asymmetric mask violated! video+state drifted by {(out1[:, :n_vs] - out2[:, :n_vs]).abs().max().item()}"
    )
    assert not torch.allclose(out1[:, n_vs:, :], out2[:, n_vs:, :], atol=1e-4)

    # 3. Clean z_hist & state tau=0 invariant: schedule assigns tau=0.0 to hist & state, tau_video to z_fut
    t_emb, _, spans = dit._build_joint_modality_schedule(
        tau_video=0.8, tau_action=0.3, layout=layout, batch_size=1, device=x1.device, dtype=x1.dtype
    )
    t_emb_zero, _, _ = dit._build_joint_modality_schedule(
        tau_video=0.0, tau_action=0.0, layout=layout, batch_size=1, device=x1.device, dtype=x1.dtype
    )
    hist_spans = [g for g, s, e in spans if s == 0 and e == n_hist]
    fut_spans = [g for g, s, e in spans if s == n_hist and e == n_hist + n_fut]
    state_spans = [g for g, s, e in spans if s == n_hist + n_fut and e == n_vs]
    assert len(hist_spans) == 1 and len(fut_spans) == 1 and len(state_spans) == 1
    assert torch.allclose(t_emb[:, hist_spans[0], :], t_emb_zero[:, 0, :], atol=1e-6)
    assert torch.allclose(t_emb[:, state_spans[0], :], t_emb_zero[:, 0, :], atol=1e-6)
    assert not torch.allclose(t_emb[:, fut_spans[0], :], t_emb_zero[:, 0, :], atol=1e-4)

    # 4. Exact numerical parity between joint action output and TRUE action_only_cached output (same x_a, tau_a)
    out_cached, _ = dit(
        x1[:, n_vs:, :],
        tau=0.6,
        tau_action=0.4,
        h_text=h_text,
        layout=layout,
        mode="action_only_cached",
        kv_cache=kv1,
        text_attention_mask=text_mask,
    )
    assert out_cached.shape == (1, layout.n_action, cfg.hidden_dim)
    assert torch.allclose(out1[:, n_vs:, :], out_cached, atol=1e-5, rtol=1e-4), (
        f"Joint vs cached action output mismatch: {(out1[:, n_vs:] - out_cached).abs().max().item()}"
    )

    # 5. Packed 32k varlen attention mask: cross-sample isolation + within-sample asymmetric masking
    # Sample 0: tokens 0..4 (video), 5..7 (action); Sample 1: tokens 8..11 (video), 12..14 (action); token 15 pad
    sample_ids = torch.tensor([[0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, -1]])
    is_action = torch.tensor([[False, False, False, False, False, True, True, True, False, False, False, False, True, True, True, False]])
    packed_mask = build_packed_asymmetric_mask(sample_ids=sample_ids, is_action_mask=is_action)
    assert packed_mask.shape == (1, 1, 16, 16)
    # Video in sample 0 cannot see action in sample 0 or anything in sample 1
    assert not packed_mask[0, 0, 0, 5:8].any()
    assert not packed_mask[0, 0, 0, 8:15].any()
    # Action in sample 0 can see video+action in sample 0, but NOT sample 1
    assert packed_mask[0, 0, 6, 0:8].all()
    assert not packed_mask[0, 0, 6, 8:15].any()
    # End-to-end packed forward isolation check
    x_pack1 = torch.randn(1, 16, cfg.hidden_dim)
    x_pack2 = x_pack1.clone()
    x_pack2[:, 8:15, :] += 100.0  # perturb sample 1 massively
    x_pack2[:, 5:8, :] += 100.0   # perturb sample 0 actions massively
    pack_layout = SequenceLayout_helper(n_hist=0, n_fut=0, n_state=0, n_action=0, total=16)
    p_out1, _ = dit(
        x_pack1, tau=0.5, h_text=h_text, layout=pack_layout,
        sample_ids=sample_ids, is_action_mask=is_action, text_attention_mask=text_mask,
    )
    p_out2, _ = dit(
        x_pack2, tau=0.5, h_text=h_text, layout=pack_layout,
        sample_ids=sample_ids, is_action_mask=is_action, text_attention_mask=text_mask,
    )
    # Sample 0 video tokens (0..4) must be 100% invariant to BOTH sample 1 AND sample 0 actions!
    assert torch.allclose(p_out1[:, :5, :], p_out2[:, :5, :], atol=1e-5)


def SequenceLayout_helper(n_hist: int, n_fut: int, n_state: int, n_action: int, total: int):
    from groot2.models.encoders import SequenceLayout

    return SequenceLayout(
        n_hist_video=total,
        n_future_video=0,
        n_state=0,
        n_action=0,
    )


def test_action_only_cached_skips_video_state_compute_via_forward_hooks():
    """Verify TRUE compute skipping: mode='action_only_cached' NEVER passes video/state tokens through DiT blocks."""
    torch.manual_seed(13)
    cfg = GR00T2Config.debug(variant="turbo")
    model = GR00T2WorldActionModel(cfg)
    model.eval()

    observed_q_seq_lens: List[int] = []
    observed_mlp_seq_lens: List[int] = []

    def _q_hook(_mod, inputs):
        observed_q_seq_lens.append(int(inputs[0].shape[1]))

    def _mlp_hook(_mod, inputs):
        observed_mlp_seq_lens.append(int(inputs[0].shape[1]))

    h1 = model.dit.blocks[0].self_attn.q_proj.register_forward_pre_hook(_q_hook)
    h2 = model.dit.blocks[0].mlp.layer1.register_forward_pre_hook(_mlp_hook)
    try:
        hist_video = torch.randn(1, 2, 5, 3, 224, 320).clamp(-1.0, 1.0)
        state = torch.randn(1, 32)
        out = model.sample_actions_and_video(
            history_video=hist_video,
            state=state,
            embodiment_tag=EmbodimentTag.YAM,
            solver_schedule="2v4a",
            decode_video=False,
        )
    finally:
        h1.remove()
        h2.remove()

    assert out["telemetry"] == {"joint_passes": 2, "cached_passes": 2}
    # 2 cameras * (2 hist + 1 fut) * 70 tokens + 1 state = 421 vs tokens; + 48 action tokens = 469 joint tokens.
    # In 2v4a schedule: steps are [joint(0), cached(1), joint(2), cached(3)].
    # Joint pass projects q_vs(421) and q_a(48) separately; cached pass runs ONLY q_a(48) and mlp(48)!
    n_vs = 2 * (2 + 1) * 70 + 1
    n_action = 48
    n_joint = n_vs + n_action
    assert observed_mlp_seq_lens == [n_joint, n_action, n_joint, n_action], (
        f"Expected TRUE action-only compute skip in MLP {[n_joint, n_action, n_joint, n_action]}, "
        f"got {observed_mlp_seq_lens}"
    )
    assert observed_q_seq_lens == [n_vs, n_action, n_action, n_vs, n_action, n_action], (
        f"Expected split joint + action-only q_proj {[n_vs, n_action, n_action, n_vs, n_action, n_action]}, "
        f"got {observed_q_seq_lens}"
    )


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
    assert attn.joint_pass_count == 1 and attn.cached_pass_count == 0

    out_cached, kv_cache_2 = attn(
        x, n_video_tokens=n_video, mode="action_only_cached", cached_kv_v=kv_cache
    )
    assert out_cached.shape == (2, n_video + n_action, d)
    assert torch.allclose(out_cached[:, :n_video, :], torch.zeros_like(out_cached[:, :n_video, :]))
    assert attn.cached_pass_count == 1
    assert torch.equal(kv_cache[0], kv_cache_2[0])


def test_wam_flow_matching_rtc_prefix_masking_decoupled_sigmas_and_schedules():
    """Verify Flow Matching math, ZERO committed RTC prefix loss leakage, decoupled sigmas, and all schedules + CFG."""
    torch.manual_seed(17)
    cfg = GR00T2Config.debug(variant="turbo")
    model = GR00T2WorldActionModel(cfg)

    # 1. Rectified Flow math & decoupled sigma sampling
    rf = RectifiedFlowSchedule(shift=5.0, decoupled_time_prob=0.5)
    g = torch.Generator().manual_seed(123)
    sv_ind, sa_ind = rf.sample_decoupled_sigmas(32, decoupled_prob=1.0, generator=g)
    assert not torch.allclose(sv_ind, sa_ind)
    sv_eq, sa_eq = rf.sample_decoupled_sigmas(32, decoupled_prob=0.0, generator=g)
    assert torch.equal(sv_eq, sa_eq)

    x0 = torch.randn(4, 16)
    eps = torch.randn(4, 16)
    sigma = torch.tensor([0.2, 0.4, 0.6, 0.8])
    x_t, v_target = rf.interpolate(x0, eps, sigma)
    assert torch.allclose(v_target, eps - x0)
    assert torch.allclose(rf.predict_x0(x_t, v_target, sigma), x0, atol=1e-5)
    assert torch.allclose(rf.predict_eps(x_t, v_target, sigma), eps, atol=1e-5)

    hist_video = torch.randn(2, 2, 5, 3, 224, 320).clamp(-1.0, 1.0)
    fut_video = torch.randn(2, 2, 4, 3, 224, 320).clamp(-1.0, 1.0)
    state = torch.randn(2, 32)
    actions = torch.randn(2, 48, 32)

    # 2. Stage 1 video-only flow matching (lambda_action=0 / video_only=True)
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

    # 3. ZERO committed RTC prefix loss leakage proof!
    # Perturbing ground-truth actions[:, :d] while keeping committed_action_prefix fixed MUST NOT change loss_action.
    model.eval()
    prefix = actions[:, :4, :].clone()
    actions_perturbed_prefix = actions.clone()
    actions_perturbed_prefix[:, :4, :] += 1000.0  # huge perturbation inside committed prefix [0..3]

    sig_v = torch.tensor([0.5, 0.5])
    sig_a = torch.tensor([0.4, 0.4])
    torch.manual_seed(999)
    out_a = model(
        history_video=hist_video,
        future_video=fut_video,
        instructions=["fold towel", "place cup"],
        state=state,
        actions=actions,
        embodiment_tag=EmbodimentTag.YAM,
        committed_action_prefix=prefix,
        inject_rtc_noise=False,
        prefix_already_noised=True,
        tau_video=sig_v,
        tau_action=sig_a,
    )
    torch.manual_seed(999)
    out_b = model(
        history_video=hist_video,
        future_video=fut_video,
        instructions=["fold towel", "place cup"],
        state=state,
        actions=actions_perturbed_prefix,
        embodiment_tag=EmbodimentTag.YAM,
        committed_action_prefix=prefix,
        inject_rtc_noise=False,
        prefix_already_noised=True,
        tau_video=sig_v,
        tau_action=sig_a,
    )
    assert float(out_a["loss_action"].item()) > 0.0
    assert torch.allclose(out_a["loss_action"], out_b["loss_action"], atol=1e-6), (
        f"Committed RTC prefix leaked into action loss! {out_a['loss_action'].item()} vs {out_b['loss_action'].item()}"
    )

    # 4. Verify all solver schedules: 4v4a, 2v4a, 2v2a, 1v2a, unipc, and CFG
    for sched, exp_tel in [
        ("4v4a", {"joint_passes": 4, "cached_passes": 0}),
        ("2v4a", {"joint_passes": 2, "cached_passes": 2}),
        ("2v2a", {"joint_passes": 2, "cached_passes": 0}),
        ("1v2a", {"joint_passes": 1, "cached_passes": 1}),
    ]:
        res = model.sample_actions_and_video(
            history_video=hist_video[:1],
            state=state[:1],
            embodiment_tag=EmbodimentTag.YAM,
            solver_schedule=sched,
            committed_action_prefix=prefix[:1],
            decode_video=False,
        )
        assert res["telemetry"] == exp_tel
        assert res["predicted_video"] is None
        assert res["actions"].shape == (1, 48, 32)
        assert torch.allclose(res["actions"][:, :4, :], prefix[:1], atol=1e-6)

    res_unipc = model.sample_actions_and_video(
        history_video=hist_video[:1],
        state=state[:1],
        embodiment_tag=EmbodimentTag.YAM,
        solver_schedule="unipc",
        num_inference_steps=4,
        guidance_scale=3.0,
        decode_video=True,
    )
    assert res_unipc["actions"].shape == (1, 48, 32)
    assert res_unipc["predicted_video"] is not None


def test_flow_unipc_multistep_scheduler_linear_ode_exact_recovery():
    """Verify standalone pure-PyTorch FlowUniPCMultistepScheduler recovers exact x0 (< 1e-4) on straight-line flow."""
    torch.manual_seed(42)
    scheduler = FlowUniPCMultistepScheduler(num_train_timesteps=1000, solver_order=2, shift=5.0)
    scheduler.set_timesteps(num_inference_steps=10)

    x0_true = torch.randn(2, 4, 8, 8)
    x1_noise = torch.randn(2, 4, 8, 8)
    v_const = x1_noise - x0_true  # Exact straight-line Rectified Flow velocity: x(s) = (1-s)*x0 + s*x1

    # Start at the scheduler's initial sigma_0
    s0 = float(scheduler.sigmas[0].item())
    sample = (1.0 - s0) * x0_true + s0 * x1_noise

    for t in scheduler.timesteps:
        sample = scheduler.step(v_const, t, sample, return_dict=True).prev_sample

    max_err = (sample - x0_true).abs().max().item()
    assert max_err < 1e-4, f"FlowUniPC failed linear ODE recovery: max_err={max_err}"


def test_rank32_lora_injection_merge_reapply_and_cosmos_default_mode():
    """Verify Rank-32 LoRA (all_linear & cosmos_default), freezing, exact merge (< 1e-5), and clean re-apply."""
    torch.manual_seed(21)
    cfg = GR00T2Config.debug(variant="turbo")
    model = GR00T2TurboModel(config=cfg)

    # First test cosmos_default target mode (attention + MLP projections)
    apply_lora_to_dit(model, rank=16, alpha=16.0, target_mode="cosmos_default")
    assert model.lora_applied and not model.lora_merged
    cosmos_default_count = model.num_lora_layers
    assert cosmos_default_count > 0
    merge_lora_weights(model, unwrap_linear=True)
    assert model.lora_merged

    # Re-apply with all_linear target mode (must reset lora_merged=False cleanly!)
    apply_lora_to_dit(model, rank=32, alpha=32.0, target_mode="all_linear")
    assert model.lora_applied and not model.lora_merged
    assert model.num_lora_layers >= cosmos_default_count

    trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert len(trainable_names) > 0
    assert all("lora_A" in n or "lora_B" in n for n in trainable_names)

    # Perturb lora_B so LoRA adapter has non-zero effect
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(mean=0.0, std=0.05)

    model.eval()
    hist_video = torch.randn(1, 2, 5, 3, 224, 320).clamp(-1.0, 1.0)
    state = torch.randn(1, 32)
    # Wan 2.2 Turbo has 48 latent channels and 14x20 spatial latents
    init_v = torch.randn(1, 2, 1, 48, 14, 20)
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
    assert not any(isinstance(m, LoRALinear) for m in model.dit.modules())

    out_after_merge = model.sample_actions_and_video(
        history_video=hist_video,
        state=state,
        embodiment_tag=EmbodimentTag.YAM,
        solver_schedule="1v2a",
        initial_video_noise=init_v,
        initial_action_noise=init_a,
    )

    assert torch.allclose(out_before_merge["actions"], out_after_merge["actions"], atol=1e-5)
    assert torch.allclose(out_before_merge["video_latents"], out_after_merge["video_latents"], atol=1e-5)


def test_action_chunk_conditioned_dit_and_rolling_kv_cache():
    """Verify Cosmos-Predict2.5 ActionChunkConditionedDiT and AttentionOpWithKVCache + VideoSeqPos."""
    torch.manual_seed(23)
    cfg = GR00T2Config.debug(variant="standard")
    ac_dit = ActionChunkConditionedDiT(config=cfg, action_dim=8, temporal_compression_ratio=4)
    ac_dit.eval()

    x_lat = torch.randn(1, 16, 3, 8, 8)
    cond_mask = torch.zeros(1, 1, 3, 8, 8)
    cond_mask[:, :, :1] = 1.0  # first latent frame is context
    actions = torch.randn(1, 8, 8)  # 2 future latent frames * 4 actions/frame = 8 actions
    t_b = torch.tensor([[0.0, 500.0, 500.0]])
    ctx = torch.randn(1, 6, cfg.crossattn_proj_in_channels)

    v1 = ac_dit(
        x_B_C_T_H_W=x_lat,
        timesteps_B_T=t_b,
        crossattn_emb=ctx,
        action=actions,
        condition_video_input_mask_B_C_T_H_W=cond_mask,
    )
    assert v1.shape == x_lat.shape

    # Reversing action order within chunk MUST change output (no order-destroying pooling!)
    actions_rev = torch.flip(actions, dims=[1])
    v2 = ac_dit(
        x_B_C_T_H_W=x_lat,
        timesteps_B_T=t_b,
        crossattn_emb=ctx,
        action=actions_rev,
        condition_video_input_mask_B_C_T_H_W=cond_mask,
    )
    assert not torch.allclose(v1, v2, atol=1e-5)

    # Verify AttentionOpWithKVCache + VideoSeqPos
    seq_pos = VideoSeqPos(T=3, H=4, W=4)
    assert seq_pos.size() == 48 and seq_pos.frame(1).size() == 16
    assert (seq_pos.frame(2).pos_t == 2).all()

    def _simple_attn(q, k, v):
        scores = torch.matmul(q, k.transpose(-2, -1)) / (q.shape[-1] ** 0.5)
        return torch.matmul(torch.softmax(scores, dim=-1), v)

    kv_op = AttentionOpWithKVCache(_simple_attn, max_cache_size=4)
    q0, k0, v0 = torch.randn(1, 4, 8), torch.randn(1, 4, 8), torch.randn(1, 4, 8)
    q1, k1, v1_t = torch.randn(1, 4, 8), torch.randn(1, 4, 8), torch.randn(1, 4, 8)
    kv_op(q0, k0, v0, kv_cache_cfg=KVCacheConfig(run_with_kv=False, store_kv=True, current_idx=0))
    out_cached = kv_op(q1, k1, v1_t, kv_cache_cfg=KVCacheConfig(run_with_kv=True, store_kv=True, current_idx=1))
    out_ref = _simple_attn(q1, torch.cat([k0, k1], dim=1), torch.cat([v0, v1_t], dim=1))
    assert torch.allclose(out_cached, out_ref, atol=1e-6)
