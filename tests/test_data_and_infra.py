"""Comprehensive unit tests for GR00T 2 Data Engine, LanceDS Loader, and 3-Stage Infrastructure."""

from __future__ import annotations

import torch

from groot2.configs.model_config import EmbodimentTag, GR00T2Config
from groot2.data import (
    AutoVisualGuidanceLabeler,
    FloraCaptioner,
    FloraDataEngine,
    FloraRewarder,
    FloraTempSeg,
    HAND_21_BONE_PAIRS,
    Human1MQuantitativeFilter,
    MultiViewVideoSlicer,
    NoisyPrefixRTCInjector,
    SteeringMarker,
    VisualGuidanceOverlay,
)
from groot2.infrastructure import (
    ConsumerDrivenIngestionPipeline,
    DeterministicShardMixer,
    GR00T2ThreeStageTrainer,
    LanceDSColumnarStore,
    LossProportionalWindowSampler,
    OfflineWindowQCView,
    RawEpisodeUpload,
    StorageAdmissionController,
    TrainerConfig,
    VariableLengthSequencePacker,
)
from groot2.models.wam import GR00T2WorldActionModel


def test_multiview_video_slicer_and_visual_guidance_overlays():
    """Verify 5-frame history + 16-frame future slicing and Magenta/Cyan disc/cross overlays."""
    slicer = MultiViewVideoSlicer(t_hist=5, t_future=16, target_height=224, target_width=320)
    raw_video = torch.randint(0, 256, (2, 3, 60, 3, 120, 160), dtype=torch.uint8)
    hist, fut = slicer(raw_video, t0_idx=30, source_fps=30.0)

    assert hist.shape == (2, 3, 5, 3, 224, 320)
    assert fut.shape == (2, 3, 16, 3, 224, 320)
    assert float(hist.min().item()) >= -1.0 - 1e-5
    assert float(hist.max().item()) <= 1.0 + 1e-5

    # VisualGuidanceOverlay: left=Magenta(255,0,255), right=Cyan(0,255,255), grasp=disc, release=cross
    overlay = VisualGuidanceOverlay(disc_radius=6, cross_half_size=7, cross_thickness=2)
    blank_255 = torch.zeros((3, 224, 320), dtype=torch.uint8)
    m_left_grasp = SteeringMarker(u=80.0, v=100.0, action_type="grasp", arm="left")
    m_right_rel = SteeringMarker(u=200.0, v=120.0, action_type="release", arm="right")
    rendered = overlay(blank_255, [m_left_grasp, m_right_rel])
    # Center of left grasp disc is Magenta (255, 0, 255)
    assert tuple(int(x) for x in rendered[:, 100, 80]) == (255, 0, 255)
    # Center of right release cross is Cyan (0, 255, 255)
    assert tuple(int(x) for x in rendered[:, 120, 200]) == (0, 255, 255)

    # AutoVisualGuidanceLabeler automatic transition detection & 3D->2D projection
    labeler = AutoVisualGuidanceLabeler(contact_force_threshold_n=0.1)
    T = 10
    ee_poses = {
        "left": torch.tensor([[0.0, 0.0, 0.5]] * T, dtype=torch.float32),
        "right": torch.tensor([[0.1, 0.0, 0.5]] * T, dtype=torch.float32),
    }
    forces = {
        "left": torch.tensor([[0.0, 0.0, 0.0]] * 4 + [[0.0, 0.0, 0.5]] * 6, dtype=torch.float32),
        "right": torch.tensor([[0.0, 0.0, 0.4]] * 5 + [[0.0, 0.0, 0.0]] * 5, dtype=torch.float32),
    }
    K = torch.tensor([[200.0, 0.0, 160.0], [0.0, 200.0, 112.0], [0.0, 0.0, 1.0]])
    T_cam_base = torch.eye(4)
    overlaid_hist, auto_markers = labeler(
        video_hist=hist[:1],
        ee_poses_base=ee_poses,
        K=K,
        T_cam_base=T_cam_base,
        contact_forces=forces,
        camera_names=["top", "left_wrist", "right_wrist"],
        embodiment="YAM",
    )
    assert overlaid_hist.shape == (1, 3, 5, 3, 224, 320)
    assert len(auto_markers) == 2
    assert {m.action_type for m in auto_markers} == {"grasp", "release"}


def test_noisy_prefix_rtc_injector():
    """Verify NoisyPrefixRTCInjector injects sigma=0.1 Gaussian noise in train and clean in eval."""
    injector = NoisyPrefixRTCInjector(default_prefix_len=4, noise_std=0.1)
    actions = torch.ones(2, 16, 8)

    injector.train(True)
    noisy_pref, mask = injector.extract_committed_prefix(actions, prefix_len=4)
    assert noisy_pref.shape == (2, 4, 8)
    assert mask.shape == (2, 16)
    assert int(mask[0].sum().item()) == 4
    assert not torch.allclose(noisy_pref, actions[:, :4, :])

    injector.eval()
    clean_pref = injector(actions, prefix_len=8)
    assert clean_pref.shape == (2, 8, 8)
    assert torch.allclose(clean_pref, actions[:, :8, :])


def test_human1m_quantitative_filter_table8():
    """Verify Human-1M 5-criterion quantitative filter over 72-frame windows (Table 8)."""
    assert len(HAND_21_BONE_PAIRS) == 20
    qc_filter = Human1MQuantitativeFilter(stride=12)
    T = 84  # yields 2 windows of length 72 with stride 12

    head_rot = torch.eye(3).unsqueeze(0).repeat(T, 1, 1)
    head_pos = torch.zeros(T, 3)

    # Build a rigid 21-keypoint hand skeleton in front of camera (z = 0.5m)
    base_hand = torch.zeros(21, 3)
    for idx in range(21):
        base_hand[idx] = torch.tensor([(idx % 5) * 0.01 - 0.02, (idx // 5) * 0.01 - 0.02, 0.5])
    left_hand = base_hand.unsqueeze(0).repeat(T, 1, 1)
    right_hand = base_hand.unsqueeze(0).repeat(T, 1, 1)

    res_pass = qc_filter.evaluate_trajectory(
        head_rotations=head_rot,
        head_positions=head_pos,
        left_hand_keypoints_3d=left_hand,
        right_hand_keypoints_3d=right_hand,
    )
    assert bool(res_pass.pass_mask.all().item())

    # Inject excessive wrist speed (> 1.0 m/s) and bone length jitter (> 0.05 MAD)
    bad_left = left_hand.clone()
    bad_left[10:40] *= 2.5
    res_fail = qc_filter.evaluate_trajectory(
        head_rotations=head_rot,
        head_positions=head_pos,
        left_hand_keypoints_3d=bad_left,
        right_hand_keypoints_3d=right_hand,
    )
    assert not bool(res_fail.pass_mask.all().item())


def test_flora_vlm_data_engine():
    """Verify FloraTempSeg, FloraCaptioner, FloraRewarder (outcome/dense/rubric), and FloraDataEngine."""
    temp_seg = FloraTempSeg(window_duration_sec=10.0, stride_duration_sec=5.0, sample_fps=4.0)
    video = torch.rand(3, 60, 3, 64, 80)
    segments = temp_seg.segment_video(video, source_fps=4.0)
    assert len(segments) >= 1
    assert segments[0].end_sec > segments[0].start_sec

    captioner = FloraCaptioner()
    grid = captioner.build_multiview_grid(video[:, :4], camera_names=["top", "left_wrist", "right_wrist"])
    assert grid.dim() == 4
    instr = captioner.generate_instruction(video[:, :4], metadata={"object": "mug", "arm": "left"})
    assert isinstance(instr, str) and len(instr) > 5

    rewarder = FloraRewarder()
    r_out = rewarder.evaluate(mode="outcome", num_frames=20)
    r_dense = rewarder.evaluate(mode="dense", num_frames=20)
    r_rubric = rewarder.evaluate(mode="rubric", num_frames=20)
    assert r_out["reward"] in (0.0, 1.0)
    # Dense progress scores must be monotonically non-decreasing in [0, 1]
    scores = r_dense["progress_scores"]
    assert scores.shape == (20,)
    assert bool((scores[1:] >= scores[:-1] - 1e-6).all().item())
    assert "aggregate_reward" in r_rubric


def test_lanceds_store_shard_mixer_sequence_packer_and_ingestion():
    """Verify LanceDS store, OfflineWindowQCView, DeterministicShardMixer, 32k SequencePacker, and Ingestion."""
    store = LanceDSColumnarStore()
    for ep_i in range(3):
        store.add_episode(
            embodiment="YAM",
            instruction=f"Task {ep_i}",
            video=torch.randn(3, 20, 3, 28, 40),
            state=torch.randn(20, 32),
            action=torch.randn(20, 32),
        )
    snap = store.create_snapshot(tag="v1")
    assert snap.num_episodes == 3

    qc_view = OfflineWindowQCView(store, window_length=8, stride=4)
    assert len(qc_view) > 0
    sample_win = qc_view[0]
    assert sample_win["action"].shape == (8, 32)

    # DeterministicShardMixer exact checkpoint resumption
    mixer = DeterministicShardMixer({"yam": qc_view, "human_1m": qc_view}, weights={"yam": 0.7, "human_1m": 0.3})
    b_step5 = mixer.sample_batch(batch_size=4, step=5)
    state_dict = mixer.state_dict()
    b_step5_again = mixer.sample_batch(batch_size=4, step=5)
    assert [x["source_item_idx"] for x in b_step5] == [x["source_item_idx"] for x in b_step5_again]
    mixer.load_state_dict(state_dict)

    # VariableLengthSequencePacker up to 32768 tokens + block-diagonal mask
    packer = VariableLengthSequencePacker(max_tokens=32768)
    seqs = [torch.randn(120, 64), torch.randn(200, 64), torch.randn(80, 64)]
    packed_bins = packer.pack_sequences(seqs)
    assert len(packed_bins) == 1
    assert packed_bins[0].num_packed_tokens == 400
    mask = packed_bins[0].build_block_diagonal_mask()
    assert mask.shape == (400, 400)
    assert bool(mask[0, 119].item()) and not bool(mask[0, 120].item())

    # StorageAdmissionController HWM/LWM hysteresis + ConsumerDrivenIngestionPipeline
    controller = StorageAdmissionController(high_watermark=2, low_watermark=1)
    pipeline = ConsumerDrivenIngestionPipeline(store=store, admission_controller=controller, max_workers=1)
    assert pipeline.submit_upload(RawEpisodeUpload(upload_id="u1", video=torch.rand(1, 8, 3, 64, 80)))
    assert pipeline.submit_upload(RawEpisodeUpload(upload_id="u2", video=torch.rand(1, 8, 3, 64, 80)))
    # Now at HWM=2 -> throttled!
    assert controller.is_throttled
    assert not pipeline.submit_upload(RawEpisodeUpload(upload_id="u3", video=torch.rand(1, 8, 3, 64, 80)))
    res = pipeline.process_pending()
    assert res["promoted"] == 2
    assert not controller.is_throttled


def test_three_stage_trainer_and_loss_proportional_window_sampler(tmp_path):
    """Verify Stage 1 -> Stage 2 -> Stage 3 -> LoRA trainer and 100-window loss-proportional sampler."""
    cfg = GR00T2Config.debug(variant="turbo")
    model = GR00T2WorldActionModel(cfg)
    trainer = GR00T2ThreeStageTrainer(model, TrainerConfig.for_stage("stage1"))

    batch = {
        "history_video": torch.randn(2, 3, 5, 3, 224, 320),
        "future_video": torch.randn(2, 3, 4, 3, 224, 320),
        "instructions": ["pick object", "place object"],
        "state": torch.randn(2, 32),
        "actions": torch.randn(2, 48, 32),
        "embodiment_tag": EmbodimentTag.YAM,
    }

    m1 = trainer.train_step(batch, stage="stage1")
    assert m1["stage"] == "stage1" and m1["loss_action"] == 0.0

    m2 = trainer.train_step(batch, stage="stage2")
    assert m2["stage"] == "stage2" and m2["loss_action"] > 0.0

    m3 = trainer.train_step(batch, stage="stage3")
    assert m3["stage"] == "stage3" and m3["rtc_anneal_factor"] > 0.0

    # Loss-proportional window sampling across 100 windows
    sampler = LossProportionalWindowSampler(num_windows_per_episode=100, uniform_floor=0.10)
    fake_losses = torch.linspace(0.1, 2.0, steps=100)
    sampled = sampler.sample_windows(fake_losses, num_samples=16)
    assert sampled["sampling_probs"].shape == (100,)
    assert sampled["sampled_window_starts"].shape == (16,)

    # LoRA stage + checkpoint save/load + merge
    m_lora = trainer.train_step(batch, stage="lora")
    assert m_lora["stage"] == "lora"
    ckpt_file = tmp_path / "groot2_ckpt.pt"
    trainer.save_checkpoint(ckpt_file)
    trainer.load_checkpoint(ckpt_file)
    trainer.merge_lora()
    assert model.lora_merged
