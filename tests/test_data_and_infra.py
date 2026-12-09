"""Comprehensive unit tests for GR00T 2 Data Engine, LanceDS Loader, and 3-Stage Infrastructure."""

from __future__ import annotations

import math
from pathlib import Path
from typing import List

import numpy as np
import pytest
import torch

from groot2.configs.model_config import EmbodimentTag, GR00T2Config
from groot2.data import (
    HAND_21_BONE_PAIRS,
    AutoVisualGuidanceLabeler,
    CodecAugmentation,
    FloraCaptioner,
    FloraDataEngine,
    FloraRewarder,
    FloraTempSeg,
    GR00T2VideoAugmentationPipeline,
    Human1MFilterConfig,
    Human1MQuantitativeFilter,
    HumanDataStudioV132Validator,
    MultiViewVideoSlicer,
    NoisyPrefixRTCInjector,
    SpatialCropResizeAugmentation,
    SteeringMarker,
    TemporalSegment,
    VisualGuidanceOverlay,
    select_l1_medoid,
)
from groot2.infrastructure import (
    ConsumerDrivenIngestionPipeline,
    DeterministicShardMixer,
    DualBoundaryCheckpointManager,
    GR00T2ThreeStageTrainer,
    LanceDSColumnarStore,
    LossProportionalWindowSampler,
    OfflineWindowQCView,
    RawEpisodeUpload,
    StorageAdmissionController,
    TrainerConfig,
    VariableLengthSequencePacker,
)
from groot2.infrastructure.lanceds_loader import HAS_LANCE
from groot2.models.encoders import SequenceLayout
from groot2.models.wam import GR00T2WorldActionModel, LoRALinear


def test_multiview_video_slicer_no_double_norm_augmentations_and_frustum_filtering():
    """Verify no double-normalization on bright [-1,1] frames, shared affine scale, augmentations, and strict FOV filtering."""
    # 1. Bright [-1, 1] frames (all positive values in [0.2, 0.8]) must NEVER be double-normalized!
    bright_signed = torch.full((1, 1, 10, 3, 32, 32), 0.5, dtype=torch.float32)
    norm_explicit = MultiViewVideoSlicer.normalize_to_minus_one_one(bright_signed, input_range="signed")
    assert torch.allclose(norm_explicit, bright_signed, atol=1e-6), (
        f"Bright [-1,1] frame was double-normalized to {norm_explicit.mean().item()}"
    )

    # 2. Shared joint episode affine scale across hist (negative values) & future (all positive values)
    joint_signed = torch.empty((1, 2, 50, 3, 64, 80), dtype=torch.float32)
    joint_signed[:, :, :21] = -0.5  # history [0..20] has negative values -> signed
    joint_signed[:, :, 21:] = 0.6   # future [23..44] is strictly positive -> would become 0.2 if inferred separately!
    slicer = MultiViewVideoSlicer(t_hist=5, t_future=8, target_height=64, target_width=80, input_range="auto")
    hist_s, fut_s = slicer(joint_signed, t0_idx=20, source_fps=30.0)
    assert torch.allclose(hist_s, torch.full_like(hist_s, -0.5), atol=1e-5)
    assert torch.allclose(fut_s, torch.full_like(fut_s, 0.6), atol=1e-5), (
        f"Future frames suffered range mismatch! Expected 0.6, got {fut_s.mean().item()}"
    )

    # 3. Standard uint8 slicing + App. K.4.3 SpatialCropResize + CodecAugmentation
    slicer_std = MultiViewVideoSlicer(t_hist=5, t_future=16, target_height=224, target_width=320)
    raw_video = torch.randint(0, 256, (2, 3, 60, 3, 120, 160), dtype=torch.uint8)
    hist, fut = slicer_std(raw_video, t0_idx=30, source_fps=30.0)
    assert hist.shape == (2, 3, 5, 3, 224, 320)
    assert fut.shape == (2, 3, 16, 3, 224, 320)
    assert float(hist.min().item()) >= -1.0 - 1e-5 and float(hist.max().item()) <= 1.0 + 1e-5

    crop_aug = SpatialCropResizeAugmentation(crop_fraction=0.95, target_height=224, target_width=320)
    crop_aug.train(True)
    cropped = crop_aug(hist[:1])
    assert cropped.shape == (1, 3, 5, 3, 224, 320)

    codec_aug = CodecAugmentation(codec="jpeg", p=1.0, input_range="signed")
    codec_aug.train(True)
    codec_out = codec_aug(hist[:1, :1, :2], force=True)
    assert codec_out.shape == (1, 1, 2, 3, 224, 320)
    assert float(codec_out.min().item()) >= -1.0 - 1e-5 and float(codec_out.max().item()) <= 1.0 + 1e-5

    aug_pipe = GR00T2VideoAugmentationPipeline(crop_fraction=0.95, target_height=64, target_width=80, codec="jpeg", codec_prob=1.0)
    aug_pipe.train(True)
    aug_out = aug_pipe(hist[:1, :1, :2])
    assert aug_out.shape == (1, 1, 2, 3, 64, 80)

    # 4. VisualGuidanceOverlay: Magenta (255,0,255) left disc, Cyan (0,255,255) right cross, draw_marker HWC numpy
    overlay = VisualGuidanceOverlay(disc_radius=6, cross_half_size=7, cross_thickness=2)
    blank_255 = torch.zeros((3, 224, 320), dtype=torch.uint8)
    m_left_grasp = SteeringMarker(u=80.0, v=100.0, action_type="grasp", arm="left")
    m_right_rel = SteeringMarker(u=200.0, v=120.0, action_type="release", arm="right")
    rendered = overlay(blank_255, [m_left_grasp, m_right_rel])
    assert tuple(int(x) for x in rendered[:, 100, 80]) == (255, 0, 255)
    assert tuple(int(x) for x in rendered[:, 120, 200]) == (0, 255, 255)

    hwc_np = np.zeros((224, 320, 3), dtype=np.uint8)
    hwc_out = overlay.draw_marker(hwc_np, uv=(50.0, 60.0), arm="left", action_type="grasp")
    assert isinstance(hwc_out, np.ndarray) and tuple(int(x) for x in hwc_out[60, 50]) == (255, 0, 255)

    # 5. Strict FOV frustum filtering in AutoVisualGuidanceLabeler (out-of-FOV markers MUST be dropped, NOT clamped!)
    labeler = AutoVisualGuidanceLabeler(contact_force_threshold_n=0.1)
    T = 10
    K = torch.tensor([[200.0, 0.0, 160.0], [0.0, 200.0, 112.0], [0.0, 0.0, 1.0]])
    T_cam_base = torch.eye(4)
    ee_poses_fov = {
        "left": torch.tensor([[0.0, 0.0, 0.5]] * T, dtype=torch.float32),        # u=160, v=112 -> IN FOV
        "right": torch.tensor([[5.0, 0.0, 0.5]] * T, dtype=torch.float32),       # u=2160 >> 319 -> OUT OF FOV!
    }
    forces = {
        "left": torch.tensor([[0.0, 0.0, 0.0]] * 4 + [[0.0, 0.0, 0.5]] * 6, dtype=torch.float32),
        "right": torch.tensor([[0.0, 0.0, 0.4]] * 5 + [[0.0, 0.0, 0.0]] * 5, dtype=torch.float32),
    }
    markers_fov = labeler.extract_markers(
        ee_poses_base=ee_poses_fov, K=K, T_cam_base=T_cam_base, contact_forces=forces, image_size=(224, 320)
    )
    assert len(markers_fov) == 1 and markers_fov[0].arm == "left", (
        f"Out-of-FOV marker was clamped instead of dropped! markers={markers_fov}"
    )

    # Behind-camera point (z < 0) also dropped
    ee_behind = {"left": torch.tensor([[0.0, 0.0, -0.5]] * T, dtype=torch.float32)}
    assert len(labeler.extract_markers(ee_behind, K=K, T_cam_base=T_cam_base, contact_forces={"left": forces["left"]})) == 0


def test_noisy_prefix_rtc_injector_loss_mask_and_annealing():
    """Verify NoisyPrefixRTCInjector sigma=0.1 noise, active annealing, and committed-prefix loss mask."""
    torch.manual_seed(0)
    injector = NoisyPrefixRTCInjector(
        default_prefix_len=4, noise_std=0.1, anneal_steps=100, enable_annealing=True, anneal_mode="noise_std"
    )
    assert injector.compute_effective_noise_std(step=0) == pytest.approx(0.001, rel=1e-3)
    assert injector.compute_effective_noise_std(step=49) == pytest.approx(0.05, rel=1e-3)
    assert injector.compute_effective_noise_std(step=99) == pytest.approx(0.10, rel=1e-3)

    injector_const = NoisyPrefixRTCInjector(default_prefix_len=4, noise_std=0.1, enable_annealing=False)
    actions = torch.zeros(64, 16, 16)
    injector_const.train(True)
    noisy_pref, prefix_mask = injector_const.extract_committed_prefix(actions, prefix_len=4)
    assert noisy_pref.shape == (64, 4, 16)
    assert prefix_mask[:, :4].all() and (~prefix_mask[:, 4:]).all()
    emp_std = float(noisy_pref.std().item())
    assert 0.085 < emp_std < 0.115, f"Expected empirical RTC noise std ~0.10, got {emp_std}"

    loss_mask = NoisyPrefixRTCInjector.build_action_loss_mask(tuple(actions.shape), prefix_len=4)
    assert float(loss_mask[:, :4, :].sum().item()) == 0.0
    assert float(loss_mask[:, 4:, :].min().item()) == 1.0

    injector_const.eval()
    clean_pref = injector_const(actions, prefix_len=8)
    assert torch.equal(clean_pref, actions[:, :8, :])


def test_human1m_21kp_fov_world_frame_transform_and_studio_v132_validator():
    """Verify Human-1M 21-keypoint FOV check, world-to-cam transform, fisheye, and Table 9 Studio Validator."""
    assert len(HAND_21_BONE_PAIRS) == 20
    qc_filter = Human1MQuantitativeFilter(stride=12)
    T = 84

    head_rot = torch.eye(3).unsqueeze(0).repeat(T, 1, 1)
    head_pos = torch.zeros(T, 3)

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

    # Half-clipped hand: centroid still inside FOV, but fingertips (kps 17..20) stick outside image edge!
    clipped_left = left_hand.clone()
    clipped_left[:, 17:, 0] = 2.5  # way beyond right image edge while centroid remains in-frame
    vis_clipped = qc_filter.check_hands_in_fov(clipped_left, right_hand)
    assert not bool(vis_clipped.any().item()), "21-keypoint FOV check failed to reject half-clipped hand!"

    # World-frame keypoints transform: rotate head 180 deg around Y (looking toward -Z) with hands at z = -0.5 in world!
    rot_y_180 = torch.tensor([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]).unsqueeze(0).repeat(T, 1, 1)
    left_world = left_hand.clone()
    left_world[..., 2] = -0.5
    right_world = right_hand.clone()
    right_world[..., 2] = -0.5
    res_world = qc_filter.evaluate_trajectory(
        head_rotations=rot_y_180,
        head_positions=head_pos,
        left_hand_keypoints_3d=left_world,
        right_hand_keypoints_3d=right_world,
        keypoints_frame="world",
    )
    res_cam_wrong = qc_filter.evaluate_trajectory(
        head_rotations=rot_y_180,
        head_positions=head_pos,
        left_hand_keypoints_3d=left_world,
        right_hand_keypoints_3d=right_world,
        keypoints_frame="camera",
    )
    assert bool(res_world.hands_fov_pass.all().item()), "World-frame hands in front of rotated head should pass!"
    assert not bool(res_cam_wrong.hands_fov_pass.any().item()), "Negative-Z camera-frame hands should fail!"

    # Kannala-Brandt fisheye camera check
    kb_vis = qc_filter.check_hands_in_fov(
        left_hand, right_hand, camera_model="fisheye", dist_coeffs=(-0.02, 0.005, -0.001, 0.0)
    )
    assert bool(kb_vis.all().item())

    # Table 9: HumanDataStudioV132Validator
    validator = HumanDataStudioV132Validator()
    # Smooth moderate-pace trajectory: 0.10 m/s (neither idle <0.03 nor fast >=0.40) with zero accel jitter
    t_steps = torch.arange(T, dtype=torch.float32) / 30.0
    moving_left = left_hand.clone()
    moving_right = right_hand.clone()
    moving_left[:, :, 0] += 0.10 * t_steps.view(T, 1) - 0.14
    moving_right[:, :, 0] += 0.10 * t_steps.view(T, 1) - 0.14

    studio_ok = validator.evaluate_episode(
        head_rotations=head_rot,
        head_positions=head_pos,
        left_hand_keypoints_3d=moving_left,
        right_hand_keypoints_3d=moving_right,
        calibration_block_scale_ratio=1.0,
        hand_alignment_iou=0.75,
    )
    assert studio_ok.passed, f"Clean studio episode failed Table 9 validator: {studio_ok.metrics}"

    # Reject bad block scale (1.5x > 1.2x), low hand IoU (0.3 <= 0.5), and static idle episode (>60% <0.03 m/s)
    studio_bad = validator.evaluate_episode(
        head_rotations=head_rot,
        head_positions=head_pos,
        left_hand_keypoints_3d=left_hand,
        right_hand_keypoints_3d=right_hand,
        calibration_block_scale_ratio=1.5,
        hand_alignment_iou=0.3,
    )
    assert not studio_bad.passed
    assert not studio_bad.wrist_idle_fraction_pass
    assert not studio_bad.block_scale_pass
    assert not studio_bad.hand_iou_pass


def test_flora_vlm_label_preservation_honest_captioning_and_rewarder_invariants():
    """Verify FloraTempSeg preserves VLM labels/kinematics alignment, no fake RGB cup, no fake outcome=1, PAVA & L1 medoid."""
    video = torch.rand(3, 60, 3, 64, 80)

    # 1. FloraTempSeg MUST preserve VLM-predicted atomic_subtask labels, arm tracks, and stitch edge-continuations
    def _mock_vlm_seg(w_frames: torch.Tensor, w_start: float, w_end: float) -> List[TemporalSegment]:
        if w_start < 1.0:
            return [
                TemporalSegment(0.0, 8.0, "unzip_pouch_left", confidence=0.95, arm="left", continues_to_next=True),
                TemporalSegment(1.0, 6.0, "stabilize_pouch_right", confidence=0.9, arm="right"),
            ]
        return [
            TemporalSegment(5.0, 12.0, "unzip_pouch_left", confidence=0.92, arm="left", continues_from_prev=True),
        ]

    temp_seg_vlm = FloraTempSeg(window_duration_sec=10.0, stride_duration_sec=5.0, sample_fps=4.0, vlm_segmenter_fn=_mock_vlm_seg)
    stitched = temp_seg_vlm.segment_video(video, source_fps=4.0)
    labels = {s.atomic_subtask for s in stitched}
    assert "unzip_pouch_left" in labels and "stabilize_pouch_right" in labels, (
        f"VLM predicted labels were overwritten! Got {stitched}"
    )
    # Concurrent bimanual tracks preserved & left track stitched across [0.0, 12.0]
    left_segs = [s for s in stitched if s.arm == "left"]
    right_segs = [s for s in stitched if s.arm == "right"]
    assert len(left_segs) == 1 and left_segs[0].start_sec == pytest.approx(0.0) and left_segs[0].end_sec >= 11.5
    assert len(right_segs) == 1

    # Offline segmentation with mismatched kinematics_fps (30Hz kinematics vs 4Hz video)
    kin_30hz = torch.linspace(0.0, 1.0, 450).unsqueeze(-1).repeat(1, 3)  # 15 seconds @ 30 Hz
    temp_seg_off = FloraTempSeg(window_duration_sec=10.0, stride_duration_sec=5.0, sample_fps=4.0)
    off_segs = temp_seg_off.segment_video(video, source_fps=4.0, kinematics=kin_30hz, kinematics_fps=30.0)
    assert len(off_segs) >= 1 and off_segs[0].end_sec > off_segs[0].start_sec

    # 2. FloraCaptioner: offline fallback MUST NOT fabricate RGB-mean "red cup"/"green cup"/"blue cup"
    captioner = FloraCaptioner()
    pure_red_video = torch.zeros(3, 4, 3, 64, 80)
    pure_red_video[:, :, 0] = 1.0
    cap_no_meta = captioner.generate_instruction(pure_red_video, camera_names=["top", "left_wrist", "right_wrist"])
    assert "red cup" not in cap_no_meta.lower() and "blue cup" not in cap_no_meta.lower()

    # 3. FloraRewarder: NO fake linspace(0, 1) -> outcome=1 without evidence!
    rewarder = FloraRewarder()
    r_unverified = rewarder.evaluate(mode="outcome", num_frames=20)
    assert r_unverified["verified"] is False
    assert r_unverified["reward"] == 0 and r_unverified["success"] == 0, (
        f"FloraRewarder fabricated success=1 with zero evidence! {r_unverified}"
    )
    r_rubric_unv = rewarder.evaluate(mode="rubric", num_frames=20)
    assert r_rubric_unv["verified"] is False
    assert len(r_rubric_unv["unverified_criteria"]) == 5

    # Verified kinematic trajectory reaching goal -> outcome=1, verified=True
    obj_traj = torch.stack([torch.linspace(0.5, 0.0, 20), torch.zeros(20), torch.zeros(20)], dim=-1)
    goal = torch.tensor([0.0, 0.0, 0.0])
    r_verified = rewarder.evaluate(mode="outcome", num_frames=20, object_positions=obj_traj, goal_position=goal)
    assert r_verified["verified"] is True and r_verified["reward"] == 1

    # Exact PAVA isotonic monotonic projection test
    raw_nonmono = torch.tensor([0.2, 0.8, 0.4, 0.9, 0.7])
    iso = FloraRewarder.isotonic_monotonic_projection(raw_nonmono)
    # Exact PAVA solution: [0.2, 0.6, 0.6, 0.8, 0.8]
    assert torch.allclose(iso, torch.tensor([0.2, 0.6, 0.6, 0.8, 0.8]), atol=1e-5)

    # Exact L1-medoid outlier rejection test
    samples = [[0.8, 0.9, 0.8], [0.82, 0.88, 0.81], [0.0, 0.0, 0.0], [0.79, 0.91, 0.79]]
    med_idx = select_l1_medoid(samples)
    assert med_idx in (0, 1, 3) and med_idx != 2


def test_lanceds_native_lance_persistence_qc_only_stats_ffd_packing_and_ingestion(tmp_path: Path):
    """Verify native Lance 3-table persistence, QC-only stats, true FFD packing + DiT varlen, SO(3) shear rejection, & App. K.6 admission."""
    # 1. Disk-backed native Lance 3-table store + atomic snapshot + reload + range read
    store_root = tmp_path / "lanceds_store"
    store = LanceDSColumnarStore(root_dir=store_root, prefer_lance=True)
    if HAS_LANCE:
        assert store.backend_name == "lance"

    ep0_state = torch.randn(20, 32)
    ep0_action = torch.randn(20, 32)
    ep0_video = torch.randn(2, 20, 3, 16, 20)
    # Deliberately corrupt last 5 frames with huge 1e6 values and mark quality_mask=False!
    ep0_state[15:] = 1e6
    ep0_action[15:] = -1e6
    ep0_qmask = torch.ones(20, dtype=torch.bool)
    ep0_qmask[15:] = False

    store.add_episode(
        embodiment="YAM",
        instruction="Fold towel",
        video=ep0_video,
        state=ep0_state,
        action=ep0_action,
        quality_mask=ep0_qmask,
        state_groups={"left_ee": (0, 10), "right_ee": (10, 20), "joints": (20, 32)},
    )
    store.add_episode(
        embodiment="YAM",
        instruction="Short episode",
        video=torch.randn(2, 4, 3, 16, 20),
        state=torch.randn(4, 32),
        action=torch.randn(4, 32),
    )

    snap = store.create_snapshot(tag="v1")
    assert snap.num_episodes == 2
    assert (store_root / "snapshots" / snap.snapshot_id / "commit_manifest.json").exists()
    if HAS_LANCE:
        assert snap.metadata["backend"] == "lance"
        assert (store_root / "snapshots" / snap.snapshot_id / "step.lance").exists()
        assert (store_root / "snapshots" / snap.snapshot_id / "episode.lance").exists()
        assert (store_root / "snapshots" / snap.snapshot_id / "media.lance").exists()

    # Reload strictly from disk in a fresh store instance
    reloaded = LanceDSColumnarStore.load_snapshot(store_root, snapshot_id=snap.snapshot_id)
    assert len(reloaded) == 2
    ep0_disk = reloaded.get_episode(0)
    assert torch.allclose(ep0_disk["state"], ep0_state, atol=1e-5)
    assert torch.allclose(ep0_disk["video"], ep0_video, atol=1e-5)
    # Packed group order-independent lookup
    left_ee = LanceDSColumnarStore.extract_packed_group(ep0_disk["state"], ep0_disk["state_groups"], "left_ee")
    assert left_ee.shape == (20, 10) and torch.allclose(left_ee, ep0_state[:, :10], atol=1e-5)

    # Partial range read without video
    r_slice = reloaded.read_step_range(0, 3, 9, include_video=False)
    assert r_slice["video"] is None
    assert r_slice["state"].shape == (6, 32)
    assert torch.allclose(r_slice["state"], ep0_state[3:9], atol=1e-5)

    # 2. OfflineWindowQCView: stats MUST ignore quality_mask==False frames (no 1e6 contamination!)
    qc_skip = OfflineWindowQCView(reloaded, window_length=8, stride=4, short_episode_policy="skip")
    stats = qc_skip.get_normalization_stats("YAM")
    assert float(stats.state_mean.abs().max().item()) < 10.0, (
        f"QC-invalid 1e6 frames leaked into normalization stats! state_mean={stats.state_mean[:4]}"
    )
    assert float(stats.action_mean.abs().max().item()) < 10.0
    # Short 4-frame episode skipped in "skip" policy -> every window has exact length 8
    assert all(qc_skip[i]["action"].shape == (8, 32) for i in range(len(qc_skip)))

    qc_pad = OfflineWindowQCView(reloaded, window_length=8, stride=4, short_episode_policy="pad")
    assert len(qc_pad) > len(qc_skip)
    assert all(qc_pad[i]["action"].shape == (8, 32) for i in range(len(qc_pad)))

    # 3. True First-Fit Decreasing (FFD) packing + DiT varlen compatibility
    # Lengths [40, 40, 60, 60] with max_tokens=100: naive First-Fit creates 3 bins ([40,40], [60], [60]);
    # true FFD sorts descending [60, 60, 40, 40] -> 2 optimal bins ([60,40], [60,40])!
    packer = VariableLengthSequencePacker(max_tokens=100, sort_descending=True)
    seqs = [torch.randn(40, 128), torch.randn(40, 128), torch.randn(60, 128), torch.randn(60, 128)]
    amasks = [
        torch.cat([torch.zeros(30, dtype=torch.bool), torch.ones(10, dtype=torch.bool)]),
        torch.cat([torch.zeros(30, dtype=torch.bool), torch.ones(10, dtype=torch.bool)]),
        torch.cat([torch.zeros(45, dtype=torch.bool), torch.ones(15, dtype=torch.bool)]),
        torch.cat([torch.zeros(45, dtype=torch.bool), torch.ones(15, dtype=torch.bool)]),
    ]
    bins = packer.pack_sequences(seqs, action_masks=amasks)
    assert len(bins) == 2, f"True FFD should pack [40,40,60,60] into 2 bins of 100, got {len(bins)}"
    assert all(b.num_packed_tokens == 100 for b in bins)
    varlen_kw = bins[0].to_dit_varlen_kwargs()
    assert "cu_seqlens" in varlen_kw and "sample_ids" in varlen_kw
    # Verify varlen kwargs directly run inside GR00T2DiTBackbone!
    cfg = GR00T2Config.debug(variant="turbo")
    wam = GR00T2WorldActionModel(cfg)
    dit_out, _ = wam.dit(
        bins[0].packed_tokens,
        tau=0.5,
        h_text=torch.randn(1, 8, cfg.hidden_dim),
        layout=SequenceLayout(n_hist_video=100, n_future_video=0, n_state=0, n_action=0),
        cu_seqlens=varlen_kw["cu_seqlens"],
        sample_ids=varlen_kw["sample_ids"],
        is_action_mask=bins[0].is_action_mask,
    )
    assert dit_out.shape == (1, 100, cfg.hidden_dim)

    # 4. Strict SO(3) check: rejects shear matrix (det==1, non-orthogonal) AND reflection (det==-1)
    ok_eye, _ = ConsumerDrivenIngestionPipeline.is_valid_so3(torch.eye(3))
    assert ok_eye
    shear = torch.tensor([[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert abs(float(torch.linalg.det(shear).item()) - 1.0) < 1e-6
    ok_shear, reason_shear = ConsumerDrivenIngestionPipeline.is_valid_so3(shear)
    assert not ok_shear, f"Shear matrix with det=1 was falsely accepted as SO(3)! reason={reason_shear}"
    reflection = torch.diag(torch.tensor([-1.0, 1.0, 1.0]))
    ok_refl, _ = ConsumerDrivenIngestionPipeline.is_valid_so3(reflection)
    assert not ok_refl

    # 5. App. K.6 committed-budget & reference-counted shared-input claim release + HWM/LWM hysteresis
    ctrl = StorageAdmissionController(high_watermark=4, low_watermark=1, storage_budget_bytes=1000)
    assert ctrl.reserve_and_claim("shared_vid_A", size_bytes=800, consumer_ids=["ep_1", "ep_2"], output_headroom_bytes=100)
    ctrl.mark_input_resident("shared_vid_A")
    assert ctrl.committed_bytes == 900
    # Second input of 300 bytes exceeds 1000-byte committed budget -> throttled!
    assert not ctrl.reserve_and_claim("shared_vid_B", size_bytes=300, consumer_ids=["ep_3"])
    assert ctrl.is_throttled
    # Releasing ONLY ep_1 retains shared_vid_A (still claimed by ep_2)
    assert not ctrl.release_consumer_claim("shared_vid_A", "ep_1")
    assert ctrl.active_claims_count("shared_vid_A") == 1
    assert ctrl.committed_bytes == 900
    # Releasing LAST consumer ep_2 immediately reclaims all 900 bytes & lifts backpressure!
    assert ctrl.release_consumer_claim("shared_vid_A", "ep_2")
    assert ctrl.committed_bytes == 0 and not ctrl.is_throttled
    assert ctrl.reserve_and_claim("shared_vid_B", size_bytes=300, consumer_ids=["ep_3"])

    # Dual-boundary checkpoints + end-to-end ingestion pipeline preserving empty disk-backed store
    ckpt_mgr = DualBoundaryCheckpointManager(checkpoint_dir=tmp_path / "ingest_ckpts")
    ctrl_pipe = StorageAdmissionController(high_watermark=2, low_watermark=1)
    empty_disk_store = LanceDSColumnarStore(root_dir=tmp_path / "ingest_disk_store", prefer_lance=True)
    assert len(empty_disk_store) == 0
    pipeline = ConsumerDrivenIngestionPipeline(
        store=empty_disk_store, admission_controller=ctrl_pipe, checkpoint_manager=ckpt_mgr, max_workers=1
    )
    assert pipeline.store is empty_disk_store
    assert pipeline.submit_upload(RawEpisodeUpload(upload_id="u1", video=torch.rand(1, 8, 3, 64, 80)))
    assert pipeline.submit_upload(RawEpisodeUpload(upload_id="u2", video=torch.rand(1, 8, 3, 64, 80)))
    assert ctrl_pipe.is_throttled
    assert not pipeline.submit_upload(RawEpisodeUpload(upload_id="u3", video=torch.rand(1, 8, 3, 64, 80)))
    res = pipeline.process_pending()
    assert res["promoted"] == 2 and not ctrl_pipe.is_throttled
    assert len(empty_disk_store) == 2


def test_trainer_single_source_rtc_noise_stage_transitions_deterministic_window_sampler_and_ckpt(tmp_path: Path):
    """Verify single-source RTC noise std (~0.10, NOT 0.1414), deterministic multi-tau sampler, lora->sft/h2s/WSD, and atomic ckpt."""
    torch.manual_seed(5)
    cfg = GR00T2Config.debug(variant="turbo")
    model = GR00T2WorldActionModel(cfg)
    trainer = GR00T2ThreeStageTrainer(model, TrainerConfig.for_stage("stage1"))

    batch = {
        "history_video": torch.randn(2, 2, 5, 3, 224, 320).clamp(-1.0, 1.0),
        "future_video": torch.randn(2, 2, 4, 3, 224, 320).clamp(-1.0, 1.0),
        "instructions": ["pick object", "place object"],
        "state": torch.randn(2, 32),
        "actions": torch.randn(2, 48, 32),
        "embodiment_tag": EmbodimentTag.YAM,
    }

    # Stage 1: video-only, router frozen
    m1 = trainer.train_step(batch, stage="stage1")
    assert m1["stage"] == "stage1" and m1["loss_action"] == 0.0
    assert all(not p.requires_grad for p in model.router.parameters())

    # Stage 2: Human-1M action_valid_mask support (sample 0 valid, sample 1 invalid)
    batch_s2 = dict(batch, action_valid_mask=torch.tensor([1.0, 0.0]))
    m2 = trainer.train_step(batch_s2, stage="stage2")
    assert m2["stage"] == "stage2" and m2["loss_action"] > 0.0
    assert any(p.requires_grad for p in model.router.parameters())

    # Stage 3: SINGLE-SOURCE RTC noise std proof!
    # Hook YAM ActionEncoderMLP.net[0] to observe the exact committed prefix fed into the model across zero-action batches.
    trainer.configure_stage("stage3", rtc_noise_std=0.1, rtc_prefix_len=4, rtc_enable_annealing=False)
    captured_prefixes: List[torch.Tensor] = []

    def _capture_prefix(_mod, inputs):
        captured_prefixes.append(inputs[0][:, :4, :].detach().cpu())

    hook = model.router.action_encoders["yam"].net[0].register_forward_pre_hook(_capture_prefix)
    try:
        zero_act_batch = dict(batch, actions=torch.zeros(8, 48, 32), history_video=batch["history_video"][:1].repeat(8, 1, 1, 1, 1, 1), future_video=batch["future_video"][:1].repeat(8, 1, 1, 1, 1, 1), state=torch.zeros(8, 32), instructions=["hold"] * 8)
        m3 = trainer.train_step(zero_act_batch)
    finally:
        hook.remove()

    assert m3["rtc_applied"] is True and m3["rtc_effective_noise_std"] == pytest.approx(0.1)
    assert len(captured_prefixes) == 1
    emp_prefix_std = float(captured_prefixes[0].std().item())
    # Single-source sigma=0.1 -> ~0.10; double-injected bug would yield sqrt(2)*0.1 = 0.1414!
    assert 0.080 < emp_prefix_std < 0.120, (
        f"Double-injected RTC noise detected! Expected std ~0.10, got {emp_prefix_std:.4f}"
    )

    # Deterministic fixed multi-tau LossProportionalWindowSampler (same loss across repeated evaluations!)
    ep = {
        "video": torch.randn(2, 20, 3, 224, 320).clamp(-1.0, 1.0),
        "state": torch.randn(20, 32),
        "action": torch.randn(20, 32),
        "embodiment": "yam",
        "instruction": "fold towel",
    }
    sampler = LossProportionalWindowSampler(num_windows_per_episode=6, uniform_floor=0.10, tau_grid=(0.25, 0.5, 0.75))
    ev1 = sampler.evaluate_episode_windows(model, ep, window_horizon=48, eval_batch_size=3, seed=77)
    ev2 = sampler.evaluate_episode_windows(model, ep, window_horizon=48, eval_batch_size=3, seed=77)
    assert torch.allclose(ev1["window_losses"], ev2["window_losses"], atol=1e-6)
    assert torch.allclose(ev1["sampling_probs"].sum(), torch.tensor(1.0), atol=1e-5)

    # LoRA stage via train_lora_on_episodes -> then transition lora -> sft (MUST merge/unwrap & unfreeze DiT!)
    trainer.configure_stage("lora", num_windows_per_episode=4)
    lora_hist = trainer.train_lora_on_episodes([ep], num_steps=1, batch_size=2, window_horizon=48, seed=11)
    assert len(lora_hist) == 1 and lora_hist[0]["stage"] == "lora"
    assert model.lora_applied and any(isinstance(m, LoRALinear) for m in model.dit.modules())

    # Atomic checkpoint save/load restoring TrainerConfig, stage="lora", global_step, and ShardMixer state
    mixer = DeterministicShardMixer({"a": [1, 2, 3], "b": [4, 5, 6]}, weights={"a": 0.5, "b": 0.5})
    mixer.sample_batch(batch_size=2)
    ckpt_file = tmp_path / "groot2_ckpt.pt"
    trainer.save_checkpoint(ckpt_file, shard_mixer=mixer)

    fresh_model = GR00T2WorldActionModel(cfg)
    fresh_trainer = GR00T2ThreeStageTrainer(fresh_model, TrainerConfig.for_stage("stage1"))
    fresh_mixer = DeterministicShardMixer({"a": [1, 2, 3], "b": [4, 5, 6]}, weights={"a": 0.5, "b": 0.5})
    fresh_trainer.load_checkpoint(ckpt_file, shard_mixer=fresh_mixer, restore_config=True)
    assert fresh_trainer.config.stage == "lora"
    assert fresh_trainer.global_step == trainer.global_step
    assert fresh_mixer.state_dict()["current_step"] == mixer.state_dict()["current_step"]

    # Transition lora -> sft: must merge/unwrap LoRA and unfreeze DiT + router!
    trainer.configure_stage("sft")
    assert not any(isinstance(m, LoRALinear) for m in model.dit.modules())
    assert all(p.requires_grad for p in model.dit.parameters())
    assert all(p.requires_grad for p in model.router.parameters())

    # Transition to h2s (App. B.5): DiT blocks trainable, but dit.final_layer & router.action_decoders FROZEN!
    trainer.configure_stage("h2s")
    assert all(not p.requires_grad for p in model.dit.final_layer.parameters())
    assert all(not p.requires_grad for p in model.router.action_decoders.parameters())
    assert all(p.requires_grad for p in model.dit.blocks.parameters())

    # Transition to visual_steering: WSD LR schedule + gradient accumulation (grad_accum_steps=2) + BF16 AMP
    trainer.configure_stage("visual_steering", grad_accum_steps=2, use_amp=True, amp_dtype="bfloat16")
    assert trainer.config.lr_schedule == "wsd"
    assert trainer.compute_lr_at_step(1000) == pytest.approx(trainer.config.learning_rate)
    assert trainer.compute_lr_at_step(19000) < trainer.config.learning_rate
    prev_step = trainer.global_step
    m_acc1 = trainer.train_step(batch)
    assert not m_acc1["stepped"] and trainer.global_step == prev_step
    m_acc2 = trainer.train_step(batch)
    assert m_acc2["stepped"] and trainer.global_step == prev_step + 1
