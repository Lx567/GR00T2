<div align="center">

# GR00T 2: Scaling Robot Foundation Models for Generalization, Dexterity, and Adaptation
### 面向通用具身机器人的开源世界-动作模型（完整复现架构与全流程工程代码库）

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-brightgreen.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-ee4c2c.svg)](https://pytorch.org)
[![Backbone](https://img.shields.io/badge/Cosmos--Predict2.5--2B-572%2F572%20Keys-76b900.svg)](models/dit.py)
[![Whitepaper](https://img.shields.io/badge/Paper-NVIDIA%20GR00T%202-76b900.svg)](Doc/gr00t2_whitepaper_compressed%20(1).pdf)

**A pure-PyTorch community reproduction and full-stack engineering implementation of NVIDIA's GR00T 2 technical whitepaper — weight-compatible with `Cosmos-Predict2.5-2B`, `Wan 2.1 / Wan 2.2` Video VAEs, and `Cosmos-Reason1-7B`, with native Lance columnar storage, real MuJoCo physics, CUDA Graphs, and calibrated FP8 inference.**

[English Documentation](#english-overview) | [中文说明文档](#chinese-overview) | [Architecture & Checkpoints](#1-architecture--weight-compatibility--核心架构与权重兼容规格) | [Equations (1–21)](#3-mathematical-mapping-to-whitepaper-equations--论文数学公式与代码映射表) | [Quick Start](#5-quick-start--running-all-pipelines--快速开始与全流程运行指令)

</div>

---

## 💡 项目背景与人机协作说明 / Project Background & Human-AI Collaboration

### 🇨🇳 中文说明
- **项目源起**：本项目源自对英伟达（NVIDIA）具身智能实验室（GEAR）技术白皮书 **《GR00T 2: Scaling Robot Foundation Models for Generalization, Dexterity, and Adaptation》** 以及官方开源生态（`Cosmos-Predict2.5`、`DreamDojo`、`GR00T-WholeBodyControl / SONIC`、`Isaac-GR00T`、`Flora`、`ASPIRE`、`video_to_data`、`GR00T-DataHardwarePrototypes`、`unitree_mujoco`）的深度研读与纯 PyTorch 全栈工程复现。
- **人机协作（Human-AI Co-Creation）开发历程**：由人类开发者负责系统架构设计与算法边界定义，借助多智能体 AI 协作完成了从 2.06B Cosmos-Predict2.5-2B DiT 权重对齐、Wan 2.1/2.2 因果 3D VAE、原生 Lance 三表列式存储、MuJoCo 刚体仿真到 CUDA Graph + FP8 推理加速与严格数值验证的端到端落地。

### 🌐 English
- **Project Origin**: Independent open-source engineering reproduction of NVIDIA GEAR's **GR00T 2** technical whitepaper, faithfully aligning core neural primitives, mathematical equations (Eqs. 1–21), canonical embodiment schemas, and systems infrastructure with NVIDIA's released `Cosmos-Predict2.5` and GEAR reference repositories.
- **Unofficial Community Reproduction**: This repository is an independent academic/engineering reproduction with no official affiliation with NVIDIA Corporation. All credit for the GR00T 2 paradigm, Cosmos-Predict2.5, Wan VAEs, DreamDojo, SONIC, Flora, and ASPIRE belongs to their original authors.

```bibtex
@article{nvidia2026groot2,
  title={GR00T 2: Scaling Robot Foundation Models for Generalization, Dexterity, and Adaptation},
  author={NVIDIA Research and GEAR Team},
  journal={Technical Whitepaper},
  year={2026}
}
```

---

<a id="english-overview"></a>
### Project Summary (English)
Full-stack PyTorch implementation of **GR00T 2** & **GR00T 2 Turbo**:
- **Core WAM (`models/`)**: Exact **2.059B-param Cosmos-Predict2.5-2B DiT** (`MinimalV1LVGDiT`-compatible, **572/572** state-dict keys), pure-PyTorch **Wan 2.1 (`16-ch`, 194 keys, 280 tok)** & **Wan 2.2 Turbo (`48-ch`, 196 keys, 70 tok)** Causal 3D VAEs with bit-exact `CACHE_T=2` streaming, dual-mode **Cosmos-Reason1-7B** (`28x3584 = 100,352 -> 1024`) text encoder with bounded CPU LRU cache & boolean PAD masking, Rectified Flow (noise-minus-data Eq. 10, shifted logit-normal `shift=5.0`, decoupled `(sigma_v, sigma_a)`), standalone `FlowUniPCMultistepScheduler`, decoupled K/V-cached schedules (`4v4a`, `2v4a`, `2v2a`, `1v2a`, `unipc`), and Rank-32 LoRA.
- **Data & Training Infra (`data/`, `infrastructure/`)**: Human-1M Table 8 & Table 9 v1.3.2 QC, App. K.4.3 95% crop + MP4V/JPEG codec augmentations, Flora VLM engine (`TempSeg`, `Captioner`, `Rewarder`), native **`lance` (`pylance>=15.0`)** 3-table disk store (`step.lance`, `episode.lance`, `media.lance`) with Parquet fallback & atomic `commit_manifest.json`, App. K.6 committed-budget admission + consumer claim reclamation, true FFD 32k varlen sequence packing, and 3-Stage + LoRA + H2S + Visual Steering trainer with BF16 AMP, ZeRO-2/DDP hooks, single-source RTC (`sigma=0.1`), and deterministic multi-`tau` `LossProportionalWindowSampler`.
- **X-Adapt (`x_adapt/`)**: Closed-form 22-DoF Sharpa Palm-Box IK (`<1e-16 m`) + Tianji 7-DoF IK -> canonical **62-D Dexter**, Gripper UMI downward `R_x(-27.1°)` + `+0.1347 m` grasp site -> canonical **32-D YAM**, official GEAR DexUMI cubic `B(q)` (`<2e-10` Jacobian) + per-joint ACP Eqs. (1)–(3) + Eq. (9) inpainting, and V2D convex friction-cone 6D contact wrench + real **MuJoCo** CHORD/SAPG & perturbation SFT.
- **RL Post-Training (`rl/`)**: Real `ActionChunkConditionedDiT` DreamDojo neural world model + 3D-pos `VideoMAERewardDetector` (Eqs. 19–20), App. F.5 `verify_consistent_replay` (`max_diff = 0.0`), TRUE K/V-cached `2v4a` CPS + Flow-SDE + Context-Memory GRPO (Eqs. 10–15), Self-Imitation (Eq. 16), Residual SAC with `BoundedResidualAccumulator` & squashed Eq. (18), and Lance-backed `SharedExperienceBuffer` + `DeltaWeightSync` + 3-way `StatefulRLRecoveryManager`.
- **Agentic System 2 & Unitree G1 Humanoid (`agentic/`, `humanoid/`)**: JSON-RPC 2.0 MCP server executing live neural `GR00T2WorldActionModel` + mid-chunk `stop_wam` preemption, 6-DoF YAM DH FK/IK (`<1e-15 m`), RGB-D `localize_object`, ASPIRE dynamic synthesis & honest recovery, closed-loop Visual Steering, official GEAR **SONIC** `64-D` FSQ (`UniversalTokenModule`, `action_dim=66`) + real **`unitree_mujoco`** 29-DoF physics (50 Hz SONIC -> 1000 Hz PD), and real **MuJoCo CMA-ES** 30-frame pull + 100-frame hold calibration.
- **Deployment, Evaluation & Architecture Diagrams (`deployment/`, `evaluation/`, `Doc/`)**: Real `torch.cuda.CUDAGraph` + calibrated native SM 8.9 `torch._scaled_mm` FP8 joint / BF16 action-only engine + App. I.1 numerical fidelity gate, non-blocking async VAE prefetch + SHA-256 digest validation, neural WAM Noisy-Prefix RTC + exact 3-stencil cross-handoff jerk, pure-neural `SubtaskPhasePredictor` + $C^2$ cubic spline retiming + `AgenticSpeedScheduleSearcher`, GearArena Bradley-Terry MM Elo + `<3`-task CI withholding + exact Eq. (21) median noise ceiling, and synchronized `Doc/*.puml` diagrams.

<a id="chinese-overview"></a>
### 项目概述（中文）
本项目为 **GR00T 2** 与 **GR00T 2 Turbo** 全栈纯 PyTorch 工程复现：主干严格对齐 NVIDIA **Cosmos-Predict2.5-2B**（**2.059B** 参数、**572/572** 权重键精确兼容、AdaLN-LoRA rank=256、GPT2FeedForward、QK-RMSNorm、3D NTK RoPE），完整移植纯 PyTorch **Wan 2.1（16 通道，280 tok）** 与 **Wan 2.2 Turbo（48 通道，70 tok）** 因果 3D VAE，集成原生 **Lance** 三表磁盘列式存储、真实 **MuJoCo** 物理仿真（Unitree G1 29-DoF / Human-to-Sim / CMA-ES）、真实 **CUDA Graph + FP8 混合精度** 推理加速，并在 Windows 环境下内置 OpenMP 冲突自动防护（无需手动设置 `KMP_DUPLICATE_LIB_OK`）。

---

## 1. Architecture & Weight Compatibility / 核心架构与权重兼容规格

| Component | GR00T 2 Standard (`standard_2b`) | GR00T 2 Turbo (`turbo_2b`) | Official Checkpoint Compatibility |
| :--- | :--- | :--- | :--- |
| **DiT Backbone** | `GR00T2DiTBackbone` (`28` layers, `D=2048`, `16` heads, `head_dim=128`, `d_ff=8192` GELU, AdaLN-LoRA `r=256`, QK-RMSNorm, 3D NTK RoPE) | Same 2B DiT with adapted `x_embedder` (`50x4 -> 2048`) & `final_layer` (`2048 -> 48x4`) | **`2,059,174,912` params (`2.059B`)**, **572/572** exact keys for `nvidia/Cosmos-Predict2.5-2B` (`*_ema_bf16.pt`) |
| **Video VAE (Frozen)** | `Wan21VAEModel` (`dim=96`, `z_dim=16`, `8x8` spatial, `4x` temporal `1+(T-1)//4`, `280` tok/frame/cam @ `224x320`) | `Wan22VAEModel` (`dim=160, dec_dim=256`, `z_dim=48`, `16x16` spatial via 2x2 patchify + 8x conv, `70` tok/frame/cam) | **194/194 keys** (`126.9M` params) for `Wan2.1_VAE.pth`; **196/196 keys** (`704.7M` params) for `Wan2.2_VAE.pth` (`strict=True`) |
| **Text Encoder (Frozen)** | `CosmosReason1TextEncoder` (Qwen2.5-VL-7B `hidden_states[1:]` `FULL_CONCAT` `28x3584=100,352` -> `crossattn_proj` `1024` + boolean PAD mask + bounded CPU LRU) | Same (offline deterministic subword fallback when `hf_text_model_name=None`) | `nvidia/Cosmos-Reason1-7B` via HuggingFace `transformers` |
| **Flow Matching & Solvers** | Rectified Flow noise-minus-data (`x_t=(1-σ)x_0+σ ε`, `v=ε-x_0`, shifted logit-normal `shift=5.0`, decoupled `(σ_v, σ_a)`), `2v4a` / `2v2a` / `4v4a` / `FlowUniPC` | Same, default `1v2a` (`1` joint + `1` true action-only cached K/V pass) | Exact sign & timestep parity (`timestep_scale=0.001`) with `Cosmos-Predict2.5` |

### Canonical Embodiment Schemas (`configs/model_config.py` & `configs/default.yaml`)

| Embodiment Tag | State Dim | Action Dim | Horizon (`H` / `H_e`) @ Hz | Cameras | Canonical Vector Layout |
| :--- | ---: | ---: | :--- | :---: | :--- |
| **`YAM`** | 32 | 32 | `48 / 30` @ 30 Hz | 4 | `[L_pos(3), L_rot6d(6), L_grip(1), R_pos(3), R_rot6d(6), R_grip(1), L_joints(6), R_joints(6)]` (grippers at `9, 19`) |
| **`UMI_GRIPPER`** | 20 | 20 | `48 / 30` @ 30 Hz | 4 | First 20 dims of `YAM` (`[L_ee+grip(10), R_ee+grip(10)]`, grippers at `9, 19`; maps onto shared YAM head) |
| **`DEXTER`** | 62 | 62 | `48 / 30` @ 30 Hz | 3 | `[L_wrist(9), R_wrist(9), L_sharpa(22), R_sharpa(22)]` (App. B.1.3; no arm joints in policy schema) |
| **`DEXUMI`** | 34 | 50 | `40 / 24` @ 22.5 Hz | 3 | State: `18-D` wrists + `16-D` XHAND1 joints; Action: `+ 16-D` XHAND1 joint torques |
| **`WUJI`** | 58 | 58 | `48 / 30` @ 30 Hz | 3 | `[18-D bimanual wrists + 2x20-D Wuji hands]` |
| **`G1` / `UNITREE_G1`** | 31 | 66 | `80 / 50` @ 50 Hz | 3 | State: `29` body joints + `2` grippers; Action: `64-D` SONIC FSQ latent + `2-D` grippers bypassing SONIC (`64, 65`) |
| **`DROID` / `FRANKA_DROID`** | 14 | 14 | `48 / 30` @ 30 Hz | 3 | 14-D Franka Panda state/action (with 8-D DreamDojo view) |
| **`HUMAN_1M`** | 132 | 132 | `48 / 30` @ 30 Hz | 1 | `[2x21x3 = 126-D 3D hand keypoints + 6-D head SLAM]` (Stage 2 action supervision) |

---

## 2. Directory Structure & External Reference Alignment / 目录结构

```text
groot2/
├── __init__.py                       # Windows OpenMP guard (auto KMP_DUPLICATE_LIB_OK) & top-level exports
├── pyproject.toml & requirements.txt # Full dependency & CLI entry-point configuration
├── README.md & PROJECT_GUIDE.md      # Bilingual overview & deep architecture guide
├── Doc/                              # GR00T 2 whitepaper PDF & 11 synchronized PlantUML architecture diagrams
│   ├── GR00T2_Architecture.puml                  # Full WAM & ecosystem overview
│   ├── GR00T2_Part1_Input_Layer.puml             # Multimodal input & RTC/Visual Steering preprocessing
│   ├── GR00T2_Part2_Encoder_Tokenization.puml    # Wan 2.1/2.2 VAEs, Cosmos-Reason1, EmbodimentRouter
│   ├── GR00T2_Part3_Core_Backbone_DiT.puml       # 2.06B Cosmos-Predict2.5-2B DiT & K/V-cached flow matching
│   ├── GR00T2_Part4_Decoding_Output_Layer.puml   # Bypass decoding, ActionDecoderMLPs & downstream control
│   ├── GR00T2_DiT_Block_Deep_Dive.puml           # Single GR00T2DiTBlock micro-architecture
│   ├── GR00T2_Data_and_Infrastructure_Architecture.puml # Data engine, Flora, LanceDS 3-table & 3-stage trainer
│   ├── GR00T2_XAdapt_Architecture.puml           # Retargeting, UMI->YAM, DexUMI ACP/Eq.9, MuJoCo V2D+SAPG
│   ├── GR00T2_RL_System_Architecture.puml        # DreamDojo DiT, CPS/Flow-SDE GRPO, SI, Res-SAC, Lance infra
│   ├── GR00T2_Agentic_and_Humanoid_Architecture.puml # JSON-RPC MCP, CaP, ASPIRE, Visual Steering, G1 SONIC+CMA-ES
│   └── GR00T2_Deployment_and_Eval_Architecture.puml  # CUDA Graph+FP8 serving, Neural RTC, C^2 Retiming, GearArena
├── configs/
│   ├── model_config.py               # Canonical EmbodimentSpecs, GR00T2Config (from_yaml/to_yaml, non-overwriting)
│   └── default.yaml                  # Master YAML aligned 1-to-1 with model_config.py
├── models/
│   ├── __init__.py                   # Top-level WAM package exports (100% backwards-compatible re-exports)
│   ├── vae/                          # Pure-PyTorch Wan 2.1 (16-ch) & Wan 2.2 Turbo (48-ch) VAEs + SHA-256 ViewEmb
│   │   ├── common.py / wan21.py / wan22.py / cosmos_adapter.py / view_embedding.py / wrapper.py
│   ├── encoders/                     # Dual-mode Cosmos-Reason1 (HF Qwen2.5-VL + offline), EmbodimentRouter, Sequence
│   │   ├── text_encoder.py / embodiment.py / sequence.py
│   ├── dit/                          # 2.06B Cosmos-Predict2.5-2B DiT (572 keys), AdaLN-LoRA, 3D RoPE, ActionChunkDiT
│   │   ├── layers.py / kv_cache.py / attention.py / block.py / backbone.py / action_conditioned.py / legacy.py
│   ├── schedulers.py                 # RectifiedFlowSchedule & pure-PyTorch FlowUniPCMultistepScheduler
│   ├── lora.py                       # Rank-32 LoRALinear, apply_lora_to_dit & exact merge_lora_weights
│   └── wam.py                        # GR00T2WorldActionModel & GR00T2TurboModel (plus compat re-exports)
├── data/
│   ├── preprocessing.py              # Safe normalization, 95% crop + MP4V/JPEG aug, VisualGuidance, single-source RTC
│   ├── human1m_qc.py                 # Human-1M Table 8 (21-kp FOV, world->cam) & Table 9 v1.3.2 Studio validator
│   └── flora.py                      # Flora VLM Data Engine (TempSeg, Captioner, Rewarder; aligned with external_repos/Flora)
├── infrastructure/
│   ├── lanceds_loader.py             # Native Lance 3-table disk store (step/episode/media), QC views, FFD 32k packer
│   ├── ingestion.py                  # App. K.6 committed-budget admission + claims, SO(3) check, PyAV/cv2 decode
│   └── trainer.py                    # 3-Stage/LoRA/H2S/VisualSteering trainer, BF16 AMP, ZeRO-2/DDP, multi-tau sampler
├── x_adapt/                          # Palm-Box 62-D IK, UMI R_x(-27.1°), DexUMI cubic B(q) ACP/Eq.9, MuJoCo V2D+SAPG
├── rl/                               # DreamDojo DiT env, Consistent Replay, 2v4a CPS/Flow-SDE, Self-Imitation, Res-SAC, Lance infra
├── agentic/                          # JSON-RPC 2.0 MCP (live WAM + preemption), 6-DoF YAM DH CaP, ASPIRE, Visual Steering
├── humanoid/                         # Official GEAR SONIC 64-D FSQ + real unitree_mujoco 29-DoF G1 + MuJoCo CMA-ES
├── deployment/                       # CUDA Graph + calibrated FP8 Serving, Neural WAM RTC, Pure-Neural C^2 Phase Retiming
├── evaluation/                       # GearArena Bradley-Terry MM Elo + <3-task CI withholding + exact Eq. (21) ceiling
├── scripts/                          # 6 end-to-end runnable CLI scripts (`run_all_pipelines.py` + 5 domain runners)
└── tests/                            # Comprehensive numerical, architectural, physics, & CUDA pytest suite
```

Optional official reference repositories (shallow-cloned into sibling `../external_repos/` when inspecting upstream assets): `unitree_mujoco` (`g1/scene_29dof.xml`), `GR00T-WholeBodyControl` (SONIC), `G1-Factory`, `DreamDojo`, `Isaac-GR00T`, `video_to_data`, `Flora`, `ASPIRE`, `GR00T-DataHardwarePrototypes`, `dexumi`, `universal_manipulation_interface`, and `Cosmos-Predict-Resources/cosmos-predict2.5`.

---

## 3. Mathematical Mapping to Whitepaper Equations / 论文数学公式与代码映射表

| Equation / Section | Mathematical Formulation / Description | Implementation File & Symbol |
| :--- | :--- | :--- |
| **Sec. 2 / App. I.1** | **Wan 2.1 (`16-ch`, `8x8` -> 280 tok) vs. Wan 2.2 Turbo (`48-ch`, `16x16` -> 70 tok)** with causal `T_lat = 1 + (T-1)//4` and `CACHE_T=2` streaming. | `groot2/models/vae.py` (`Wan21VAEModel`, `Wan22VAEModel`, `FrozenVideoVAE`) |
| **Sec. 2 / App. F.1.1** | **Shared 2.06B Cosmos-Predict2.5-2B DiT** with AdaLN-LoRA (`r=256`), QK-RMSNorm, 3D NTK RoPE, asymmetric mask (`video+state -> video+state`, `action -> all`), and true cached `(K_vs, V_vs)` reuse (`2v4a`, `2v2a`, `1v2a`). | `groot2/models/dit.py` (`GR00T2DiTBackbone`, `CosmosAttention`, `ActionChunkConditionedDiT`) |
| **Sec. 4.1 / App. A.3** | **Rectified Flow (noise-minus-data)** $\mathcal{L}(\theta) = \lambda_v \mathcal{L}_{\text{video}} + \lambda_a \mathcal{L}_{\text{action}}$ with decoupled $(\sigma_v, \sigma_a)$; Rank-32 LoRA $W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A$. | `groot2/models/wam.py` (`RectifiedFlowSchedule`, `FlowUniPCMultistepScheduler`, `GR00T2WorldActionModel`, `apply_lora_to_dit`, `merge_lora_weights`) |
| **Eq. (1)** (App. B.3) | **DexUMI Force EMA (`0.1 N` cutoff) & Official Cubic `B(q)` Jacobian Projection**: $\tau_t = B(q_t)^\top \sum_{i=1}^5 J_i(q_t)^\top f_{i,t}$. | `groot2/x_adapt/dexumi.py` (`XHAND1Kinematics`, `FingertipForceTorqueProjector`) |
| **Eqs. (2)–(3)** (App. B.3) | **Per-Joint ACP Stiffness & Virtual Target**: $K_{\text{eff}} = s_{\text{acp}}(\tau_t) k_p$ ($1.0 \to 0.3$ on $[0.1, 0.4]\,\text{Nm}$); $a_t = q_t + \mathrm{clip}(K_{\text{eff}}^{-1}\tau_t, \pm 1.0)$. | `groot2/x_adapt/dexumi.py` (`AdaptiveCompliancePolicy`) |
| **Eqs. (4)–(8)** (App. D.4) | **GearArena Bradley-Terry MM Elo**: $\theta_0=1$ anchor (`tol=1e-9`), centered 1500 Elo, task-normalized $w_m = 1/N_{p,q,t}$ (recomputed per bootstrap), `<3` task CI withholding, and $P(A>B)$. | `groot2/evaluation/gear_arena.py` (`GearArenaEvaluator`) |
| **Eq. (9)** (App. E.6) | **WAM-Native Feathered Inpainting**: $\tilde{x} = x + \alpha \odot (c(x) - x)$, $\alpha = G_\sigma * m$ ($\sigma=6\,\text{px}$ @ 640w, single shared corruption draw per sample). | `groot2/x_adapt/dexumi.py` (`WAMNativeGreenScreenInpainter`) |
| **Eqs. (10)–(11)** (App. F.1.1) | **Noise-Minus-Data Estimates & CPS**: $\hat{a}_{\text{data}} = a_t^{(k)} - \sigma_k v_\theta$, $\hat{\varepsilon} = a_t^{(k)} + (1-\sigma_k)v_\theta$; $\mu = (1-\sigma_{k+1})\hat{a}_{\text{data}} + \sigma_{k+1}\cos(\eta\pi/2)\hat{\varepsilon}$, active-`exec` noise only, plus Flow-SDE & `verify_consistent_replay`. | `groot2/rl/grpo_cps.py` (`CoefficientsPreservingSampler`, `FlowSDESampler`, `verify_consistent_replay`) |
| **Eqs. (12)–(15)** (App. F.1.1) | **Context-Memory GRPO**: Leave-one-out baseline ($h_g=0$ first visit / $2$ after, EMA $\alpha=0.25$ post-advantage), length-normalized advantages, clipped surrogate on $k \in \{0, 2\}$ + CPU-resident L2 anchor $\beta\|\theta-\theta_{\text{pre}}\|_2^2$. | `groot2/rl/grpo_cps.py` (`PersistentContextMemoryTable`, `GRPOCPSTrainer`) |
| **Eq. (16)** (App. F.1.1) | **GRPO-Induced Self-Imitation**: Batched joint video+action flow matching from SFT init checkpoint on filtered successful rollouts $\mathcal{D}_{\text{succ}}$. | `groot2/rl/self_imitation.py` (`SuccessTrajectoryFilter`, `SelfImitationTrainer`) |
| **Eqs. (17)–(18)** (App. F.1.2) | **Online Residual SAC**: Bounded accumulation $o_{j+1} = \mathrm{clip}(o_j + \gamma_{\text{res}}\delta a_j, \pm B)$, $\mathrm{SE}(3)$/Euclidean composition, and squashed $a_{\text{mean}} = \delta_{\max}\tanh(\mu)$ zero-prior + BC anchor. | `groot2/rl/residual_rl.py` (`BoundedResidualAccumulator`, `EnsembleQCritic`, `OnlineResidualSACTrainer`) |
| **Eqs. (19)–(20)** (App. F.5) | **DreamDojo Neural World Simulator**: Real `ActionChunkConditionedDiT` sliding latent context $C_{r+1} = \mathrm{Tail}_2([C_r, F_r])$ + discrete noise augmentation $\sigma \in \{0, 0.0245, 0.048, 0.0925\}$ + 3D-pos VideoMAE reward detector. | `groot2/rl/dreamdojo_env.py` (`DreamDojoLatentWorldModel`, `VideoMAERewardDetector`, `DreamDojoEnv`) |
| **Eq. (21)** (App. J.2.1) | **Sim-vs-Real Median Binomial Noise Ceiling**: Exact 1,000-repetition Monte Carlo median of $\mathrm{corr}(\tilde{x}, \tilde{y})$ under finite-sample binomial rollouts. | `groot2/evaluation/gear_arena.py` (`compute_binomial_noise_ceiling_eq21`) |

---

## 4. Installation / 环境安装

```bash
pip install -r groot2/requirements.txt
pip install -e groot2
# Optional distributed/Lance extras:
pip install -e "groot2[distributed,vision]"
```

> **Windows Note**: `groot2/__init__.py` automatically guards `KMP_DUPLICATE_LIB_OK=TRUE` before importing NumPy/PyTorch, preventing Intel OpenMP `OMP: Error #15` crashes out-of-the-box on Windows.

---

## 5. Quick Start & Running All Pipelines / 快速开始与全流程运行指令

All scripts default to `--preset debug` for rapid CPU/single-GPU verification and support `--preset tiny|small|2B` and `--device cpu|cuda`:

```bash
# 1. Master end-to-end verification (all 5 pipelines sequentially)
python -m groot2.scripts.run_all_pipelines

# 2. 3-Stage Pretraining (default.yaml -> LanceDS disk reload -> Stage 1/2/3 -> Rank-32 LoRA + Merge)
python -m groot2.scripts.run_pretrain --preset debug --device cpu --steps-per-stage 2

# 3. X-Adapt Cross-Embodiment Suite (Palm-Box 62-D, UMI->YAM 32-D, DexUMI ACP/Eq.9, MuJoCo V2D+SAPG)
python -m groot2.scripts.run_x_adapt --preset debug --device cpu

# 4. RL Post-Training in DreamDojo (ActionChunkDiT + Consistent Replay + 2v4a CPS/Flow-SDE + SI + Res-SAC + Lance)
python -m groot2.scripts.run_rl_posttrain --preset debug --device cpu

# 5. Agentic System 2 (Live WAM JSON-RPC MCP + Preemption + ASPIRE + Visual Steering) & Unitree G1 MuJoCo SONIC + CMA-ES
python -m groot2.scripts.run_agentic_and_humanoid --preset debug --device cpu

# 6. Deployment Acceleration (CUDA Graph + FP8 Fidelity Gate on --device cuda, Neural RTC, Pure-Neural Retiming) & GearArena
python -m groot2.scripts.run_deployment_and_eval --preset debug --device cuda --num-bootstrap 500
```

## 6. Running the Test Suite / 运行单元测试套件

```bash
pytest groot2/tests -v
```
