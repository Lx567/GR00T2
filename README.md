<div align="center">

# GR00T 2: An Open World-Action Model for Generalist Robotics
### 面向通用具身机器人的开源世界-动作模型（完整复现架构与全流程代码库）

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-brightgreen.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org)
[![Tests](https://img.shields.io/badge/Tests-30%2F30%20Passed%20(100%25)-success.svg)](tests)
[![Whitepaper](https://img.shields.io/badge/Paper-NVIDIA%20GR00T%202-76b900.svg)](Doc/gr00t2_whitepaper_compressed%20(1).pdf)
[![PRs Welcome](https://img.shields.io/badge/PRs-Welcome-purple.svg)](CONTRIBUTING.md)

**A complete, zero-placeholder PyTorch community reproduction and systemic engineering implementation of NVIDIA's Project GR00T 2 technical whitepaper.**

[English Documentation](#english-overview) | [中文说明文档](#chinese-overview) | [人机协作开发说明](#project-background--human-ai-collaboration) | [架构图与数学映射 (式 1–21)](#2-mathematical-mapping-to-whitepaper-equations--论文数学公式与代码映射表)

</div>

---

## 💡 项目背景与人机协作说明 / Project Background & Human-AI Collaboration

### 🇨🇳 中文说明
- **项目源起**：本项目源自对英伟达（NVIDIA）具身智能实验室（GEAR）最新发布的重磅白皮书 **《Project GR00T 2: An Open World-Action Model for Generalist Robotics》** 的深入研读与实践探索。GR00T 2 提出了将生成式世界模型（World Model）与通用动作生成（Action Policy）统一的“世界-动作模型（WAM）”范式，涵盖了跨本体具身迁移、大规模强化学习后训练、系统 2 智能体规划以及高频全身控制。
- **人机协作（Human-AI Co-Creation）开发历程**：
  - 本项目是由作者在系统精读英伟达白皮书全文、技术附录及数学推导后，**借助新一代先进 AI Agent 编程助手的深度协作**所完成的全流程工程复现。
  - **人类开发者负责**：全局系统架构规划、算法数学逻辑对齐、论文边界条件梳理、接口契约设计与端到端工程验证闭环；
  - **AI 助手负责**：加速将复杂的数学公式（式 1~21）、DiT 双路径自注意力、流匹配采样器（CPS-GRPO）、神经世界模拟器（DreamDojo）、全身运动求解（SONIC）等快速转化为高质量、高内聚、模块化且附带 100% 覆盖率单元测试的 PyTorch 生产级代码。
- **开源宗旨**：我们坚信具身智能的基础模型应该对开源社区更加透明、可复现、可验证。我们希望通过开放整套核心代码与测试套件，为全球机器人、具身大模型及具身智能算法研究者提供一个开箱即用、严格对齐白皮书规范的高质量开源基座。

### 🌐 English
- **Project Origin**: This project is an independent open-source engineering implementation and architectural reproduction inspired by NVIDIA's milestone whitepaper: **"Project GR00T 2: An Open World-Action Model for Generalist Robotics"**.
- **Human-AI Co-Creation Statement**:
  - Conceived and engineered by the author through rigorous reading of the technical whitepaper, this framework was developed in **close partnership with advanced agentic AI coding assistants**.
  - The human researcher formulated the roadmap, mathematical definitions, robotics interface contracts, and empirical validation criteria; AI agents accelerated the implementation of core algorithmic pipelines, mathematical formulas (Eqs. 1–21), and test fixtures.
- **Open Science Mission**: To democratize generalist robotics research by providing an accessible, transparent, and fully verified PyTorch codebase for the World-Action Model (WAM) ecosystem.

---

## 📜 学术致谢与免责声明 / Disclaimer & Academic Attribution

> [!IMPORTANT]
> **非官方社区复现声明 (Unofficial Community Reproduction)**:
> 1. 本项目为**独立非官方学术研究与工程复现项目**，旨在推动具身智能前沿算法的学术交流与社区验证，**与 NVIDIA 公司无任何官方隶属或商业雇佣关系**。
> 2. 项目中的所有架构概念、模型定义及设计思路均源自 NVIDIA 团队公开的 GR00T 2 白皮书；代码实现由作者及 AI 助手独立编写并经过全套测试验证。
> 3. 特别向 NVIDIA Research、GEAR 团队及 Project GR00T 2 的原作者们致以最崇高的敬意！感谢他们为通用具身智能领域所作出的卓越先驱贡献。

```bibtex
@article{nvidia2026projectgroot2,
  title={Project GR00T 2: An Open World-Action Model for Generalist Robotics},
  author={NVIDIA Research and GEAR Team},
  journal={Technical Whitepaper},
  year={2026}
}
```

---

## 🗺️ 系统全景架构图 / System Architecture

下图为本项目根据白皮书实现的强化学习后训练（CPS-GRPO、DreamDojo 神经模拟器、自模仿微调与在线残差 SAC）全景架构流程图：

![GR00T 2 RL Architecture](Doc/GR00T2_RL_System_Architecture.png)

*（更多 PlantUML 架构图源码请参见 [Doc/](Doc/) 目录）*

---

<a id="english-overview"></a>
### Project Summary (English)
A complete, zero-placeholder PyTorch implementation of **GR00T 2** covering the World-Action Model (WAM) backbone, 3-stage pretraining curriculum, Rank-32 LoRA post-training, **X-Adapt** cross-embodiment transfer, **RL Post-Training** (CPS-GRPO, Self-Imitation, Residual SAC, DreamDojo Neural World Simulator), **Agentic GR00T 2** (MCP, Code-as-Policies, ASPIRE, Visual Steering), **Unitree G1 S2-S1-S0 Whole-Body Loco-Manipulation (SONIC)**, **Real-Time Deployment** (K/V Cache Reuse, Noisy-Prefix RTC, Phase-Conditioned Retiming), and **GearArena MM Elo Evaluation** (Equations 1–21).

<a id="chinese-overview"></a>
### 项目概述（中文）
本项目完整实现了 **GR00T 2** 论文中的全部核心模块与数学公式（式 1–21），包含世界-动作模型（WAM）主干网络、三阶段预训练、LoRA 后训练、**X-Adapt** 跨本体迁移套件、**强化学习后训练**（CPS-GRPO、自模仿学习、残差 SAC、DreamDojo 神经世界模拟器）、**Agentic 系统 2**（MCP、CaP、ASPIRE、视觉引导）、**Unitree G1 S2-S1-S0 全身移动操作（SONIC）**、**实时推理部署**（K/V 缓存复用、Noisy-Prefix RTC、相位重定时）以及 **GearArena 排行榜统计评估系统**。

---

## 1. Directory Structure / 目录结构

```text
groot2/
├── __init__.py
├── requirements.txt                  # Python dependencies / 依赖列表
├── pyproject.toml                    # Package & CLI entry points / 打包与命令行入口
├── README.md                         # Bilingual documentation / 中英双语文档
├── configs/
│   ├── __init__.py
│   ├── model_config.py               # EmbodimentTag, EmbodimentSpec, GR00T2Config
│   └── default.yaml                  # Master YAML configuration / 全局默认配置
├── models/                           # Core World-Action Model (Sec. 4 & App. A)
│   ├── __init__.py
│   ├── vae.py                        # Wan 2.1 (280 tok) & Wan 2.2 Turbo (70 tok) Video VAE + View Embeds
│   ├── encoders.py                   # Cosmos-Reason1 (with cache), State/Action MLPs, EmbodimentRouter
│   ├── dit.py                        # TimestepEmbedder, AdaLN-Zero (9-vec), DualPathJointAttention (K/V cache)
│   └── wam.py                        # GR00T2WorldActionModel, 4v4a/2v4a/1v2a solver, Rank-32 LoRA
├── data/                             # Data Engine & Preprocessing (Sec. 3 & App. C, G.2, I.2)
│   ├── __init__.py
│   ├── preprocessing.py              # MultiViewVideoSlicer, VisualGuidanceOverlay, NoisyPrefixRTCInjector
│   ├── human1m_qc.py                 # Human-1M 5-criterion quantitative filtering (Table 8)
│   └── flora.py                      # Flora VLM Data Engine (TempSeg, Captioner, Rewarder)
├── infrastructure/                   # Distributed Training & Storage Infrastructure (App. K)
│   ├── __init__.py
│   ├── lanceds_loader.py             # LanceDS store, OfflineWindowQCView, ShardMixer, 32k SequencePacker
│   ├── ingestion.py                  # Consumer-driven ingestion with HWM/LWM admission controller
│   └── trainer.py                    # 3-Stage Pretraining & LoRA Trainer with loss-proportional sampling
├── x_adapt/                          # Cross-Embodiment Adaptation Suite (Sec. 5 & App. B, E)
│   ├── __init__.py
│   ├── retargeting.py                # Gravity-aligned Kabsch + Palm-Box 22-DoF Sharpa & 7-DoF Arm IK
│   ├── umi_transfer.py               # Fisheye-to-Pinhole warping, 0.1347m grasp-site, 0.6:0.4 UMI:YAM mixer
│   ├── dexumi.py                     # Eqs. (1)-(3) Force EMA, ACP Stiffness, Virtual Target, Eq. (9) Inpainting
│   └── human_to_sim.py               # V2D 4D contact-wrench reconstruction, CHORD + SAPG, Perturbation SFT
├── rl/                               # Reinforcement Learning Post-Training (Sec. 6 & App. F)
│   ├── __init__.py
│   ├── grpo_cps.py                   # Eqs. (10)-(15) CPS sampling, Context-Memory GRPO, L2 anchor
│   ├── self_imitation.py             # Eq. (16) GRPO-Induced Self-Imitation on successful rollouts
│   ├── residual_rl.py                # Eqs. (17)-(18) Bounded residual accumulation & Demo-regularized SAC
│   ├── dreamdojo_env.py              # Eqs. (19)-(20) DreamDojo neural world env + VideoMAE reward detector
│   └── online_infra.py               # SharedExperienceBuffer & StatefulRLRecoveryManager
├── agentic/                          # Agentic System 2 Integration (Sec. 7 & App. G)
│   ├── __init__.py
│   ├── mcp_server.py                 # MCP Server (wam_act, stop_wam, get_image, localize_object)
│   ├── cap_primitives.py             # Code-as-Policies (CaP) geometric & recovery primitives
│   ├── aspire.py                     # ASPIRE hybrid skill synthesis & failure recovery orchestrator
│   └── visual_steering_agent.py      # Closed-loop Visual Steering (Magenta/Cyan Disc/Cross + Step-End)
├── humanoid/                         # Unitree G1 Whole-Body Control (Sec. 8 & App. H)
│   ├── __init__.py
│   ├── sonic_controller.py           # SONIC motion tokenizer/decoder (50 Hz) + 1000 Hz PD torque control
│   ├── loco_manipulation.py          # Hierarchical S2 -> S1 (1 Hz GR00T 2 Turbo) -> S0 (50 Hz SONIC)
│   └── cma_es_real2sim.py            # CMA-ES Real-to-Sim calibration (30-frame pull + 100-frame grasp hold)
├── deployment/                       # Inference Acceleration & Real-Time Control (Sec. 9 & App. I, K.5)
│   ├── __init__.py
│   ├── serving.py                    # AcceleratorEngine (BF16/FP8, VAE prefetch), PolicyServer, RobotClient
│   ├── rtc_controller.py             # Noisy-Prefix RTC splicing & third-difference jerk evaluator
│   └── phase_retiming.py             # SubtaskPhasePredictor & PhaseConditionedRetimer (1.5x-3.0x speedup)
├── evaluation/                       # Statistical Leaderboard & Sim-Real Correlation (App. D.4, F.5.3)
│   ├── __init__.py
│   └── gear_arena.py                 # Eqs. (4)-(8) Bradley-Terry MM Elo + 500-bootstrap CI + Eq. (21)
├── scripts/                          # End-to-End Runnable CLI Scripts / 端到端可执行脚本
│   ├── run_pretrain.py
│   ├── run_x_adapt.py
│   ├── run_rl_posttrain.py
│   ├── run_agentic_and_humanoid.py
│   ├── run_deployment_and_eval.py
│   └── run_all_pipelines.py
└── tests/                            # Comprehensive Pytest Suite / 单元测试与集成测试套件
    ├── test_core_models.py
    ├── test_data_and_infra.py
    ├── test_x_adapt.py
    ├── test_rl_engine.py
    └── test_agentic_humanoid_eval.py
```

---

## 2. Mathematical Mapping to Whitepaper Equations / 论文数学公式与代码映射表

| Equation / Section | Mathematical Formulation / Description | Implementation File & Symbol |
| :--- | :--- | :--- |
| **Sec. 4.2 / App. A.1** | **Wan 2.1 vs. Wan 2.2 Turbo Video VAE**: $4\times$ temporal compression; $8\times8$ spatial ($280$ tokens/frame/cam) vs. $16\times16$ spatial ($70$ tokens/frame/cam, $75\%$ token reduction). | `groot2/models/vae.py` (`FrozenVideoVAE`, `CameraViewEmbedding`) |
| **Sec. 4.3 / App. A.2** | **Dual-Path Joint Attention & Decoupled Schedules (`4v4a`, `2v4a`, `1v2a`)**: Video tokens attend to video (`Q_v, K_v, V_v`); Action/State tokens attend to `[K_v, K_a]`. Reuses cached `(K_v, V_v)` on action-only steps $k \in \{1, 3\}$. | `groot2/models/dit.py` (`DualPathJointAttention`, `AdaLNZeroModulator`) |
| **Sec. 4.4 / App. A.3** | **Joint Flow Matching & Rank-32 LoRA**: $\mathcal{L}(\theta) = \lambda_v \mathcal{L}_{\text{video}} + \lambda_a \mathcal{L}_{\text{action}}$; $W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A$. | `groot2/models/wam.py` (`GR00T2WorldActionModel`, `apply_lora_to_dit`, `merge_lora_weights`) |
| **Eq. (1)** (Sec. B.3.1) | **DexUMI Fingertip Force EMA & Jacobian Torque Projection**: $\tau_t = B^\top \sum_{i=1}^5 J_i(q_t)^\top f_{i,t}$ with $0.1\,\text{N}$ deadband. | `groot2/x_adapt/dexumi.py` |
| **Eq. (2)** (Sec. B.3.2) | **Adaptive Compliance Policy (ACP) Stiffness Modulation**: $K_{\text{eff}} = s_{\text{acp}}(\tau_t) k_p$, linear decay from $1.0$ to $s_{\min}=0.3$ over $[0.1, 0.4]\,\text{N}\cdot\text{m}$. | `groot2/x_adapt/dexumi.py` |
| **Eq. (3)** (Sec. B.3.2) | **Virtual Position Target Encoding**: $a_t = q_t + \text{clip}(K_{\text{eff}}^{-1} \tau_t, -1.0, +1.0)$. | `groot2/x_adapt/dexumi.py` |
| **Eqs. (4)–(5)** (Sec. D.4) | **Bradley-Terry Model with Virtual Tie Anchor via Minorization-Maximization (MM)**: Iterative update with $\theta_0 = 1$ until $\|\theta^{(r+1)} - \theta^{(r)}\|_\infty < 10^{-9}$. | `groot2/evaluation/gear_arena.py` |
| **Eq. (6)** (Sec. D.4) | **Centered Elo Rating Scale**: $\text{Elo}_i = 1500 + \frac{400}{\ln 10}\left(\ln \theta_i - \frac{1}{P}\sum_{k=1}^P \ln \theta_k\right)$. | `groot2/evaluation/gear_arena.py` |
| **Eq. (7)** (Sec. D.4) | **Task-Normalized Pairwise Match Weight**: $w_m = \frac{1}{N_{p,q,t} \cdot T_{p,q}}$ (dropping `0-0` double-failure ties). | `groot2/evaluation/gear_arena.py` |
| **Eq. (8)** (Sec. D.4) | **Expected Pairwise Win Probability**: $P(A > B) = \frac{1}{1 + 10^{(\text{Elo}_B - \text{Elo}_A)/400}}$. | `groot2/evaluation/gear_arena.py` |
| **Eq. (9)** (Sec. B.3.3) | **WAM-Native Inpainting via Feathered Green-Mask Corruption**: $\tilde{x} = x + \alpha \odot (c(x) - x)$, where $\alpha = G_\sigma * M_t \in [0, 1]$. | `groot2/x_adapt/dexumi.py` |
| **Eq. (10)** (Sec. 6.1.1) | **Clean Data & Noise Estimates from Flow Velocity**: $\hat{a}_{\text{data},t}^{(k)} = a_t^{(k)} - \sigma_k v_\theta^{(k)}$, $\hat{\varepsilon}_t^{(k)} = a_t^{(k)} + (1-\sigma_k) v_\theta^{(k)}$. | `groot2/rl/grpo_cps.py` |
| **Eq. (11)** (Sec. 6.1.1) | **Coefficients-Preserving Sampling (CPS)**: $\mu_{\theta,t,k} = (1-\sigma_{k+1})\hat{a}_{\text{data},t}^{(k)} + \sigma_{k+1}\cos(\eta\pi/2)\hat{\varepsilon}_t^{(k)}$, $s_k = \text{clip}(\sigma_{k+1}\sin(\eta\pi/2), s_{\min}, s_{\max})$ on executed horizon $H_e$. | `groot2/rl/grpo_cps.py` |
| **Eqs. (12)–(14)** (Sec. 6.1.1) | **Persistent Context Memory & Leave-One-Out Advantage**: $b_{g,i} = \frac{h_g m_g + \sum_{j \neq i} R_{g,j}}{h_g + N_g - 1}$, length-normalized $\hat{A}_{g,i,t} = c \frac{A_{g,i}}{T_{g,i}}$, EMA update $m_g \leftarrow 0.25 \mu_g + 0.75 m_g$. | `groot2/rl/grpo_cps.py` |
| **Eq. (15)** (Sec. 6.1.1) | **Clipped Transition-Level Surrogate on Joint Passes $K_{\text{joint}} = \{0, 2\}$**: PPO/GRPO ratio on detached latents $\text{sg}(a_t^{(k)}, z_t^{(k)})$ + L2 anchor $\beta \|\theta - \theta_{\text{pre}}\|_2^2$. | `groot2/rl/grpo_cps.py` |
| **Eq. (16)** (Sec. F.1.1) | **GRPO-Induced Self-Imitation**: $\mathcal{L}_{\text{SI}}(\theta) = \lambda_v \mathcal{L}_{\text{video}}(\theta; \mathcal{D}_{\text{succ}}) + \lambda_a \mathcal{L}_{\text{action}}(\theta; \mathcal{D}_{\text{succ}})$. | `groot2/rl/self_imitation.py` |
| **Eqs. (17)–(18)** (Sec. 6.1.2) | **Online Residual SAC**: Bounded residual accumulation $o_{j+1} = \text{clip}(o_j + \gamma_{\text{res}}\delta a_j, -B, B)$, $x_j^{\text{cmd}} = x_j^{\text{GR00T2}} \oplus o_j$, and 50/50 Demo-Regularized SAC actor loss. | `groot2/rl/residual_rl.py` |
| **Eqs. (19)–(20)** (Sec. 6.3) | **DreamDojo Neural World Simulator**: Sliding context $C_{r+1} = \text{Tail}_2([C_r, F_r])$ ($N_c=2, N_f=12$) & discrete noise augmentation $\tilde{C} = (1-\sigma)C + \sigma\varepsilon$. | `groot2/rl/dreamdojo_env.py` |
| **Eq. (21)** (Sec. F.5.3) | **Sim-vs-Real Pearson Correlation & Binomial Noise Ceiling**: Empirical $r(p_{\text{sim}}, p_{\text{real}})$ vs. finite-sample binomial noise ceiling $R_{\text{ceiling}}(N_{\text{sim}}, N_{\text{real}})$. | `groot2/evaluation/gear_arena.py` |

---

## 3. Installation / 环境安装

Clone the repository and install the dependencies:

克隆本仓库并完成环境依赖安装：

```bash
git clone https://github.com/<your-username>/GR00T2.git
cd GR00T2

# Install dependencies / 安装核心依赖
pip install -r requirements.txt

# Install groot2 in editable mode & CLI tools / 以可编辑模式安装包与命令行入口
pip install -e .
```

---

## 4. Quick Start & Running All Pipelines / 快速开始与全流程运行指令

All scripts default to the `"tiny"` scale preset so they can run immediately on CPU or a single consumer GPU in seconds, while supporting `--preset 2B` or `--preset turbo` for full-scale multi-GPU cluster runs.

所有脚本默认使用 `"tiny"` 轻量预设，可在数秒内在单机 CPU 或单张 GPU 上跑通全流程验证；在远程多卡 GPU 集群上只需传入 `--preset 2B` 或 `--preset turbo` 即可启动完整 2B 规模训练与推理。

### 4.1 Master Smoke Pass (Run Everything at Once / 一键运行全流程验证)

```bash
python -m groot2.scripts.run_all_pipelines
```

### 4.2 3-Stage Pretraining & Rank-32 LoRA Post-Training / 三阶段预训练与 LoRA 微调

```bash
# Local / single-GPU verification (tiny preset)
python -m groot2.scripts.run_pretrain --preset tiny --steps-per-stage 3

# Full 2B scale on a remote GPU server
python -m groot2.scripts.run_pretrain --preset 2B --device cuda --steps-per-stage 1000
```

### 4.3 X-Adapt Cross-Embodiment Adaptation Suite / 跨本体迁移全流程

Runs: (1) Palm-Box 22-DoF Sharpa + 7-DoF Arm IK retargeting, (2) Gripper UMI $\to$ YAM fisheye-to-pinhole warping & $0.6:0.4$ co-training, (3) DexUMI Eqs. (1)–(3) ACP & Eq. (9) WAM-native green-screen inpainting, and (4) Human-to-Sim V2D + CHORD + perturbation SFT harvesting:

```bash
python -m groot2.scripts.run_x_adapt
```

### 4.4 RL Post-Training in DreamDojo Neural World Simulator / 强化学习后训练

Runs: (1) Direct RL with CPS & Context-Memory GRPO (Eqs. 10–15), (2) GRPO-Induced Self-Imitation (Eq. 16), and (3) Online Residual SAC (Eqs. 17–18) inside DreamDojo (Eqs. 19–20):

```bash
python -m groot2.scripts.run_rl_posttrain
```

### 4.5 Agentic System 2 & Unitree G1 Humanoid Loco-Manipulation / 智能体规划与人形全身控制

Runs: (1) Agentic MCP Server + Code-as-Policies + ASPIRE + Visual Steering (Magenta/Cyan Disc/Cross overlays), and (2) Unitree G1 S2-S1-S0 whole-body loco-manipulation (GR00T 2 Turbo @ 1 Hz + SONIC @ 50 Hz + PD @ 1000 Hz) + CMA-ES Real-to-Sim calibration:

```bash
python -m groot2.scripts.run_agentic_and_humanoid
```

### 4.6 Real-Time Deployment, RTC, Phase Retiming & GearArena Evaluation / 实时部署与评测排行榜

Runs: (1) Client-Server policy serving with `2v4a`/`1v2a` K/V cache reuse, (2) Noisy-Prefix RTC splicing & third-difference jerk reduction, (3) Phase-Conditioned Action Chunk Retiming ($1.5\times\text{–}3.0\times$ speedup), and (4) GearArena Bradley-Terry MM Elo leaderboard (Eqs. 4–8) + 500-resample bootstrap CI + Sim-vs-Real noise ceiling (Eq. 21):

```bash
python -m groot2.scripts.run_deployment_and_eval
```

---

## 5. Running the Test Suite / 运行完整单元测试套件

All 30 unit and integration tests are verified and passing 100%:

```bash
# Run pytest / 运行所有单元测试
pytest tests -v

# Or run the installed CLI verification command / 或直接运行一键验证命令
groot2-verify-all
```
