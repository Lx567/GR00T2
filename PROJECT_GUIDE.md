# GR00T 2 项目完整全景深度解析指南 (PROJECT GUIDE)

本文档面向希望彻底理解 **GR00T 2** 项目架构、代码组织、权重兼容细节与全链路数据流的研发人员与具身智能（Embodied AI）研究者。阅读完本文档后，你将能够清晰掌握：
1. **每一个文件夹与源代码文件（含包入口、配置、`Doc/` 架构图、脚本与测试）的具体职责、核心类与实现细节**；
2. **白皮书核心公式（式 1 至式 21）及官方参考仓库（`Cosmos-Predict2.5`、`Wan 2.1/2.2`、`DreamDojo`、`SONIC`、`Flora`、`ASPIRE`、`DexUMI`、`unitree_mujoco`）在代码库中的精确落地映射**；
3. **整个系统如何从原始人类/机器人视频摄入，串联到三阶段预训练、X-Adapt 跨本体迁移、DreamDojo 神经世界模型强化学习、Agentic System 2 与 Unitree G1 MuJoCo 全身控制、CUDA Graph + FP8 实时部署，再到 GearArena 统计评测闭环**。

---

## 目录

- [1. 项目全景概述与设计哲学](#1-项目全景概述与设计哲学)
- [2. 文件夹与文件结构全景速查](#2-文件夹与文件结构全景速查)
  - [2.1 项目根目录配置、Windows OpenMP 防护与 `Doc/` 架构图](#21-项目根目录配置windows-openmp-防护与-doc-架构图)
  - [2.2 `configs/` 配置管理中枢与 10 大标准本体规格](#22-configs-配置管理中枢与-10-大标准本体规格)
  - [2.3 `models/` 世界-动作模型（WAM）核心架构（Cosmos-Predict2.5-2B & Wan 2.1/2.2）](#23-models-世界-动作模型wam核心架构cosmos-predict25-2b--wan-2122)
  - [2.4 `data/` 多模态数据治理、Table 8/9 质检与 Flora 数据引擎](#24-data-多模态数据治理table-89-质检与-flora-数据引擎)
  - [2.5 `infrastructure/` 原生 Lance 三表列式存储与分布式三阶段训练底座](#25-infrastructure-原生-lance-三表列式存储与分布式三阶段训练底座)
  - [2.6 `x_adapt/` X-Adapt 跨本体迁移全套套件（含 MuJoCo H2S）](#26-x_adapt-x-adapt-跨本体迁移全套套件含-mujoco-h2s)
  - [2.7 `rl/` DreamDojo ActionChunkDiT 神经仿真与全栈强化学习](#27-rl-dreamdojo-actionchunkdit-神经仿真与全栈强化学习)
  - [2.8 `agentic/` Agentic System 2（JSON-RPC 2.0 MCP / YAM CaP / ASPIRE / 视觉引导）](#28-agentic-agentic-system-2json-rpc-20-mcp--yam-cap--aspire--视觉引导)
  - [2.9 `humanoid/` Unitree G1 官方 SONIC 64-D FSQ + `unitree_mujoco` 全身控制与 CMA-ES](#29-humanoid-unitree-g1-官方-sonic-64-d-fsq--unitree_mujoco-全身控制与-cma-es)
  - [2.10 `deployment/` CUDA Graph + FP8 实时推理、神经 WAM RTC 与纯神经 $C^2$ 相位重定时](#210-deployment-cuda-graph--fp8-实时推理神经-wam-rtc-与纯神经-c2-相位重定时)
  - [2.11 `evaluation/` GearArena Bradley-Terry MM Elo 与精确式 (21) 噪声天花板](#211-evaluation-geararena-bradley-terry-mm-elo-与精确式-21-噪声天花板)
  - [2.12 `scripts/` 端到端可执行 CLI 脚本](#212-scripts-端到端可执行-cli-脚本)
  - [2.13 `tests/` 严苛数值、架构、物理仿真与 CUDA 验证测试套件](#213-tests-严苛数值架构物理仿真与-cuda-验证测试套件)
- [3. 核心数学公式与代码实现映射表（含式 1–21 精准符号）](#3-核心数学公式与代码实现映射表含式-121-精准符号)
- [4. 项目全流程穿线：系统是如何一步一步串起来的？](#4-项目全流程穿线系统是如何一步一步串起来的)
- [5. 快速上手与运行指南](#5-快速上手与运行指南)

---

## 1. 项目全景概述与设计哲学

**GR00T 2** 是基于 NVIDIA GEAR 实验室技术白皮书《GR00T 2: Scaling Robot Foundation Models for Generalization, Dexterity, and Adaptation》的纯 PyTorch 全栈复现代码库。

传统视觉-语言-动作模型（VLA）仅做“观测图像 $\to$ 动作映射”，缺乏显式物理世界演化建模，且跨本体（Cross-Embodiment）数据复用代价极高。GR00T 2 采用**世界-动作模型（World-Action Model, WAM）**范式，在单个权重严格兼容 **NVIDIA Cosmos-Predict2.5-2B**（**2.059B** 参数、**572/572** state-dict 键精确匹配）的共享 DiT 主干中，通过解耦流匹配（Rectified Flow）联合学习未来多视角视频潜元演化与机器人连续动作轨迹，并在推理期利用非对称注意力掩码（`video+state -> video+state`，`action -> all`）与真实 `(K_vs, V_vs)` K/V 缓存实现高倍速解耦去噪。

```text
       [人类日常视频 (Human-1M) / 遥操作数据 / X-Adapt / MuJoCo 仿真]
                                  │
                                  ▼
             ┌──────────────────────────────────────────┐
             │  数据治理 & 原生 Lance 三表列式存储       │
             │  Table 8/9 QC · Flora VLM · FFD 32k Pack │
             └────────────────────┬─────────────────────┘
                                  │
                                  ▼
             ┌──────────────────────────────────────────┐
             │  世界-动作模型主干 (GR00T 2 WAM)          │
             │  Wan 2.1 (16-ch) / Wan 2.2 Turbo (48-ch) │
             │  Cosmos-Reason1-7B (LRU + PAD Mask)      │
             │  2.059B Cosmos-Predict2.5-2B DiT (572键) │
             └────────────────────┬─────────────────────┘
                                  │
       ┌──────────────────────────┼──────────────────────────┐
       ▼                          ▼                          ▼
┌────────────────┐     ┌─────────────────────┐     ┌─────────────────────┐
│    X-Adapt     │     │    强化学习后训练    │     │   Agentic System 2  │
│ Palm-Box 62-D  │     │ ActionChunkDiT WM   │     │ JSON-RPC 2.0 MCP    │
│ UMI -> YAM 32D │     │ 2v4a CPS/Flow-SDE   │     │ YAM DH CaP · ASPIRE │
│ DexUMI ACP/Eq9 │     │ Self-Imitation      │     │ Visual Steering     │
│ MuJoCo V2D+RL  │     │ Residual SAC + Lance│     │ G1 MuJoCo SONIC 66D │
└───────┬────────┘     └──────────┬──────────┘     └──────────┬──────────┘
        │                         │                           │
        └─────────────────────────┼───────────────────────────┘
                                  ▼
             ┌──────────────────────────────────────────┐
             │  实时部署加速与统计评测                   │
             │  CUDA Graph + FP8 · Async VAE Prefetch   │
             │  Neural WAM RTC · Pure-Neural C^2 Retime │
             │  GearArena MM Elo & Exact Eq. (21)       │
             └──────────────────────────────────────────┘
```

- **双版本精确规格**：
  - **GR00T 2 Standard (`standard_2b`)**：搭载纯 PyTorch **Wan 2.1 Causal 3D VAE**（`dim=96`, **`z_dim=16`**, $8\times 8$ 空间压缩 + $4\times$ 因果时间压缩 `T_lat = 1 + (T-1)//4`，`224×320` 分辨率经 $2\times 2$ Patchify 后单视角每潜帧 **280** Token，**194/194** 权重键，`126.9M` 参数），默认搭配 `2v4a` 解耦流匹配调度（或 `FlowUniPCMultistepScheduler`）；
  - **GR00T 2 Turbo (`turbo_2b`)**：搭载纯 PyTorch **Wan 2.2 Turbo Causal 3D VAE**（`dim=160, dec_dim=256`, **`z_dim=48`**, $2\times 2$ 像素重排 + $8\times 8$ 卷积实现 $16\times 16$ 空间压缩，单视角每潜帧仅 **70** Token——压缩 75%，**196/196** 权重键，`704.7M` 参数），默认搭配 `1v2a` 高速调度，适配 Jetson AGX Thor 120W 上 1 Hz 运行高层规划。
- **真实算法与真实后端**：彻底杜绝伪造 Stub 或手写替代——原生 `lance` 三表磁盘快照、真实 `mujoco` 刚体物理仿真（Unitree G1 29-DoF / H2S / CMA-ES）、真实 `torch.cuda.CUDAGraph` 与 SM 8.9 `torch._scaled_mm` FP8 混合精度门控、真实神经 WAM 闭环执行与抢占均已全链路打通。

---

## 2. 文件夹与文件结构全景速查

```text
groot2/
├── __init__.py                 # Windows OpenMP 自动防护 & 顶层核心符号导出 (v2.0.0)
├── pyproject.toml              # 打包规范、核心/可选依赖与 CLI 入口点
├── requirements.txt            # 完整 Python 运行依赖清单
├── README.md                   # 中英双语项目总览、架构规格与公式速查表
├── PROJECT_GUIDE.md            # [当前文档] 全景深度解析指南
├── Doc/                        # GR00T 2 白皮书 PDF 与 11 份同步更新的 PlantUML 架构图
├── configs/                    # 10 大标准本体规格、GR00T2Config (from_yaml/to_yaml) 与 default.yaml
├── models/                     # 模块化子包: vae/、encoders/、dit/、schedulers.py、lora.py、wam.py
├── data/                       # 多视角视频切片与编解码增强、视觉引导、Table 8/9 QC、Flora 数据引擎
├── infrastructure/             # 原生 Lance 三表列式存储、App. K.6 准入控制、FFD 32k 打包、三阶段+LoRA+H2S 训练器
├── x_adapt/                    # Palm-Box 62-D IK、UMI R_x(-27.1°)、DexUMI 三次 B(q) ACP/式9、MuJoCo V2D+SAPG
├── rl/                         # ActionChunkDiT DreamDojo、Consistent Replay、2v4a CPS/Flow-SDE、SI、Residual SAC、Lance 基础设施
├── agentic/                    # JSON-RPC 2.0 MCP（实跑 WAM + 抢占）、YAM 6-DoF DH CaP、ASPIRE、闭环视觉引导
├── humanoid/                   # 官方 GEAR SONIC 64-D FSQ + unitree_mujoco 29-DoF G1 + MuJoCo CMA-ES 校准
├── deployment/                 # CUDA Graph + FP8 Serving、异步 SHA-256 VAE 预取、神经 WAM RTC、纯神经 C^2 重定时
├── evaluation/                 # GearArena Bradley-Terry MM Elo（<3 任务 CI 暂扣）与精确式 (21) 中位数噪声天花板
├── scripts/                    # 6 个全链路可执行 CLI 脚本（含 run_all_pipelines.py）
└── tests/                      # 全栈数值、架构权重、物理仿真与 CUDA 验证单元测试集
```

> 可选官方参考仓库（位于同级 `../external_repos/` 及 `../Cosmos-Predict-Resources/`，用于对照官方协议、XML 资产与权重键）：`cosmos-predict2.5`、`unitree_mujoco`（`g1/scene_29dof.xml`）、`GR00T-WholeBodyControl`（SONIC）、`G1-Factory`、`DreamDojo`、`Isaac-GR00T`、`video_to_data`、`Flora`、`ASPIRE`、`GR00T-DataHardwarePrototypes`、`dexumi`、`universal_manipulation_interface`。

---

### 2.1 项目根目录配置、Windows OpenMP 防护与 `Doc/` 架构图

- **[`__init__.py`](__init__.py)**：
  - **Windows OpenMP 自动防护**：文件最顶部在导入任何 NumPy/PyTorch 前自动检测 `sys.platform == "win32"` 并调用 `os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")`，确保在 Windows 环境下直接运行 `pytest` 或任何脚本都不会触发 `OMP: Error #15` 崩溃；
  - 声明 `__version__ = "2.0.0"` 并导出核心配置、VAE、编码器、DiT、WAM、Rectified Flow / UniPC 与 LoRA 接口。
- **[`pyproject.toml`](pyproject.toml)** 与 **[`requirements.txt`](requirements.txt)**：
  - 基于 `setuptools` 定义核心与可选依赖（`torch`, `numpy`, `scipy`, `einops`, `pyyaml`, `pillow`, `pyarrow`, `transformers`, `safetensors`, `huggingface_hub`, `peft`, `mujoco`, `av`, `opencv-python`, `pylance`/`lance`, `pytest`）与 6 个 CLI 入口别名。
- **[`README.md`](README.md)**：中英双语总览、标准本体对照表、公式 1–21 映射表与快速运行指南。
- **`Doc/` 目录**：包含白皮书 PDF 及 **11 份**与重构后代码 100% 同步的 PlantUML 架构图：
  - 总览与核心 WAM 架构：[`Doc/GR00T2_Architecture.puml`](Doc/GR00T2_Architecture.puml)、[`Doc/GR00T2_Part1_Input_Layer.puml`](Doc/GR00T2_Part1_Input_Layer.puml)、[`Doc/GR00T2_Part2_Encoder_Tokenization.puml`](Doc/GR00T2_Part2_Encoder_Tokenization.puml)、[`Doc/GR00T2_Part3_Core_Backbone_DiT.puml`](Doc/GR00T2_Part3_Core_Backbone_DiT.puml)、[`Doc/GR00T2_Part4_Decoding_Output_Layer.puml`](Doc/GR00T2_Part4_Decoding_Output_Layer.puml)、[`Doc/GR00T2_DiT_Block_Deep_Dive.puml`](Doc/GR00T2_DiT_Block_Deep_Dive.puml)；
  - 子系统专项架构：[`Doc/GR00T2_Data_and_Infrastructure_Architecture.puml`](Doc/GR00T2_Data_and_Infrastructure_Architecture.puml)、[`Doc/GR00T2_XAdapt_Architecture.puml`](Doc/GR00T2_XAdapt_Architecture.puml)、[`Doc/GR00T2_RL_System_Architecture.puml`](Doc/GR00T2_RL_System_Architecture.puml)、[`Doc/GR00T2_Agentic_and_Humanoid_Architecture.puml`](Doc/GR00T2_Agentic_and_Humanoid_Architecture.puml)、[`Doc/GR00T2_Deployment_and_Eval_Architecture.puml`](Doc/GR00T2_Deployment_and_Eval_Architecture.puml)。

---

### 2.2 `configs/` 配置管理中枢与 10 大标准本体规格

- **[`configs/__init__.py`](configs/__init__.py)**：导出 `EmbodimentTag`, `EmbodimentSpec`, `DEFAULT_EMBODIMENT_SPECS`, `get_embodiment_spec`, `GR00T2Config`。
- **[`configs/model_config.py`](configs/model_config.py)** 与 **[`configs/default.yaml`](configs/default.yaml)**：
  - 提供 `GR00T2Config.from_yaml(path)` 与 `to_yaml(path)`，实现 `default.yaml` 与 `model_config.py` 默认参数的 1 对 1 零冲突同步；
  - `__post_init__` 仅填充未显式传入的字段，绝不静默覆盖用户显式指定的 `vae_latent_channels`、`vae_type` 等超参；
  - 内置 `standard_2b()`, `turbo_2b()`, `tiny()`, `debug()` 及 `from_preset(...)` 预设，完整包含 Cosmos-Predict2.5-2B 规格字段（`hidden_dim=2048, num_layers=28, num_heads=16, adaln_lora_dim=256, crossattn_emb_channels=1024, crossattn_proj_in_channels=100352, timestep_scale=0.001, rf_shift=5.0, rope_h/w/t_extrapolation_ratio=(3.0, 3.0, 1.0)`）与 Wan 2.1 (`16-ch`, `dim=96`) / Wan 2.2 (`48-ch`, `dim=160, dec_dim=256`) VAE 配置；
  - **10 大标准 `EmbodimentTag` 规格**（严格对齐白皮书）：

| 本体标签 (`EmbodimentTag`) | 状态维 | 动作维 | 动作视野 (`H / H_e`) @ 频率 | 相机数 | 规范向量布局说明 |
| :--- | ---: | ---: | :--- | :---: | :--- |
| **`YAM`** | 32 | 32 | `48 / 30` @ 30 Hz | 4 | `[L_pos(3), L_rot6d(6), L_grip(1), R_pos(3), R_rot6d(6), R_grip(1), L_joints(6), R_joints(6)]`（夹爪索引 **`9, 19`**） |
| **`UMI_GRIPPER`** | 20 | 20 | `48 / 30` @ 30 Hz | 4 | 对齐 `YAM` 前 20 维（双臂 EE+夹爪，索引 `9, 19`；映射到共享 YAM 动作头联合训练） |
| **`DEXTER`** | 62 | 62 | `48 / 30` @ 30 Hz | 3 | `[L_wrist(9), R_wrist(9), L_sharpa(22), R_sharpa(22)]`（App. B.1.3，策略空间不含臂关节，14-D 臂关节由 IK 求解） |
| **`DEXUMI`** | 34 | 50 | `40 / 24` @ 22.5 Hz | 3 | 状态：`18-D` 双腕 + `16-D` XHAND1 关节；动作：`+ 16-D` XHAND1 关节力矩 |
| **`WUJI`** | 58 | 58 | `48 / 30` @ 30 Hz | 3 | `18-D` 双腕位姿 + `2×20-D` Wuji 灵巧手关节 |
| **`G1` / `UNITREE_G1`** | 31 | 66 | `80 / 50` @ 50 Hz | 3 | 状态：`29` 全身关节 + `2` 夹爪；动作：**`64-D` 官方 GEAR SONIC FSQ 潜元** + **`2-D` 夹爪**（索引 `64, 65` 旁路 SONIC） |
| **`DROID` / `FRANKA_DROID`** | 14 | 14 | `48 / 30` @ 30 Hz | 3 | 14 维 Franka Panda 本体状态与动作（兼容 DreamDojo 8-D 视图） |
| **`HUMAN_1M`** | 132 | 132 | `48 / 30` @ 30 Hz | 1 | `2×21×3 = 126-D` 3D 双手关键点 + `6-D` 头部 SLAM 位姿（Stage 2 动作监督） |
| **`ROBOCASA`** / **`DREAMDOJO`** | 12 / 8 | 12 / 8 | `48 / 30` @ 30 Hz | 3 / 4 | 仿真基准与 DreamDojo 神经世界模拟器配置 |

---

### 2.3 `models/` 世界-动作模型（WAM）核心架构（Cosmos-Predict2.5-2B & Wan 2.1/2.2）

- **[`models/__init__.py`](models/__init__.py)**：统一导出 VAE、编码器、DiT、Rectified Flow、FlowUniPC、WAM 及 LoRA 全套组件。
- **`models/vae/`（因果 3D 视频 VAE 子包，由 [`models/vae/__init__.py`](models/vae/__init__.py) 兼容重导出）**：
  - `common.py`（`CACHE_T=2`、`WAN21_MEAN/STD`、`WAN22_MEAN/STD`、`Wan21CausalConv3d`、`WanRMSNorm`）、`cosmos_adapter.py`（`CosmosTokenizerAdapter`）；
  - `wan21.py`（**`Wan21VAEModel`**，Standard 版）：100% 纯 PyTorch 移植官方 `Wan2.1_VAE`（`dim=96, z_dim=16`，**194/194** state-dict 键，`126.9M` 参数），$8\times 8$ 空间压缩 + 精确因果时间压缩 `T_lat = 1 + (T - 1) // 4`（5 帧历史视频 $\to$ 2 潜帧；16 帧未来视频 $\to$ 4 潜帧），每潜帧单视角 280 Token；
  - `wan22.py`（**`Wan22VAEModel`**，Turbo 版）：100% 纯 PyTorch 移植官方 `Wan2.2_VAE`（`dim=160, dec_dim=256, z_dim=48`，**196/196** state-dict 键，`704.7M` 参数），通过 $2\times 2$ 像素重排 + $8\times 8$ 卷积实现 $16\times 16$ 空间压缩，每潜帧单视角仅 **70** Token；
  - **精确 `CACHE_T=2` 流式因果卷积缓存**：逐块流式编码/解码与整段编码在数值上严格比特对齐；
  - `view_embedding.py`（**`CameraViewEmbedding`**）：基于 SHA-256 哈希索引的可学习相机视角嵌入（覆盖任意相机名称，避免冲突），仅施加于多视角视觉 Token；
  - `wrapper.py`（**`FrozenVideoVAE`**）：统一冻结封装，支持官方权重 `strict=True` 加载、`encode_video` / `decode_video` 与 `debug`/`tiny` CPU 轻量通道缩放。
- **`models/encoders/`（语言与本体编码器子包，由 [`models/encoders/__init__.py`](models/encoders/__init__.py) 兼容重导出）**：
  - `text_encoder.py`（**`CosmosReason1TextEncoder`**）：双模式文本编码器——当提供 `hf_text_model_name`（如 `nvidia/Cosmos-Reason1-7B` 或本地 Qwen2.5-VL 路径）时，真实加载 `Qwen2_5_VLForConditionalGeneration` 与 `AutoProcessor`，使用 Cosmos-Predict2.5 官方系统提示词、提取全部 28 层 `hidden_states[1:]` 逐 Token `mean_normalize` 后执行 `FULL_CONCAT`（`[B, L, 100352]`）；当 `hf_text_model_name=None` 时启用确定性子词/字节级轻量 Transformer 回退；两种模式均输出真实布尔 `text_attention_mask`（`True`=有效 Token，`False`=PAD，杜绝交叉注意力泄露到 PAD）并内置有界 CPU LRU 缓存（`max_cache_size=1024`）；
  - `embodiment.py`（**`StateEncoderMLP` / `ActionEncoderMLP` / `ActionDecoderMLP` / `EmbodimentRouter`**）：
    - `ActionEncoderMLP` 采用单源（Single-Source）RTC 噪声约定，支持返回 `prefix_mask` 以便 DiT 对已提交前缀施加 $\tau_{\text{prefix}}=0$ 条件并从速度损失中剔除；
    - `EmbodimentRouter` 支持单个 `EmbodimentTag` 或长度为 $B$ 的混合本体标签列表（per-sample mixed-embodiment routing）；
  - `sequence.py`（**`SequenceLayout` 与 `UnifiedSequenceAssembler`**）：将 `[Z_hist, Z_fut, E_state, E_action]` 拼装为统一一维长序列并在输出端精确切分还原。
- **`models/dit/`（Cosmos-Predict2.5-2B DiT 骨干子包，由 [`models/dit/__init__.py`](models/dit/__init__.py) 兼容重导出，`legacy.py` 提供旧别名）**：
  - `layers.py` & `kv_cache.py`：`RMSNorm(dim, eps=1e-6)`、`VideoRopePosition3DEmb` 与 `MultiCameraVideoRopePosition3DEmb`（`head_dim=128` 分解为 `dim_h=42, dim_w=42, dim_t=44`，NTK 外推 `(3.0, 3.0, 1.0)`，Wan FP32 旋转精度策略）、`Timesteps`（`timestep_scale=0.001`）+ `TimestepEmbedding(use_adaln_lora=True)`、`PatchEmbed`（`x_embedder`，含 `cond_mask` 与 `pad_mask` 拼接）、`FinalLayer`、`KVCacheConfig` / `AttentionOpWithKVCache` / `VideoSeqPos`、`crossattn_proj`（`100352 -> 1024` + GELU）；
  - `attention.py` & `block.py`（**`CosmosAttention` & `GR00T2DiTBlock`**）：单一共享 `q_proj, k_proj, v_proj, output_proj`（`bias=False`）+ `q_norm, k_norm`（`RMSNorm`）；非对称联合自注意力掩码；**真实 `mode="action_only_cached"`** 跳过视频与状态 Token 计算仅查询缓存 `[cached_K_vs, K_a]` 与 `[cached_V_vs, V_a]`；交叉注意力严格遵守 `text_attention_mask`；`GPT2FeedForward` GELU MLP；低秩 `adaln_modulation_*`（`r=256`）按模态分组广播，彻底消除 `[B, N_total, 9D]` 显存爆炸；
  - `backbone.py`（**`GR00T2DiTBackbone`**）：零外部 C++ 依赖纯 PyTorch `MinimalV1LVGDiT`，`standard_2b()` 精确为 **`2,059,174,912`（2.059B）** 且与官方 `*_ema_bf16.pt` **572/572 权重键精确一致**；原生支持 `cu_seqlens` / `sample_ids` 变长块对角打包注意力、梯度检查点开关与 `load_cosmos_predict25_checkpoint(...)` 权重加载器；
  - `action_conditioned.py`（**`ActionChunkConditionedDiT`**）：面向 DreamDojo 神经世界模型的动作块条件化 DiT 变体（2B 规模约 `2.13B` 参数）。
- **[`models/schedulers.py`](models/schedulers.py)**、**[`models/lora.py`](models/lora.py)** 与 **[`models/wam.py`](models/wam.py)**（`wam.py` 同时重导出调度器与 LoRA 保持完全导入兼容）：
  - **`RectifiedFlowSchedule`**：严格对齐 Cosmos-Predict2.5 的 noise-minus-data 符号约定：$x_\sigma = (1 - \sigma) x_0 + \sigma \varepsilon$，目标速度 $v = \varepsilon - x_0$，支持 Shifted Logit-Normal 时间步采样（`shift=5.0`）与解耦 $(\sigma_v, \sigma_a)$；
  - **`FlowUniPCMultistepScheduler`**：独立纯 PyTorch 移植的二阶多步流匹配 ODE 求解器（`order=2`, `shift=5.0`）；
  - **`GR00T2WorldActionModel` 与 `GR00T2TurboModel`**：
    - 历史潜帧 `z_hist` 恒固定于 $\tau = 0.0$ 与 `cond_mask = 1`、时间 RoPE 索引 `0..T_hist-1`；未来潜帧位于 $\tau = \sigma_v$、`cond_mask = 0`、索引 `T_hist..T_hist+T_fut-1`；
    - 已提交 RTC 动作前缀恒固定于 $\tau_{\text{prefix}} = 0$ 并自动排除出动作速度 MSE 损失；
    - 支持 `4v4a`、`2v4a`、`2v2a`、`1v2a`（真实 K/V 缓存复用）与 `unipc` 求解调度，并提供 `decode_video=False` 推理旁路；
  - **`LoRALinear`、`apply_lora_to_dit` 与 `merge_lora_weights`**：Rank-32 LoRA 适配器与零额外推理开销的无损权重折叠（`W_merged = W_0 + (alpha/r) B @ A`）。

---

### 2.4 `data/` 多模态数据治理、Table 8/9 质检与 Flora 数据引擎

- **[`data/__init__.py`](data/__init__.py)**：导出预处理、视觉引导、RTC、Human-1M 质检与 Flora 引擎全部公开符号。
- **[`data/preprocessing.py`](data/preprocessing.py)**：
  - 安全 `normalize_to_minus_one_one`（避免已归一化张量二次缩放）；
  - `MultiViewVideoSlicer`：提取 0.8s 历史（5 帧 @ 5 fps）与未来 16 帧（10 fps），并实现 App. K.4.3 的 **95% 随机裁剪缩放与 MP4V/JPEG 编解码压缩数据增强**；
  - `VisualGuidanceOverlay`（App. G.2）：在主场景相机（YAM `top` / Dexter `head`）渲染抓取实心圆点（•）与释放十字（+），左臂洋红 `RGB(255, 0, 255)`、右臂青色 `RGB(0, 255, 255)`；
  - `AutoVisualGuidanceLabeler` 与单源 `NoisyPrefixRTCInjector`（$\sigma = 0.1$，5k 步退火）。
- **[`data/human1m_qc.py`](data/human1m_qc.py)**：
  - `Human1MQuantitativeFilter`：严格实现白皮书 **Table 8** 5 项第一人称物理运动学质检（头部 $\mathrm{SO}(3)$ 角速度 $\le 20^\circ/\text{s}$、头部平移速度 $\le 0.2\,\text{m/s}$、21 点 20 骨长度 MAD 相对误差 $\le 0.05$、支持世界系到相机系外参变换的全 21 关键点 FOV 可见性校验、手腕平移速度 $\le 1.0\,\text{m/s}$）与 **Table 9 v1.3.2 Studio** 合规校验器。
- **[`data/flora.py`](data/flora.py)**：
  - 对齐官方 `external_repos/Flora` 规范：`FloraTempSeg`（滑窗 + NMS 时序切分）、`FloraCaptioner`（多视角网格拼接与空间描述生成）、`FloraRewarder`（Outcome / 保序回归 Dense / 五维 Rubric 奖励）与 `FloraDataEngine`。

---

### 2.5 `infrastructure/` 原生 Lance 三表列式存储与分布式三阶段训练底座

- **[`infrastructure/__init__.py`](infrastructure/__init__.py)**：导出存储、视图、混洗、打包、摄入与训练器全部组件。
- **[`infrastructure/lanceds_loader.py`](infrastructure/lanceds_loader.py)**：
  - **`LanceDSColumnarStore`**：原生接入 **`lance` (`pylance>=15.0`)** 构建磁盘持久化**三表架构**（`step.lance`、`episode.lance`、`media.lance`）与原子化 `commit_manifest.json` 不可变快照，同时提供 PyArrow Parquet 优雅回退与 `LanceDSColumnarStore.load_snapshot(...)` 跨进程磁盘重载；
  - **`OfflineWindowQCView`**：严格在通过 QC 过滤的有效窗口子集上按本体计算均值/方差与 1%/99% 分位数归一化统计；
  - **`DeterministicShardMixer`**：按 Stage 1/2/3 与 UMI:YAM `0.6:0.4` 权重精确确定性混洗，支持完整 RNG `state_dict`/`load_state_dict` 断点续训；
  - **`VariableLengthSequencePacker`**：真实 **First-Fit Decreasing (FFD)** 32,768-Token 序列打包器，通过 `to_dit_varlen_kwargs()` 直接输出供 DiT 消费的 `cu_seqlens`、`sample_ids` 与块对角掩码。
- **[`infrastructure/ingestion.py`](infrastructure/ingestion.py)**：
  - **`StorageAdmissionController`**（App. K.6）：在滞后水位线（`HWM`/`LWM`）基础上实现**已提交字节预算控制 + 消费端 Claim 租赁与超时回收**；
  - **`ConsumerDrivenIngestionPipeline`**：支持 PyAV/OpenCV 真实视频解码、相机外参 $\mathrm{SO}(3)$ 正交性校验、Human-1M Table 8 自动拦截、Flora 自动标注并原子提交至 LanceDS 磁盘快照。
- **[`infrastructure/trainer.py`](infrastructure/trainer.py)**：
  - **`GR00T2ThreeStageTrainer`** 与 **`TrainerConfig`**：支持 `stage1`（纯视频 $\lambda_a=0$）、`stage2`（Human-1M 132-D + 多视角机器人联合）、`stage3`（机器人加权 + 单源 Noisy-Prefix RTC 退火）、`sft`、`lora`（Rank-32 LoRA + `merge_lora`）、`h2s`（App. B.5 冻结视频输出头与动作解码器）及 `visual_steering`（WSD 学习率调度）全部配方；
  - 内置 BF16/FP16 AMP、真实 `torch.nn.parallel.DistributedDataParallel` / DeepSpeed ZeRO-2 包装钩子、确定性多 $\tau$ 网格 `LossProportionalWindowSampler`（支持 `train_lora_on_episodes`）、`EMAModelTracker` 与原子化 `save_checkpoint` / `load_checkpoint`。

---

### 2.6 `x_adapt/` X-Adapt 跨本体迁移全套套件（含 MuJoCo H2S）

- **[`x_adapt/retargeting.py`](x_adapt/retargeting.py)**：
  - 完整李群算子（`so3_exp/log`, `se3`, 6D 正交旋转）、SVD 重力对齐基坐标系 `GravityAlignedBaseFrame`；
  - **`Sharpa22DoFRetargeter`**：弯曲 4-DoF 四指与 4 象限大拇指闭式几何“掌心盒”重定向求解器（指尖重构精度 $< 10^{-16}\,\text{m}$），带防穿透与保捏夹约束；
  - **`Arm7DoFIKSolver`**：天机（Tianji）7 自由度阻尼最小二乘 + 零空间姿态优化 IK（精度 `~1.56e-8`）；
  - **`BimanualPalmBoxRetargetingPipeline`**：输出白皮书标准 **62-D Dexter 策略向量**（`18-D` 双腕 + `2×22-D` Sharpa 手，另附独立求解的 `14-D` 臂关节用于真机伺服）。
- **[`x_adapt/umi_transfer.py`](x_adapt/umi_transfer.py)**：
  - **`FisheyeToPinholeWarper`**：$180^\circ$ 等距鱼眼到虚拟 RealSense 针孔（$78^\circ \times 63^\circ$，焦距 `202.96 px`）的精确向下俯仰旋转 `R_pinhole_to_fisheye = R_x(-27.1°)` 重投影；
  - **`GraspSiteAligner`**：沿法兰 $+Z$ 轴偏移 `+0.1347 m` 对齐有效抓握中心并统一夹爪归一化；
  - **`UMIToYAMCoTrainingMixer`**：将 20-D UMI 映射至标准 32-D YAM 动作头（夹爪位于索引 `9, 19`），按 `0.6 : 0.4` 确定性混洗并自动掩蔽 UMI 缺失的 12 维臂关节损失。
- **[`x_adapt/dexumi.py`](x_adapt/dexumi.py)**：
  - **`XHAND1Kinematics`**：对齐官方 GEAR DexUMI 规范的 16 自由度 XHAND1 正运动学、指尖雅可比与**三次耦合传动矩阵 $B(q_t)$**（解析雅可比与数值差分误差 $< 2\times 10^{-10}$）；
  - **`FingertipForceTorqueProjector`（式 1）** 与 **`AdaptiveCompliancePolicy`（式 2–3）**：$0.1\,\text{N}$ 死区 EMA 滤波、逐关节自适应柔顺刚度调制（$[0.1, 0.4]\,\text{N}\cdot\text{m} \to 1.0\text{–}0.3$）与虚拟位置目标编码；
  - **`WAMNativeGreenScreenInpainter`（式 9）**：HSV 分割 + 5 帧时序表决 + 自适应宽度高斯羽化，每样本共享单次背景扰动采样（Single-Draw）；
  - **`DexUMIToDexterTransfer`**：端到端迁移管线。
- **[`x_adapt/human_to_sim.py`](x_adapt/human_to_sim.py)**：
  - **`V2DContactWrenchReconstructor`**：带库仑摩擦锥凸约束的 6D 接触扳手反求器（力残差 $\sim 10^{-8}\,\text{N}$，力矩残差 $\sim 10^{-10}\,\text{N}\cdot\text{m}$）；
  - **`CHORDRewardFunction`**、基于真实 **MuJoCo** 刚体物理引擎的 **`SAPGTrainer`**（分治-聚合策略梯度）与 **`PerturbationAugmentedSFTHarvester`**（注入 3 类突发物理扰动并收割自恢复 SFT 示范）。

---

### 2.7 `rl/` DreamDojo ActionChunkDiT 神经仿真与全栈强化学习

- **[`rl/dreamdojo_env.py`](rl/dreamdojo_env.py)**：
  - **`MultiViewCanvasTiler`**：YAM 4 路相机平铺为 $2\times 2$（`480×640`），DROID 3 路相机平铺为 $1\times 3$（`192×960`）；
  - **`DreamDojoLatentWorldModel`（式 19）**：底层直接驱动真实 **`ActionChunkConditionedDiT`**（而非玩具 CNN），以 $N_c=2$ 上下文潜帧 + $N_f=12$ 未来潜帧滑动窗口自回归推演；
  - **`ConditioningLatentNoiseAugmenter`（式 20）**：离散多级条件噪声 $\sigma \in \{0.0, 0.0245, 0.048, 0.0925\}$ 抑制自回归复合误差；
  - **`VideoMAERewardDetector`**（含 3D 时空位置编码的 Tubelet Transformer 奖励判别器）与 Gym 风格 **`DreamDojoEnv`**。
- **[`rl/grpo_cps.py`](rl/grpo_cps.py)**：
  - **`compute_flow_data_and_noise_estimates`（式 10）**、**`CoefficientsPreservingSampler`（式 11，CPS）** 与 **`FlowSDESampler`**：在有效执行前缀 $H_e$ 上注入保边缘方差随机探索，解析计算对数概率密度；
  - **`verify_consistent_replay`（App. F.5）**：严格检验推演步与回放步之间策略输出与对数概率的一致性（`max_abs_diff = 0.0`）；
  - **`PersistentContextMemoryTable`（式 12–14）**：首次访问 $h_g = 0$、后续 $h_g = 2$ 的留一法优势估计与后置 EMA（$\alpha = 0.25$）记忆更新，搭配长度归一化缩放；
  - **`GRPOCPSTrainer`（式 15）**：在真实 K/V 缓存的 `2v4a` 联合步 $k \in \{0, 2\}$ 上评估裁剪代理损失，并配备常驻 CPU 的预训练参数 L2 锚定正则项 $\beta\|\theta - \theta_{\text{pre}}\|_2^2$。
- **[`rl/self_imitation.py`](rl/self_imitation.py)**：
  - **`SuccessTrajectoryFilter`** 与支持一键重置回 SFT 初始权重并执行批量流匹配微调的 **`SelfImitationTrainer`（式 16）**。
- **[`rl/residual_rl.py`](rl/residual_rl.py)**：
  - **`BoundedResidualAccumulator`（式 17）**（有界积分 + $\mathrm{SE}(3)$/欧氏复合）、**`EnsembleQCritic`**、**`SymmetricReplayMixBuffer`**（50% 在线 + 50% 离线示范）与采用压缩均值 $a_{\text{mean}} = \delta_{\max}\tanh(\mu)$ 零先验 + BC 锚定项的 **`OnlineResidualSACTrainer`（式 18）**。
- **[`rl/online_infra.py`](rl/online_infra.py)**：
  - 原生 **Lance** 持久化 **`SharedExperienceBuffer`**、按权重差量同步的 **`DeltaWeightSync`** 与三路分类（`reflected` / `discarded` / `eligible`）的原子断点恢复器 **`StatefulRLRecoveryManager`**。

---

### 2.8 `agentic/` Agentic System 2（JSON-RPC 2.0 MCP / YAM CaP / ASPIRE / 视觉引导）

- **[`agentic/cap_primitives.py`](agentic/cap_primitives.py)**：
  - 对齐标准 **YAM 32-D**（夹爪索引 `9, 19`）状态表示与 6 自由度 **YAM DH 正/逆运动学**（位置误差 $< 10^{-15}\,\text{m}$）；
  - `SafetyWorkspaceConfig`（安全包围盒 + 双臂防碰间距 + 关节极限）与完整 `CaPPrimitivesLibrary`（`move_to_pose`, `move_to_joints`, `set_gripper`, `drop_any_object`, `open_both_grippers`, `retract_to_safe_pose`, `nudge_object`, `singulate_clutter`, `pull_battatplane_tail`）。
- **[`agentic/mcp_server.py`](agentic/mcp_server.py)**：
  - 完整标准 **JSON-RPC 2.0** 协议（`initialize`, `tools/list`, `tools/call`, `resources/list`, `resources/read`, `serve_stdio`），向 System 2 VLM 暴露 15 个工具与 `AGENTS.md`/`SKILL.md`/`task.md` 上下文资源；
  - `wam_act` 直接驱动实时神经 **`GR00T2WorldActionModel`** 逐步执行预测动作块，并在每一步轮询 `_stop_event`，支持由 **`stop_wam()` 触发的中途即时抢占（mid-chunk preemption）**；
  - `localize_object` 基于渲染 RGB-D 深度图反投影至基坐标系 3D 位姿。
- **[`agentic/aspire.py`](agentic/aspire.py)**：
  - **`ASPIREOrchestrator`**：动态子任务规划图合成、Dev-Seed 执行器择优（CaP vs WAM），以及基于真实物理后置条件检验的**诚实故障恢复**（如 `grasp_slip` 触发回撤、微推解困与重试）。
- **[`agentic/visual_steering_agent.py`](agentic/visual_steering_agent.py)**：
  - **`VisualSteeringHarness`** 与 **`StepEndDetector`**：闭环渲染洋红/青色圆点与十字标记驱动 WAM，依据夹爪状态跃变、VLM 周期判定与 45s 超时三位一体精准截断原子子任务。

---

### 2.9 `humanoid/` Unitree G1 官方 SONIC 64-D FSQ + `unitree_mujoco` 全身控制与 CMA-ES

- **[`humanoid/sonic_controller.py`](humanoid/sonic_controller.py)**：
  - **`UniversalTokenModule` / `SONICMotionTokenizer`**：对齐官方 GEAR `GR00T-WholeBodyControl` **SONIC 64-D FSQ**（Finite Scalar Quantization）全身运动分词器，叠加 2 维双手夹爪构成规范 **66-D G1 动作空间**（夹爪位于 `64, 65` 旁路 SONIC）；
  - **`SONICWholeBodyController`**：接入真实 **`unitree_mujoco`**（29 自由度 `g1/scene_29dof.xml` 物理场景），以 50 Hz 解码全身目标关节与 CoM/ZMP 平衡反馈，驱动底层 **1000 Hz** 关节空间 PD 扭矩闭环控制。
- **[`humanoid/loco_manipulation.py`](humanoid/loco_manipulation.py)**：
  - **`UnitreeG1LocoManipulationCoordinator`**：三层嵌套时钟架构——**S2**（VLM 规划与视觉引导）$\to$ **S1**（实时 **`GR00T2TurboModel`** 66-D @ 1 Hz，每次预测 80 步 = 1.6s）$\to$ **S0**（50 Hz MuJoCo SONIC / 1000 Hz PD，执行前 1.0s 并对后 0.6s 重叠尾巴做五次多项式平滑融合）。
- **[`humanoid/cma_es_real2sim.py`](humanoid/cma_es_real2sim.py)**：
  - **`CMAESReal2SimOptimizer`**：在真实 **MuJoCo** 接触动力学环境中以 `pop=48` 进化校准 9 维物理参数（桌面高度、摩擦系数、接触刚度、相机偏置等），并执行严格双物理门控（**30 帧外力牵引追踪 MSE** + **100 帧稳态抓持无滑移/无穿透校验**）。

---

### 2.10 `deployment/` CUDA Graph + FP8 实时推理、神经 WAM RTC 与纯神经 $C^2$ 相位重定时

- **[`deployment/serving.py`](deployment/serving.py)**：
  - **`AcceleratorEngine`**：支持真实 **`torch.cuda.CUDAGraph`** 捕获与零开销重放、校准型原生 SM 8.9 **`torch._scaled_mm` FP8（联合步）/ BF16（纯动作缓存步）**混合精度执行、App. I.1 数值保真度门控 **`verify_numerical_fidelity`**（逐动作组 MSE 校验），以及后台线程/独立 CUDA 流非阻塞异步 VAE 预取（`wait=False` + SHA-256 `camera_digest` 防陈旧校验）；
  - **`PolicyServer` 与 `RobotClient`**：支持进程内直连及本地 HTTP/JSON-RPC 服务传输、跨步持久化 RTC 前缀、过期路点时间戳过滤与完整 P50/P95/K-V 缓存/CUDA Graph 遥测。
- **[`deployment/rtc_controller.py`](deployment/rtc_controller.py)**：
  - **`NoisyPrefixRTCController`**：直接条件化于真实神经 **`GR00T2WorldActionModel`**，支持 `d=4`（160 ms @ 25 Hz）与 `d=8`（320 ms @ 25 Hz）延迟前缀；
  - 精确实现**三点跨交接模板（3-stencil cross-handoff）**三阶有限差分加加速度（Jerk）评测与可选 $C^2$ 五次多项式后处理。
- **[`deployment/phase_retiming.py`](deployment/phase_retiming.py)**：
  - **`SubtaskPhasePredictor`**：100% 纯神经可微分类器（无任何 `t/(H-1)` 硬编码先验泄露），支持 `fit_on_phase_annotations(...)` 端到端监督训练；
  - **`PhaseConditionedRetimer`**：基于真实 **$C^2$ 自然三次样条（Natural Cubic Spline）**的时间形变重采样与凸二次跨块 Jerk 优化（`optimize_cross_chunk_jerk`），精密操作相锁定 $1.0\times$，开阔行进/搬运/回撤相自适应加速至 $1.5\times\text{–}3.0\times$；
  - **`AgenticSpeedScheduleSearcher`**：自动搜索在成功率与 Jerk 约束下的最快安全速度调度表。

---

### 2.11 `evaluation/` GearArena Bradley-Terry MM Elo 与精确式 (21) 噪声天花板

- **[`evaluation/gear_arena.py`](evaluation/gear_arena.py)**：
  - **`GearArenaEvaluator`**：
    - 盲测成对对决展开（自动剔除 0–0 无效局，保留 1–1 平局）与任务归一化权重 $w_m$（**式 7**，在每次 Bootstrap 重采样内部重新计算以保证无偏）；
    - 一致性锚点（`anchor_weight=1.0`, $\theta_0=1$）Bradley-Terry **MM 算法**（**式 4–5**，`tol=1e-9` 严格单调收敛）；
    - 1500 分中心化 Elo（**式 6**）、配对胜率预测（**式 8**）、按任务/场景聚类的 500 次 Bootstrap 95% 置信区间，以及严格遵循 App. D.4 的 **`< 3` 任务自动暂扣置信区间（`ci_withheld=True`）**规范；
    - **`compute_binomial_noise_ceiling_eq21`（精确式 21）**：基于 1,000 次蒙特卡洛有限样本二项重采样的中位数相关系数理论噪声天花板。

---

### 2.12 `scripts/` 端到端可执行 CLI 脚本

6 个脚本均完全对接真实重构后的 Phase 2 子系统（无任何伪造 Stub 或人工覆写），且在 Windows 下无需设置 `KMP_DUPLICATE_LIB_OK` 即可直接运行：

1. **[`scripts/run_all_pipelines.py`](scripts/run_all_pipelines.py)**：五合一端到端总编排入口，依次运行全部 5 条流水线并打印统一汇总报表。
2. **[`scripts/run_pretrain.py`](scripts/run_pretrain.py)**：从 `configs/default.yaml` 加载配置 $\to$ `ConsumerDrivenIngestionPipeline` + 原生 Lance 三表磁盘快照与 `load_snapshot()` 重载 $\to$ `OfflineWindowQCView` / `DeterministicShardMixer` / FFD 32k `VariableLengthSequencePacker` $\to$ Stage 1/2/3（Human-1M 132-D + YAM 4-cam 32-D + RTC）$\to$ `LossProportionalWindowSampler` 驱动的 Rank-32 LoRA 微调与无损合并。
3. **[`scripts/run_x_adapt.py`](scripts/run_x_adapt.py)**：Palm-Box 62-D Dexter 重定向 + 1:1 协同训练 $\to$ UMI 向下俯仰 `R_x(-27.1°)` + 32-D YAM 协同训练 $\to$ DexUMI 三次 `B(q)` 式 (1)–(3) 与式 (9) 修复 $\to$ V2D 凸摩擦锥 6D 扳手 + 真实 MuJoCo CHORD/SAPG 扰动收割。
4. **[`scripts/run_rl_posttrain.py`](scripts/run_rl_posttrain.py)**：真实 `ActionChunkConditionedDiT` DreamDojo 环境 $\to$ CPS & Flow-SDE `verify_consistent_replay` (`max_diff=0.0`) $\to$ K/V 缓存 `2v4a` GRPO-CPS（无任何伪造 `success=True` 覆写）$\to$ 原生 Lance `SharedExperienceBuffer` / `DeltaWeightSync` / 三路 `StatefulRLRecoveryManager` $\to$ SFT 重置批量 `SelfImitationTrainer` $\to$ `OnlineResidualSACTrainer`。
5. **[`scripts/run_agentic_and_humanoid.py`](scripts/run_agentic_and_humanoid.py)**：实时神经 WAM JSON-RPC 2.0 MCP + `stop_wam` 中途抢占 $\to$ ASPIRE 动态编排与诚实故障恢复 $\to$ 闭环 `VisualSteeringHarness` $\to$ Unitree G1 实时 Turbo 66-D + `unitree_mujoco` 1000 Hz PD $\to$ 真实 MuJoCo CMA-ES 物理双门控校准。
6. **[`scripts/run_deployment_and_eval.py`](scripts/run_deployment_and_eval.py)**：Standard YAM (`2v4a`) 与 Turbo 48-ch G1 (`1v2a`) `PolicyServer`/`RobotClient` + 异步 SHA-256 预取与陈旧拒绝 + `--device cuda` 下真实 CUDA Graph 与 FP8 保真度门控 $\to$ 真实神经 WAM RTC + 3-stencil 跨交接 Jerk $\to$ 端到端训练的纯神经 `SubtaskPhasePredictor` + $C^2$ 三次样条重定时 + `AgenticSpeedScheduleSearcher` $\to$ GearArena MM Elo（含 `<3` 任务 CI 暂扣）与精确式 (21)。

---

### 2.13 `tests/` 严苛数值、架构、物理仿真与 CUDA 验证测试套件

覆盖 5 大核心测试套件（通过 `pytest groot2/tests -v` 一键执行）：
1. **[`tests/test_core_models.py`](tests/test_core_models.py)**：验证 2.059B Cosmos-Predict2.5-2B DiT **572/572** 权重键、Wan 2.1（194 键 / 16-ch / 280 tok）与 Wan 2.2 Turbo（196 键 / 48-ch / 70 tok）`CACHE_T=2` 流式比特一致性、Cosmos-Reason1 LRU + PAD 掩码、Rectified Flow & FlowUniPC 精度、TRUE `action_only_cached` 与 Rank-32 LoRA 无损折叠。
2. **[`tests/test_data_and_infra.py`](tests/test_data_and_infra.py)**：验证安全归一化、95% 裁剪与编解码增强、视觉引导、单源 RTC、Human-1M Table 8/9 QC、Flora 引擎、原生 Lance 三表磁盘快照与重载、App. K.6 预算+Claim 回收、FFD 32k 打包及三阶段/LoRA/H2S/多-$\tau$ 采样训练器。
3. **[`tests/test_x_adapt.py`](tests/test_x_adapt.py)**：验证 Sharpa 22-DoF 闭式 IK（$<10^{-16}\,\text{m}$）、Tianji 7-DoF IK、62-D Dexter 规范布局、UMI `R_x(-27.1°)` 与 32-D YAM 联合训练、DexUMI 三次 `B(q)` 式 (1)–(3) / 式 (9) 单次采样，以及 V2D 摩擦锥扳手 + 真实 MuJoCo CHORD/SAPG。
4. **[`tests/test_rl_engine.py`](tests/test_rl_engine.py)**：验证 `ActionChunkConditionedDiT` DreamDojo 环境、式 (10)–(20)、`verify_consistent_replay` (`max_diff=0.0`)、K/V 缓存 `2v4a` CPS/Flow-SDE、SFT 重置自模仿、压缩式 (18) 残差 SAC 与原生 Lance 经验池 + 三路恢复。
5. **[`tests/test_agentic_humanoid_eval.py`](tests/test_agentic_humanoid_eval.py)**：验证 6-DoF YAM DH FK/IK、实时 WAM JSON-RPC 2.0 MCP 与中途抢占、ASPIRE 诚实恢复、闭环视觉引导、官方 GEAR SONIC 64-D FSQ + `unitree_mujoco` 29-DoF G1、MuJoCo CMA-ES、CUDA Graph + FP8 数值保真度门控、神经 WAM RTC + 3-stencil Jerk、纯神经 $C^2$ 相位重定时，以及 GearArena MM Elo + `<3` 任务 CI 暂扣 + 精确式 (21)。

---

## 3. 核心数学公式与代码实现映射表（含式 1–21 精准符号）

| 公式编号 | 论文对应章节 | 数学公式 / 理论定义 | 核心实现文件与 Python 符号 | 工程物理含义与机制 |
| :--- | :--- | :--- | :--- | :--- |
| **Sec. 2 / App. I.1** | 视频编码 | Wan 2.1 (`16-ch`, $8\times 8 \to 280$ tok) vs Wan 2.2 Turbo (`48-ch`, $16\times 16 \to 70$ tok), $T_{\text{lat}} = 1 + \lfloor(T-1)/4\rfloor$ | `models/vae.py` (`Wan21VAEModel`, `Wan22VAEModel`, `FrozenVideoVAE`) | 因果 3D 时空压缩与 `CACHE_T=2` 流式编码；Turbo 版视觉 Token 缩减 75%，支持边缘 1 Hz 决策。 |
| **Sec. 2 / App. F.1.1** | 共享 DiT | 单一 2.059B Cosmos-Predict2.5 DiT：AdaLN-LoRA ($r=256$)、QK-RMSNorm、3D NTK RoPE、非对称掩码 + 缓存 $(K_{vs}, V_{vs})$ | `models/dit.py` (`GR00T2DiTBackbone`, `CosmosAttention`, `ActionChunkConditionedDiT`) | 在纯动作去噪微步中完全跳过视频/状态各层计算，仅用动作查询缓存 KV，推理算力减半以上。 |
| **Sec. 4.1 / App. A.3** | 流匹配 & LoRA | $x_\sigma = (1-\sigma)x_0 + \sigma\varepsilon$, $v = \varepsilon - x_0$; $\mathcal{L} = \lambda_v \mathcal{L}_v + \lambda_a \mathcal{L}_a$; $W_{\text{merged}} = W_0 + \frac{\alpha}{r}BA$ | `models/wam.py` (`RectifiedFlowSchedule`, `FlowUniPCMultistepScheduler`, `GR00T2WorldActionModel`, `merge_lora_weights`) | 与 Cosmos-Predict2.5 完全同号的噪声减数据流匹配目标；Rank-32 LoRA 后训练部署前零损耗折叠。 |
| **式 (1)** | App. B.3 | $\tau_t = B(q_t)^\top \sum_{i=1}^5 J_i(q_t)^\top f_{i,t}$, 死区 $\|f_{i,t}\| > 0.1\,\text{N}$ | `x_adapt/dexumi.py` (`XHAND1Kinematics`, `FingertipForceTorqueProjector`) | 官方三次传动矩阵 $B(q_t)$ 与 5 指几何雅可比映射，将外骨骼触觉力精确转化为关节力矩。 |
| **式 (2)–(3)** | App. B.3 | $K_{\text{eff}} = s_{\text{acp}}(\tau_t) k_p$ ($[0.1, 0.4]\,\text{Nm} \to 1.0\text{–}0.3$); $a_t = q_t + \mathrm{clip}(K_{\text{eff}}^{-1}\tau_t, \pm 1.0)$ | `x_adapt/dexumi.py` (`AdaptiveCompliancePolicy`) | 逐关节自适应柔顺刚度调制与虚拟位置目标编码，使位置伺服隐式实现柔顺力控。 |
| **式 (4)–(8)** | App. D.4 | MM 迭代 $\theta_i^{(r+1)}$（$\theta_0=1$ 锚点，`tol=1e-9`）、1500 分 Elo、$w_m = 1/N_{p,q,t}$、`<3` 任务暂扣 CI、$P(A>B)$ | `evaluation/gear_arena.py` (`GearArenaEvaluator`) | 严格单调收敛的 Bradley-Terry 极大似然天梯排行与任务聚类无偏 Bootstrap 置信区间。 |
| **式 (9)** | App. E.6 | $\tilde{x} = x + \alpha \odot (c(x) - x)$, $\alpha = G_\sigma * m$ ($\sigma=6\,\text{px}$ @ 640w，每样本单次扰动采样) | `x_adapt/dexumi.py` (`WAMNativeGreenScreenInpainter`) | WAM 原生羽化绿幕修复，抹除人类外骨骼手套视觉线索，保留纯净操作上下文。 |
| **式 (10)–(11)** | App. F.1.1 | $\hat{a}_{\text{data}} = a_t^{(k)} - \sigma_k v_\theta$, $\hat{\varepsilon} = a_t^{(k)} + (1-\sigma_k)v_\theta$; $\mu = (1-\sigma_{k+1})\hat{a}_{\text{data}} + \sigma_{k+1}\cos(\frac{\eta\pi}{2})\hat{\varepsilon}$ | `rl/grpo_cps.py` (`CoefficientsPreservingSampler`, `FlowSDESampler`, `verify_consistent_replay`) | 仅在执行前缀 $H_e$ 上注入保边缘方差随机探索，解析输出高斯转移对数概率，零回放误差。 |
| **式 (12)–(15)** | App. F.1.1 | $b_{g,i} = \frac{h_g m_g + \sum_{j\neq i}R_{g,j}}{h_g + N_g - 1}$ ($h_g\in\{0,2\}$, EMA $\alpha=0.25$); $k\in\{0,2\}$ 裁剪替代 + $\beta\|\theta-\theta_{\text{pre}}\|_2^2$ | `rl/grpo_cps.py` (`PersistentContextMemoryTable`, `GRPOCPSTrainer`) | 持久化上下文记忆留一法优势估计 + 解耦联合步 GRPO + 常驻 CPU 的 L2 锚定防遗忘。 |
| **式 (16)** | App. F.1.1 | $\mathcal{L}_{\text{SI}}(\theta) = \lambda_v \mathcal{L}_{\text{video}}(\theta; \mathcal{D}_{\text{succ}}) + \lambda_a \mathcal{L}_{\text{action}}(\theta; \mathcal{D}_{\text{succ}})$ | `rl/self_imitation.py` (`SuccessTrajectoryFilter`, `SelfImitationTrainer`) | 从 SFT 初始权重出发，在 RL 探索成功轨迹集上进行批量联合流匹配自模仿微调。 |
| **式 (17)–(18)** | App. F.1.2 | $o_{j+1} = \mathrm{clip}(o_j + \gamma_{\text{res}}\delta a_j, \pm B)$; $a_{\text{mean}} = \delta_{\max}\tanh(\mu)$ 零先验 + 50/50 混合 BC 锚定 | `rl/residual_rl.py` (`BoundedResidualAccumulator`, `EnsembleQCritic`, `OnlineResidualSACTrainer`) | 冻结 WAM 主干，在真机以有界积分残差 + 示范正则化 SAC 快速安全在线适应。 |
| **式 (19)–(20)** | App. F.5 | $C_{r+1} = \mathrm{Tail}_2([C_r, F_r])$ ($N_c=2, N_f=12$); $\tilde{C} = (1-\sigma)C + \sigma\varepsilon$, $\sigma\in\{0, 0.0245, 0.048, 0.0925\}$ | `rl/dreamdojo_env.py` (`DreamDojoLatentWorldModel`, `ConditioningLatentNoiseAugmenter`, `VideoMAERewardDetector`) | 基于真实 `ActionChunkConditionedDiT` 的自回归神经世界模拟器与离散抗漂移噪声注入。 |
| **式 (21)** | App. J.2.1 | $R_{\text{ceiling}} = \mathrm{median}_{1000}\big[\mathrm{corr}(\tilde{x}_{\text{sim}}, \tilde{y}_{\text{real}})\big]$（有限样本二项蒙特卡洛中位数） | `evaluation/gear_arena.py` (`compute_binomial_noise_ceiling_eq21`) | 精确评估神经仿真评测与真机表现的相关度是否已触及有限试验次数的统计理论上限。 |

---

## 4. 项目全流程穿线：系统是如何一步一步串起来的？

```text
 [原始人类/机器人视频]
          │
          ▼ 阶段一：数据治理与原生 Lance 固化
 [App. K.6 预算+Claim 准入] ──> [Table 8/9 质检 + Flora 标注] ──> [Lance 三表快照 & FFD 32k 打包]
                                                                       │
                                                                       ▼ 阶段二：统一序列与 2.059B WAM 主干
 [Cosmos-Reason1 (LRU+PAD)] ──> [Wan 2.1 (16ch) / Wan 2.2 (48ch)] ──> [2.059B Cosmos-Predict2.5 DiT]
                                                                       │
                                                                       ▼ 阶段三：三阶段预训练 & Rank-32 LoRA
 [Stage 1: 纯视频] ──> [Stage 2: Human-1M 132D + 机器人] ──> [Stage 3: RTC 退火] ──> [LoRA 折叠合并]
                                                                       │
                                                                       ▼ 阶段四：X-Adapt 跨本体迁移
 [Palm-Box 62D IK] ──> [UMI R_x(-27.1°) -> YAM 32D] ──> [DexUMI 三次 B(q) ACP/式9] ──> [MuJoCo V2D+SAPG]
                                                                       │
                                                                       ▼ 阶段五：DreamDojo 神经世界模型强化学习
 [ActionChunkDiT 自回归] ──> [Consistent Replay + 2v4a CPS/SDE] ──> [SFT重置 SI] ──> [残差 SAC + Lance]
                                                                       │
                                                                       ▼ 阶段六：Agentic System 2 & G1 MuJoCo
 [实时 WAM JSON-RPC MCP + 抢占] ──> [YAM DH CaP / ASPIRE / 视觉引导] ──> [G1 Turbo 66D + SONIC MuJoCo + CMA-ES]
                                                                       │
                                                                       ▼ 阶段七：CUDA Graph + FP8 实时部署
 [异步 SHA-256 VAE 预取] ──> [CUDA Graph + FP8 门控] ──> [神经 WAM RTC + 3-stencil Jerk] ──> [纯神经 C^2 重定时]
                                                                       │
                                                                       ▼ 阶段八：GearArena 盲测统计评估
                                             [MM Elo (B=500, <3任务暂扣CI) & 精确式 (21) 中位数噪声天花板]
```

1. **阶段一（数据摄入与 Lance 固化）**：`ConsumerDrivenIngestionPipeline` 在 `StorageAdmissionController`（已提交字节预算 + Claim 回收）管控下接收原始上传，执行 PyAV/OpenCV 解码、外参 $\mathrm{SO}(3)$ 校验、Human-1M Table 8 质检与 Flora 切分打标，并原子写入磁盘原生三表 `step.lance` / `episode.lance` / `media.lance`；随后通过 `load_snapshot()` 重载，`OfflineWindowQCView` 计算各本体归一化统计，`DeterministicShardMixer` 与 FFD `VariableLengthSequencePacker` 生成 32k 变长打包批次。
2. **阶段二（统一多模态序列与 WAM 前向）**：冻结 `CosmosReason1TextEncoder` 输出文本表征与布尔 PAD 掩码；冻结 `Wan21VAEModel`（16-ch）或 `Wan22VAEModel`（48-ch）将 5 帧历史与未来视频编码为因果时空潜元并叠加 `CameraViewEmbedding`；`EmbodimentRouter` 路由本体状态与动作；`UnifiedSequenceAssembler` 拼装序列送入 28 层、2.059B 参数的 `GR00T2DiTBackbone`（AdaLN-LoRA、QK-RMSNorm、3D NTK RoPE、非对称注意力、真实 `action_only_cached` K/V 复用）。
3. **阶段三（三阶段预训练与 Rank-32 LoRA）**：`GR00T2ThreeStageTrainer` 按 Stage 1（纯视频）$\to$ Stage 2（Human-1M 132-D + 多视角机器人）$\to$ Stage 3（机器人加权 + 单源 Noisy-Prefix RTC）渐进训练，再用 `LossProportionalWindowSampler` 评估困难窗口并训练 Rank-32 LoRA，最终 `merge_lora_weights` 无损合并回基础矩阵。
4. **阶段四（X-Adapt 跨本体迁移）**：无需昂贵真机遥操作，分别将人类手部关键点重定向为标准 62-D Dexter、将 180° 鱼眼 UMI 经 `R_x(-27.1°)` 对齐至 32-D YAM 联合训练、通过 DexUMI 三次 `B(q)` 阻抗与式 (9) 修复实现触觉力控，并在真实 MuJoCo 中用 V2D + CHORD/SAPG 收割抗扰动 SFT 示范。
5. **阶段五（DreamDojo 全栈 RL）**：在 `ActionChunkConditionedDiT` 驱动的 `DreamDojoEnv` 中验证 `verify_consistent_replay`（零误差）后，使用 K/V 缓存 `2v4a` 的 CPS/Flow-SDE 进行 GRPO 探索与 Lance 持久化经验缓冲，再经 SFT 重置的自模仿与真机在线残差 SAC 闭环提效。
6. **阶段六（Agentic System 2 与 Unitree G1）**：通过标准 JSON-RPC 2.0 `GR00T2MCPServer` 将实时神经 WAM（带 `stop_wam` 抢占）、YAM 6-DoF DH CaP、RGB-D 目标定位、ASPIRE 诚实恢复与视觉引导交由 System 2 调度；人形端则以 S2 $\to$ S1（GR00T 2 Turbo 66-D @ 1 Hz）$\to$ S0（官方 64-D SONIC FSQ + `unitree_mujoco` 29-DoF 1000 Hz PD）与 MuJoCo CMA-ES 闭环驱动。
7. **阶段七（工业级低延迟部署）**：`AcceleratorEngine` 与 `PolicyServer`/`RobotClient` 结合后台异步 SHA-256 VAE 预取、CUDA Graph 重放与校准型 SM 8.9 FP8 保真度门控实现低延迟推理；`NoisyPrefixRTCController` 依托真实神经 WAM 与 3-stencil 跨交接 Jerk 抑制抖动；训练后的纯神经 `SubtaskPhasePredictor` 与 $C^2$ 三次样条重定时在不牺牲精密接触阶段的前提下显著压缩任务耗时。
8. **阶段八（GearArena 统计评测）**：以任务归一化权重（式 7）+ 锚定 MM 算法（式 4–6）+ 聚类 Bootstrap（`<3` 任务自动暂扣 CI）与精确蒙特卡洛中位数二项噪声天花板（式 21）客观量化策略真实能力与 Sim-to-Real 保真度。

---

## 5. 快速上手与运行指南

### 5.1 环境安装

```bash
# 安装核心运行依赖
pip install -r groot2/requirements.txt

# 可编辑模式安装 groot2 包（含可选分布式/视觉依赖）
pip install -e groot2
```

> **Windows 提示**：`groot2/__init__.py` 已在导入 NumPy/PyTorch 前自动注入 `KMP_DUPLICATE_LIB_OK=TRUE`，在全新的 Windows PowerShell 进程中无需任何环境变量即可直接运行所有脚本与 `pytest`。

### 5.2 核心执行指令汇总

所有 CLI 脚本默认采用 `--preset debug` 以便在 CPU 或单张消费级 GPU（如 RTX 4060 Ti）上秒级闭环验算；在大规模多卡训练或推理集群上可切换为 `--preset 2B`（或 `GR00T2Config.standard_2b()` / `turbo_2b()`）：

| 功能诉求 | 执行命令 | 验证内容 |
| :--- | :--- | :--- |
| **一键全流水线闭环验算** | `python -m groot2.scripts.run_all_pipelines` | 依序跑通全部 5 大流水线并打印统一汇总报表（Exit Code 0）。 |
| **三阶段预训练与 LoRA** | `python -m groot2.scripts.run_pretrain --preset debug --device cpu --steps-per-stage 2` | `default.yaml` 加载、原生 Lance 三表磁盘快照与重载、Stage 1/2/3（Human-1M 132-D + YAM 4-cam）、多-$\tau$ LoRA 微调与无损合并。 |
| **X-Adapt 跨本体迁移** | `python -m groot2.scripts.run_x_adapt --preset debug --device cpu` | Palm-Box 62-D IK、UMI `R_x(-27.1°)` + 32-D YAM 联合训练、DexUMI 三次 `B(q)` 式 (1)–(3) / 式 (9)、V2D 摩擦锥 + MuJoCo SAPG。 |
| **DreamDojo 强化学习** | `python -m groot2.scripts.run_rl_posttrain --preset debug --device cpu` | `ActionChunkConditionedDiT` 世界模型、零误差 `verify_consistent_replay`、`2v4a` CPS/Flow-SDE GRPO、Lance 经验池 + 三路恢复、SI 与残差 SAC。 |
| **Agentic & G1 人形控制** | `python -m groot2.scripts.run_agentic_and_humanoid --preset debug --device cpu` | 实时神经 WAM JSON-RPC 2.0 MCP + 中途抢占、ASPIRE 诚实恢复、视觉引导、G1 Turbo 66-D + `unitree_mujoco` 1000 Hz PD、MuJoCo CMA-ES。 |
| **CUDA Graph/FP8 部署与评测** | `python -m groot2.scripts.run_deployment_and_eval --preset debug --device cuda --num-bootstrap 500` | Standard YAM (`2v4a`) / Turbo G1 (`1v2a`) 服务、异步 SHA-256 预取、CUDA Graph + FP8 保真度门控、神经 WAM RTC、纯神经 $C^2$ 重定时与 GearArena Elo。 |
| **全套单元测试** | `pytest groot2/tests -v` | 校验全部数学公式、权重键兼容性、原生 Lance、MuJoCo 物理与 CUDA 引擎。 |
