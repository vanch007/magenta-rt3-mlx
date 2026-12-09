# Magenta RealTime 3 (MRT3) vs. YuE2-MLX 同机深度对比实测报告
# Magenta RealTime 3 (MRT3) vs. YuE2-MLX Controlled On-Device Benchmark Report

> **测试平台 / Testbed**: Apple M3 Max (128 GiB Unified Memory), macOS 27.3 (Build 26C5056a)  
> **隔离与互斥约束 / Isolation & Mutex**: 所有实验在单 GPU 互斥锁下串行执行（无并发 GPU 争抢，系统 swap-out 增量全为 `0 Bytes`）；`/Users/vanch/yue2-mlx/` 全程严格只读零改动。  
> **结构化实测数据 / Machine-Readable Source**: [`reports/benchmark_results.json`](benchmark_results.json)、[`outputs/mrt3_smoke/mrt3_quant_and_cpp_probe.json`](../outputs/mrt3_smoke/mrt3_quant_and_cpp_probe.json)  
> **对照试听目录 / Audio Comparison Samples**: [`outputs/compare_yue2/`](../outputs/compare_yue2/)（含 3 组共享输入参考 WAV 与 16 个模型输出 `.wav`）

---

# Part I · 中文深度实测报告

## 1. 核心结论与一句话选型摘要

在同一台 Apple M3 Max (128 GiB) 与完全相同的 3 首共享输入音频（`see_tinh_chorus_30s`、`see_tinh_vocals_30s`、`tiaolouji_chorus_28s`）上，我们对 **Google Magenta RealTime 3 (`mrt3_base` MLX)** 与 **YuE2-MLX (3B 原生 MLX 流水线)** 开展了 16 组可控串行实测（MRT3 10 组 + YuE2-MLX 6 组）：

1. **交互范式与首音延迟（TTFA）存在 2 至 3 个数量级的本质差异**：
   - **MRT3 是真·帧级流式伴奏引擎**：冷启动仅 `0.94–1.87 s`，流开始后 **`34.76–37.86 ms`**（4-bit 探测版 `34.28 ms`；仅 1 组 `142.60 ms` 冷编译长尾）即可吐出首个 `40 ms`（`1920 samples @ 48 kHz`）伴奏帧；Python 流式端到端单帧延迟中位数 **`27.96–29.93 ms`**（4-bit 探测版降至 **`24.85 ms`**），**`96.21%–100.0%`** 的帧满足 25 Hz 帧率 `40.0 ms` 实时门槛，流式 `RTF = 0.704–0.777`（4-bit 版 **`0.638`**）。
   - **YuE2-MLX 是离线整曲/翻唱批处理流水线**：采用 AR 全局规划 + 全局注意力 Flow-Matching NAR + Oobleck VAE 整段解码，必须等整首音频全部生成完毕才能输出首样本。30 秒规模端到端壁钟耗时 **`24.26–42.90 s`**（`TTFA = 24.26–42.90 s`），相比 MRT3 慢 **`170.1×–1,251.4×`** 首音延迟（仅按 `8-step cover` 对比官方 8-bit 亦达 **`206.8×–900.5×`**）；但在**纯生成阶段（不含转谱与冷启动加载）**，8-step Fast 模式仅需 `17.05–18.44 s`（生成 `RTF = 0.585–0.633`），而 32-step 标准高保真模式则需 `30.73–32.91 s`（生成 `RTF = 1.031–1.106`）。
2. **统一内存占用的硬分水岭（16 GB / 24 GB MacBook 决定性差异）**：
   - **MRT3 预导出 `.mlxfn`** 极大压缩了运行门槛：官方 8-bit `mrt3_base.mlxfn`（2.5 GiB）实测进程峰值 RSS **`3.93–3.96 GiB`**、物理足迹（Physical Footprint）**`3.67–3.71 GiB`**、MLX GPU 峰值 **`2.72 GiB`**；`mrt3-adapter` 导出的 4-bit `mrt3_base_q4_probe.mlxfn`（1.6 GB）进一步降至 RSS **`3.03 GiB`**、物理足迹 **`2.78 GiB`**、MLX GPU 峰值 **`1.79 GiB`**（C++ 运行时峰值足迹仅 `2.21 GB`），可轻松与 Logic / Ableton DAW 共存于 **16 GB** MacBook。
   - **警示：MRT3 直接加载 Python `checkpoints/mrt3_base.safetensors`（9.47 GB F32）会在初始化阶段触发 `19.33 GB` MLX 峰值 / `19.98 GB` RSS 尖峰**，在 16 GB 机型将直接触发 OOM/重度 swap，24 GB 机型也极吃紧；低内存部署必须使用预导出 `.mlxfn`。
   - **YuE2-MLX (本地 BF16)** 实测进程峰值 RSS **`7.58–8.23 GiB`**、物理足迹 **`9.45–10.72 GiB`**、MLX GPU 峰值 **`10.48 GiB`**（即 `11.26 GB`），并内置 `16 GiB` 资源看门狗。在 16 GB 机型上跑 BF16 极易触及 OS 内存压力线；即使配合文档记载的 `ar-8bit`（AR 从 `4.33 GB` 降至 `2.66 GB`），因 NAR（BF16）与 FP32 VAE 仍需加载，**YuE2-MLX 稳定生产推荐起步内存为 24 GB–32 GB+**。
3. **音乐能力与音质频谱分工互补，而非互相替代**：
   - **MRT3 专精可控实时分轨伴奏**：支持 `bass`、`drums`、`other` 及组合角色切换与 MusicCoCa 风格提示。实测 `bass` 角色将 **`64.86%–90.47%`** 的能量精准集中于 `20–250 Hz` 低频段（质心 `175.8–788.5 Hz`，立体声相关性 `0.969–0.996`），`drums` 角色显著强化中高频瞬态（`95%` 滚降点达 `4453.1–5988.3 Hz`）。受限于训练语料（以器乐伴奏为主）与 `gain=0.5`（`-6.02 dB`）防削波冗余设计，MRT3 响度偏保守（`-24.7` 至 `-16.0 LUFS`），且**不生成可懂歌词人声**。
   - **YuE2-MLX 专精离线完整唱作与翻唱**：端到端合成 **48 kHz 商业响度级别完整歌曲（`-14.1` 至 `-12.1 LUFS`）**，包含完整的主唱咬字歌词（中/越/英等多语种）、多段落结构（Verse/Chorus）与乐队编曲，且 FP32 Oobleck VAE 在 `16–24 kHz` 超高频段保留了更丰富的空气感残余（`0.006%–0.053%` vs SpectroStream `0.000%–0.019%`）。

---

## 2. 架构与工作流本质对比

| 维度 / Dimension | Google Magenta RealTime 3 (`mrt3_base`, MLX) | YuE2-MLX (`m-a-p/YuE2-3B`, 本地原生 MLX) |
|---|---|---|
| **核心定位** | 实时音频到音频（A2A）流式伴奏生成器 | 离线完整歌曲创作、乐谱引导与跨语种音频翻唱引擎 |
| **参数规模与结构** | 2.3B 流式编码器-解码器 LLM（10层 3072维 Encoder + 10层 3072维 Temporal Decoder + 6层 1024维 Depth Decoder） | ~3B MoT 混合双塔架构（AR 语义规划器 + 非自回归 Flow-Matching NAR 声学网络） |
| **声学编解码器** | SpectroStream（25 Hz 帧率，输入 8 层 RVQ / 输出 12 层 RVQ，**48 kHz 立体声**） | 自有 25 Hz 语义 Codec Token（32,768 词表）+ FP32 Oobleck VAE 解码器（**48 kHz 立体声**） |
| **条件控制方式** | 实时输入音频流（40s 最大感受野 / 2s 注意力窗）+ MusicCoCa 文本/音频风格 + 7 种目标角色 `role` + 三路独立 CFG | 文本风格标签 + 结构化歌词 + 可选 ABC 乐谱（5 大模式）+ `cover` 模式原生集成 SheetSage2/MERT2 自动扒谱 |
| **实时流式能力** | **支持**：每 `40 ms` 接收 1920 样本并即时吐出 1920 样本（仅 1 帧 `40 ms` 编码器前瞻延迟） | **不支持**：AR 须先生成全部语义 Token，NAR 须对整段 `[T, 64]` 执行全局注意力 ODE 求解（8/32 步） |
| **人声歌词演唱** | 不支持可懂歌词人声（训练以器乐为主，偶发无词义人声质感） | **核心强项**：支持中/英/日/韩/越/俄等语种完整带歌词人声演唱 |
| **本机已测格式/精度** | 官方导出 8-bit `.mlxfn`（2.5 GiB）& 实机 4-bit `.mlxfn`（1.6 GB）& `checkpoints/mrt3_base.safetensors`（9.47 GB F32） | 本地 `ar-bf16.safetensors`（4.33 GB）+ `nar-bf16.safetensors`（2.93 GB）+ `YuE2-Vae`（530.5 MB FP32） |

---

## 3. 实验设计与可控基准环境

### 3.1 硬件与隔离环境
- **设备**：Apple M3 Max，128 GiB 统一内存，macOS 27.3（Build `26C5056a`）。
- **软件栈**：
  - **MRT3**：`/Users/vanch/magenta-rt3-mlx/.venv`（Python `3.12.10`、`mlx==0.32.1`、`ai-edge-litert==2.4.1`、`MAGENTA_HOME=/Users/vanch/magenta-rt3-mlx/assets`）。
  - **YuE2-MLX**：`/Users/vanch/yue2-mlx/.runtime`（Python `3.12.10`、`mlx==0.32.2`、`mlx-lm==0.31.3`、`MLX_ENABLE_TF32=0`、`--memory-budget-gib 16`、`--vae-core-frames 256`）。
- **统一遥测探针**：两套系统均在独立子进程中通过 Darwin `libproc`（`proc_pid_rusage` 获取真实物理内存足迹 `phys_footprint`、`host_statistics64` 监测系统 `swapouts`）、`psutil` RSS 与 `mlx.core.get_peak_memory()` 采样，并使用同一套纯 CPU 声学脚本（[`bench/audio_metrics.py`](../bench/audio_metrics.py)）通过 `ffprobe`、`ffmpeg ebur128=peak=true` 与 4096 点 Hann 窗 STFT 计算响度与频谱指标。

### 3.2 三首共享输入音频（只读源自 `/Users/vanch/yue2-mlx/inputs/covers/`）

| 共享输入 ID | 源文件格式与时长 | 采样率 / 声道 | 源响度 (LUFS) / True Peak | 测试目的与双方对齐提示 |
|---|---|---:|---:|---|
| **`see_tinh_chorus_30s`** | `see_tinh_chorus_30s.wav`（`30.0000 s`） | 44.1 kHz / 2ch | `-7.5 LUFS` / `+0.8 dBTP` | 快节奏舞曲全曲混音（~97–120 BPM）；YuE2 执行中文 Disco-Pop 翻唱与纯乐谱生成；MRT3 生成舞曲 Bass / Drums / 全伴奏 |
| **`see_tinh_vocals_30s`** | `separated/.../vocals.wav`（`30.0000 s`） | 44.1 kHz / 2ch | `-13.4 LUFS` / `-1.4 dBTP` | **纯人声干声分轨**：直接检验 MRT3 “为人声实时配乐”的核心场景，及 YuE2 `--task melody-vocal` 干声扒谱重编曲 |
| **`tiaolouji_chorus_28s`** | `tiaolouji_chorus_orig.mp3`（解码 `28.5137 s`） | 44.1 kHz / 2ch | `-9.9 LUFS` / `+1.3 dBTP` | 抒情流行慢歌混音（~88 BPM）；检验跨体裁适应力与 `.mp3` 自动转码兼容性（YuE2 越语抒情翻唱 vs MRT3 钢琴弦乐 R&B 伴奏） |

---

## 4. 实测性能对比：冷启动、25 Hz 帧延迟、RTF 与 30 秒生成耗时

### 4.1 YuE2-MLX 3B 原生流水线实测（6 组对照）

> 注：`cover` 包含 `SheetSage2/MERT2` 原生 MLX 扒谱阶段；`generate` 使用预设干净 ABC 乐谱（不含扒谱）；所有用例均为**完整自然结束**（`truncated.abc = false`、`truncated.semantic = false`）。

| Case ID | 动作 / 步数 | 生成时长 (s) | 25Hz 帧数 | 模型加载 (s) | 扒谱耗时 (s) | AR 语义 (s / tok/s) | NAR 求解 (s) | VAE 解码 (s) | 纯生成总计 (s / RTF) | 端到端总墙钟 (s / RTF) | 折合 30s 墙钟 (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `yue2_see_tinh_chorus_30s_cover_8step` | `cover` / 8-step | 29.7987 | 745 | 4.5636 | 5.8873 | 12.3120 (`60.59`) | 4.3736 | 0.9063 | 17.5919 (**0.5904**) | 31.0166 (**1.0409**) | 31.2262 |
| `yue2_see_tinh_vocals_30s_cover_8step` | `cover` / 8-step | 29.1587 | 729 | 4.3563 | 5.6914 | 11.6959 (`62.42`) | 4.4896 | 0.8632 | 17.0487 (**0.5847**) | 29.4891 (**1.0113**) | 30.3400 |
| `yue2_tiaolouji_chorus_28s_cover_8step` | `cover` / 8-step | 29.1587 | 729 | 4.3748 | 6.1685 | 13.3348 (`54.74`) | 4.2379 | 0.8713 | 18.4440 (**0.6325**) | 31.3006 (**1.0735**) | 32.2037 |
| `yue2_see_tinh_chorus_30s_cover_32step` | `cover` / 32-step | 29.7987 | 745 | 4.4184 | 5.3224 | 11.7930 (`63.26`) | 17.5567 | 1.3755 | 30.7253 (**1.0311**) | 42.9015 (**1.4397**) | 43.1914 |
| `yue2_see_tinh_chorus_30s_generate_8step` | `generate` / 8-step | 29.7587 | 744 | 4.7620 | 0.0000 | 12.2050 (`61.04`) | 4.6445 | 1.1389 | 17.9885 (**0.6045**) | 24.2574 (**0.8151**) | 24.4541 |
| `yue2_see_tinh_chorus_30s_generate_32step` | `generate` / 32-step | 29.7587 | 744 | 4.8722 | 0.0000 | 11.6637 (`63.87`) | 18.3496 | 2.8941 | 32.9075 (**1.1058**) | 38.9760 (**1.3097**) | 39.2921 |

- **非流式分摊延迟拆解**：即便在最快的 `generate_8step` 模式下，AR 单帧约 `16.405 ms`、NAR 约 `6.243 ms`、VAE 约 `1.531 ms`（分摊生成 `24.178 ms/frame`，分摊总墙钟 `32.604 ms/frame`），但因必须全序列串行等待，**实际首音延迟 TTFA 仍高达 `24.2574–42.9015 s`**；而在 32-step 高保真模式下，NAR 耗时升至 `17.56–18.35 s`（`23.57–24.66 ms/frame`），纯生成 RTF 已突破 1.0（`1.0311–1.1058`）。

### 4.2 MRT3 MLX A2A 帧级流式伴奏实测（10 组对照）

> 注：所有 MRT3 测试均按真实流式管线逐帧运行（每帧实时调用 `spectrostream_encoder_step.mlxfn` + `mrt3_base*.mlxfn` 生成 `1920` 立体声样本 = `40 ms`），冷启动含模型加载、5 步预热、步进编码器加载、MusicCoCa 风格编码与重采样。

| Case ID | 量化 / 模型 | 角色 (`role`) | 生成时长 (s) | 冷启动 (s) | 流内首帧 TTFA (ms) | 流式生成 (s) | 编码 P50 (ms) | 模型 P50 (ms) | 整帧 P50 / P95 / Max (ms) | `≤40ms` 达标率 | 流式 RTF | 折合 30s 流式 (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mrt3_see_tinh_chorus_30s_bass` | `mrt3_base` (8b) | `bass` | 30.00 | 1.0326 | 36.519 | 21.6804 | 3.964 | 24.373 | **28.568** / 31.795 / 44.291 | **99.87%** | **0.7227** | 21.6804 |
| `mrt3_see_tinh_chorus_30s_drums` | `mrt3_base` (8b) | `drums` | 30.00 | 1.0049 | 37.659 | 21.1286 | 3.931 | 23.834 | **27.955** / 29.739 / 34.188 | **100.0%** | **0.7043** | 21.1286 |
| `mrt3_see_tinh_chorus_30s_bass_drums_other` | `mrt3_base` (8b) | `bass+drums+other` | 30.00 | 1.8706 | 142.602 | 21.7716 | 3.979 | 24.069 | **28.165** / 31.628 / 108.626 | **98.80%** | **0.7257** | 21.7716 |
| `mrt3_see_tinh_vocals_30s_bass` | `mrt3_base` (8b) | `bass` | 30.00 | 1.0083 | 36.151 | 21.2790 | 3.948 | 24.063 | **28.145** / 29.860 / 39.612 | **100.0%** | **0.7093** | 21.2790 |
| `mrt3_see_tinh_vocals_30s_drums` | `mrt3_base` (8b) | `drums` | 30.00 | 1.0514 | 37.103 | 21.6126 | 4.004 | 24.123 | **28.289** / 32.354 / 40.853 | **99.87%** | **0.7204** | 21.6126 |
| `mrt3_see_tinh_vocals_30s_bass_drums_other` | `mrt3_base` (8b) | `bass+drums+other` | 30.00 | 1.0183 | 34.855 | 21.6452 | 3.988 | 24.400 | **28.601** / 30.942 / 48.530 | **99.87%** | **0.7215** | 21.6452 |
| `mrt3_tiaolouji_chorus_28s_bass` | `mrt3_base` (8b) | `bass` | 28.48 | 0.9798 | 34.761 | 22.1255 | 4.275 | 25.382 | **29.931** / 37.008 / 71.773 | **96.21%** | **0.7769** | 23.3064 |
| `mrt3_tiaolouji_chorus_28s_drums` | `mrt3_base` (8b) | `drums` | 28.48 | 0.9756 | 34.889 | 20.6757 | 3.976 | 24.528 | **28.764** / 30.957 / 46.152 | **99.58%** | **0.7260** | 21.7792 |
| `mrt3_tiaolouji_chorus_28s_bass_drums_other` | `mrt3_base` (8b) | `bass+drums+other` | 28.48 | 0.9417 | 37.861 | 21.1954 | 4.066 | 24.770 | **29.154** / 33.765 / 50.734 | **99.30%** | **0.7442** | 22.3266 |
| `mrt3_see_tinh_chorus_30s_bass_drums_other_q4` | `mrt3_base_q4_probe` (4b) | `bass+drums+other` | 30.00 | 0.9577 | 34.282 | 19.1303 | 4.105 | 20.538 | **24.846** / 28.039 / 61.844 | **98.67%** | **0.6377** | 19.1303 |

- **同输入端到端对比（30s 折算）**：
  - 对比 `YuE2-MLX 8-step cover`（端到端 `30.34–32.20 s`），官方 `mrt3_base` 流式 3 角色均值耗时 `21.51–22.47 s`（端到端墙钟快 **`1.41×–1.45×`**，4-bit 版可达 **`1.63×`**），**流内首音延迟仅 `34.28–142.60 ms`（相比 YuE2 快 200× 以上）**。
  - 若排除 YuE2 扒谱与加载开销仅对比纯生成（`17.54–18.98 s`），YuE2 8-step 吞吐比官方 `mrt3_base` 略高（`0.82×–0.84×`），接近 `mrt3_base_q4_probe`（`19.13 s`），但 YuE2 仍无实时流式可用性。
- **Python vs C++ 运行时开销对照**（引自 [`mrt3_quant_and_cpp_probe.json`](../outputs/mrt3_smoke/mrt3_quant_and_cpp_probe.json)）：
  - 在无 Python 胶水与进程采样的 C++ `benchmark_mlxfn_a2a` 100 步基准中：官方 `mrt3_base` 单步均值 **`27.9–28.3 ms`**（P95 **`29.9–30.3 ms`**，编码器均值 `4.61–4.73 ms`）；4-bit `mrt3_base_q4_probe` 进一步降至 **`24.8 ms/step`**（`40.3 steps/s`，P95 **`26.5 ms`**，P99 **`27.1 ms`**），证明 Python 与 C++ 在 M3 Max 上仅差 ~1–2 ms 胶水开销，`hello_a2a.app`（内置 `mlx.metallib` + `WKWebView` + `AVAudioFormat` 48 kHz）已可实机启动。

---

## 5. 内存足迹、量化边界与 16GB–64GB+ 硬件矩阵

### 5.1 实测内存对比（M3 Max 128 GiB，零 swap-out）

| 路径 / 运行配置 | 权重磁盘体积 | 峰值 RSS (GiB) | 物理足迹 Peak Footprint (GiB) | MLX GPU 峰值 (GiB) | 冷载峰值风险说明 |
|---|---:|---:|---:|---:|---|
| **MRT3 Python `mrt3_base.mlxfn` (官方 8-bit)** | 2.69 GB (`2.5 GiB`) | **3.93 – 3.96** | **3.67 – 3.71** | **2.72** | 无尖峰，16 GB 极安全 |
| **MRT3 Python `mrt3_base_q4_probe.mlxfn` (4-bit)** | 1.6 GB | **3.03** | **2.78** | **1.79** | 较官方再省 ~1 GB，极适合 16 GB + DAW |
| **MRT3 C++ `benchmark_mlxfn_a2a` (8b / 4b)** | 2.5 GiB / 1.6 GB | `2.90 GB` / `1.90 GB` | `3.20 GB` / `2.21 GB` | — | C++ 较 Python 再省 ~1 GB 系统内存 |
| **MRT3 Python 直载 `mrt3_base.safetensors` (`bf16`/`int8`/`int4`)** | `9.47 GB` (F32) | **19.98 GB** (`max_rss`) | — | 初始化 **19.33 GB** / 稳态 `5.04`/`2.90`/`1.91 GB` | **高危**：`F32→bf16→quantize` 瞬态尖峰导致 16 GB OOM、24 GB 吃紧 |
| **YuE2-MLX `generate` (BF16, 8/32-step)** | 7.26 GB + 530 MB VAE | **7.58 – 7.59** | **9.45 – 10.08** | **10.48** (`11.26 GB`) | 无外置扒谱，已接近 16 GB 机物理上限 |
| **YuE2-MLX `cover` (BF16 + SheetSage2/MERT2)** | 同上 + 扒谱权重 | **8.23** | **10.52 – 10.72** | **10.48** (`11.26 GB`) | 含 SheetSage2 串行卸载，受 `16 GiB` 资源守卫限制 |

> **关键底层发现（`SpectroStream` 量化限制）**：据 [`mrt3_quant_and_cpp_probe.json`](../outputs/mrt3_smoke/mrt3_quant_and_cpp_probe.json) 实证，`checkpoints/mrt3_base.safetensors` 共 `2.368B` 参数（实际加载 `2.359B`），其中 `SpectroStream`（`52.46M` 参数 / `209.85 MB F32`）包含 `168` 层 `Conv2D`/`Conv2DTranspose`（`142.74 MB`）与 `quantizer.embedding`（`67.11 MB`）。MLX `quantize_model()` 仅量化 `nn.Linear`/`Embedding` 而不量化卷积层，且声学波形重建对精度敏感，因此 **`SpectroStream` 必须保留 `float32`**，量化收益全部来自 Depthformer `2.307B` 主干。  
> **注（YuE2-MLX 8-bit 参考）**：本机未保留 `ar-8bit.safetensors`，故 YuE2 实测全量为本地存在的 BF16 权重；根据 `/Users/vanch/yue2-mlx/README.md` 文档记载，8-bit AR 可将 AR 权重由 `4.33 GB` 降至 `2.66 GB` 并把 AR 速度由 `59.4 tok/s` 提至 `83.1 tok/s`（约减少 `1.67 GB` 占用，整流水线仍需约 `~9–10 GB` 统一内存）。

### 5.2 苹果统一内存分档适配矩阵（16GB / 24GB / 32GB / 64GB+）

| MacBook / Mac 内存档位 | MRT3 MLX 推荐部署与实时性 | YuE2-MLX 推荐部署与可行性 | 并发 DAW / 多任务建议 |
|---|---|---|---|
| **16 GB 统一内存**<br>(如 M2/M3/M4 16GB) | **强烈推荐 `.mlxfn`**（首选 `4-bit .mlxfn` `3.03 GiB RSS / 1.79 GiB MLX`；次选官方 `8-bit .mlxfn` `3.96 GiB RSS / 2.72 GiB MLX`）；**禁止直接加载 `checkpoints/*.safetensors`**（`19.33 GB` 峰值必崩）。注意基础版芯片（非 Pro/Max）GPU 带宽较低，4-bit 更易守住 `40 ms` 实时线。 | **勉强/不推荐 BF16**：BF16 实测足迹 `9.45–10.72 GiB` / MLX `10.48 GiB`，极易触发 `16 GiB` 看门狗或 macOS swap；必须使用 `ar-8bit` + `--vae-core-frames 256` + 离线关闭其他大型应用。 | 16 GB 下仅 MRT3 4-bit（C++ `2.21 GB` / Python `3.03 GiB`）有余量与 Logic Pro / Ableton Live 并行。 |
| **24 GB 统一内存**<br>(如 M3/M4 Pro 24GB) | **黄金甜点档**：官方 8-bit `.mlxfn`（`3.96 GiB RSS`）与 4-bit `.mlxfn` 均可全速驻留；不建议运行时直载 `9.47 GB` F32 checkpoint（冷载 `19.98 GB` 会挤压系统缓存）。 | **可稳定运行**：推荐 `ar-8bit`（或关闭后台后跑 BF16 + 8-step），留有 ~`10–13 GiB` 给 macOS 与音频宿主，避免并发跑其他 MLX 服务。 | 可串行交替使用 MRT3 实时即兴伴奏 + YuE2 离线编曲。 |
| **32 GB 统一内存**<br>(如 M4 Pro / M5 Air 32GB) | **全链路无压力**：`.mlxfn` 与 `checkpoints/mrt3_base.safetensors` 均可运行（注意直载 `.safetensors` 仅在初始化有 4.6s 峰值、推理速度 `47–75 ms/step` 不如 `.mlxfn` 快）。 | **完整推荐**：BF16 32-step 整曲生成与 `cover` 扒谱翻唱均可稳态运行（0 swap），可从容承载长序列（`4,000+` tokens，3 分钟整曲）。 | 可常驻 DAW + MRT3 实时插件，或独立批处理 YuE2 整曲。 |
| **64 GB / 128 GB+**<br>(如 M2/M3/M4 Max / Ultra) | **满血低抖动实时性能**：如本机 M3 Max 实测，官方 8-bit 达标率 `96.2%–100.0%`，4-bit `24.85 ms` 中位延迟留出 `15 ms+` 充裕安全边际。 | **生产级满血体验**：32-step BF16 标准母带级整曲生成与多语种 Cover 无任何内存瓶颈。 | 严禁同机多模型抢 GPU 核，建议通过队列串行调度。 |

---

## 6. 音质、响度（LUFS / True Peak）与频谱统计实测

所有 16 个导出 `.wav` 均为 **`48,000 Hz`、双声道立体声、`pcm_s16le`**，全部通过非静音校验且无 NaN/Inf：

| Case ID | 引擎 / 模式 | 时长 (s) | 综合响度 (LUFS) | LRA (LU) | True Peak (dBTP) | Crest Factor (dB) | 立体声相关性 | 频谱质心 (Hz) | 95% 滚降 (Hz) | 20–250Hz 低频占比 (%) | 16–24kHz 超高频占比 (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `yue2_see_tinh_chorus_30s_cover_8step` | YuE2 8-step cover | 29.80 | -13.6 | 3.5 | -0.3 | 16.56 | 0.8533 | 961.5 | 4253.9 | 44.87% | 0.051% |
| `yue2_see_tinh_chorus_30s_cover_32step` | YuE2 32-step cover | 29.80 | -13.6 | 3.5 | -0.0 | 16.88 | 0.8545 | 962.3 | 4253.9 | 44.77% | 0.053% |
| `yue2_see_tinh_vocals_30s_cover_8step` | YuE2 8-step vocal cover | 29.16 | -13.5 | 4.1 | -0.6 | 15.66 | 0.9189 | 812.1 | 4617.2 | 47.82% | 0.006% |
| `yue2_tiaolouji_chorus_28s_cover_8step` | YuE2 8-step ballad cover | 29.16 | -12.1 | 1.1 | +0.1 | 14.70 | 0.8648 | 609.3 | 1511.7 | 44.43% | 0.019% |
| `yue2_see_tinh_chorus_30s_generate_8step` | YuE2 8-step generate | 29.76 | -14.1 | 2.5 | -1.6 | 15.11 | 0.8019 | 717.0 | 3843.8 | 55.05% | 0.023% |
| `yue2_see_tinh_chorus_30s_generate_32step` | YuE2 32-step generate | 29.76 | -14.1 | 2.5 | -1.6 | 15.06 | 0.8018 | 718.0 | 3843.8 | 54.82% | 0.024% |
| `mrt3_see_tinh_chorus_30s_bass` | MRT3 8b (`bass`) | 30.00 | -19.5 | 3.7 | -2.0 | 19.63 | 0.9901 | 451.2 | 2367.2 | **76.50%** | 0.000% |
| `mrt3_see_tinh_chorus_30s_drums` | MRT3 8b (`drums`) | 30.00 | -19.4 | 2.2 | +0.5 | 22.63 | 0.9587 | **1134.0** | **4511.7** | 50.01% | 0.002% |
| `mrt3_see_tinh_chorus_30s_bass_drums_other` | MRT3 8b (`b+d+o`) | 30.00 | -16.0 | 2.2 | +0.8 | 18.36 | 0.9748 | 714.9 | 3339.8 | 68.50% | 0.001% |
| `mrt3_see_tinh_chorus_30s_bass_drums_other_q4` | MRT3 4b (`b+d+o`) | 30.00 | -16.0 | 2.2 | +0.3 | 18.12 | 0.9714 | 627.9 | 3128.9 | 73.34% | 0.001% |
| `mrt3_see_tinh_vocals_30s_bass` | MRT3 8b (`bass`) | 30.00 | -21.7 | 2.4 | +0.5 | 24.52 | 0.9685 | 788.5 | 3539.1 | **64.86%** | 0.005% |
| `mrt3_see_tinh_vocals_30s_drums` | MRT3 8b (`drums`) | 30.00 | -22.4 | 2.1 | +0.4 | 25.16 | 0.9465 | **921.8** | **4453.1** | 68.87% | 0.019% |
| `mrt3_see_tinh_vocals_30s_bass_drums_other` | MRT3 8b (`b+d+o`) | 30.00 | -20.1 | 1.6 | -0.1 | 22.07 | 0.9656 | 741.5 | 3562.5 | 68.39% | 0.010% |
| `mrt3_tiaolouji_chorus_28s_bass` | MRT3 8b (`bass`) | 28.48 | -22.7 | 2.0 | -1.6 | 22.50 | 0.9963 | 175.8 | 457.0 | **90.47%** | 0.000% |
| `mrt3_tiaolouji_chorus_28s_drums` | MRT3 8b (`drums`) | 28.48 | -24.7 | 2.9 | +0.4 | 27.61 | 0.9901 | **958.4** | **5988.3** | 74.46% | 0.001% |
| `mrt3_tiaolouji_chorus_28s_bass_drums_other` | MRT3 8b (`b+d+o`) | 28.48 | -20.5 | 2.0 | +0.2 | 21.66 | 0.9586 | 236.8 | 621.1 | **85.61%** | 0.000% |

**声学洞察**：
1. **分轨角色控制精准有效**：同一首 `tiaolouji_chorus_28s` 下，`bass` 频谱质心仅 `175.8 Hz`（`90.47%` 能量落在 `20–250 Hz`），而 `drums` 质心跃升至 `958.4 Hz`（`95%` 能量延展至 `5988.3 Hz` 军鼓与镲片瞬态）；同一 `see_tinh_chorus_30s` 4-bit 探测版（`-16.0 LUFS`）响度与官方 8-bit 版（`-16.0 LUFS`）保持一致，无静音或响度崩塌。
2. **动态余量与削波特征**：MRT3 因流式输出层内置 `0.5×` 增益衰减，混音叠加空间极大（Crest Factor `18.12–27.61 dB`，LRA `1.6–3.7 LU`，响度 `-24.7` 至 `-16.0 LUFS`），但部分鼓点瞬态在未加限制器时 `True Peak` 可触及 `+0.2` 至 `+0.8 dBTP`，生产宿主混音建议后挂 True Peak Limiter。YuE2-MLX 则直接输出母带级成品响度（`-14.1` 至 `-12.1 LUFS`），除 `tiaolouji_chorus_28s_cover_8step` 出现 `1e-06` 极微弱采样削波（`+0.1 dBTP`）外其余全为零削波。

---

## 7. 场景适用矩阵：实时伴奏流 vs. 离线完整人声编曲

| 应用场景 / Use Case | 推荐方案 | 核心原因与实测依据 |
|---|---|---|
| **现场即兴 Jam / 乐器或人声实时伴奏 (`Live A2A`)** | **MRT3 (`mrt3_base` / 4-bit `.mlxfn`)** | 单帧 `24.85–29.93 ms < 40 ms` 实时线，TTFA `~35 ms`，支持随时切换 `bass`/`drums`/`other` 与风格 Prompt，C++ `hello_a2a` 可直连 `48 kHz` 音频接口 |
| **DAW 插件协同编曲 / 16GB 轻薄本便携创作** | **MRT3 4-bit `.mlxfn` (或官方 8-bit)** | 仅占 `1.79–2.72 GiB` MLX 显存、`3.03–3.96 GiB` 进程 RSS，与宿主软件共存无内存压力 |
| **完整带歌词演唱歌曲生成 / 跨语种 AI 翻唱** | **YuE2-MLX (3B 原生 MLX)** | 支持完整词曲编排、中/英/越/日/韩/俄多语种咬字演唱、SheetSage2 自动扒谱翻唱及 `16–24 kHz` 高解析 Oobleck VAE 解码 |
| **商业母带级质感 Demo / 指定精确 ABC 乐谱渲染** | **YuE2-MLX (32-step BF16)** | `64 NFE` Midpoint ODE 求解保留精细泛音与商业级 `-12` 至 `-14 LUFS` 混音成品感 |
| **先导创作 + 现场扩展混合工作流** | **YuE2-MLX 离线出主干 → MRT3 现场加花/即兴** | 先用 YuE2 离线生成结构化人声/主旋律与分轨，再用 MRT3 围绕提取的人声干声（如 `see_tinh_vocals_30s`）实时叠加不同鼓组与贝斯律动 |

---

# Part II · Complete English Technical Report

## 1. Executive Summary & Architectural Takeaways

On an identical **Apple M3 Max (128 GiB Unified Memory, macOS 27.3 Build `26C5056a`)** under strict single-GPU mutual exclusion (`0 Bytes` system swap-out across every run), we executed **16 controlled benchmark runs** (**10 MRT3 MLX A2A runs** + **6 YuE2-MLX 3B runs**) across 3 shared read-only audio inputs (`see_tinh_chorus_30s`, `see_tinh_vocals_30s`, and `tiaolouji_chorus_28s`):

1. **Streaming Latency vs. Offline Batch Synthesis (2–3 Orders of Magnitude TTFA Gap)**:
   - **MRT3 (`mrt3_base.mlxfn`)** is a true frame-by-frame streaming accompaniment engine (`1920 samples = 40 ms @ 48 kHz` per step): cold start takes **`0.94–1.87 s`**, streaming Time-to-First-Audio (TTFA) is **`34.76–37.86 ms`** (`34.28 ms` in 4-bit, with one `142.60 ms` first-frame JIT outlier), median per-frame end-to-end latency (SpectroStream encode + model step) is **`27.96–29.93 ms`** (**`24.85 ms`** on the 4-bit probe), **`96.21%–100.0%`** of frames stay within the `40.0 ms` (25 Hz) real-time threshold, and streaming RTF is **`0.704–0.777`** (**`0.638`** in 4-bit).
   - **YuE2-MLX (3B BF16)** is an offline whole-song generator (AR semantic planning + global-attention Flow-Matching NAR ODE + chunked FP32 Oobleck VAE): total wall-clock latency for a ~30 s track is **`24.26–42.90 s`** (`TTFA = 24.26–42.90 s`), i.e., **`170.1×–1,251.4×` higher TTFA** across all measured runs (**`206.8×–900.5×`** comparing 8-step `cover` against official 8-bit MRT3). However, excluding transcription and model load, YuE2-MLX 8-step fast mode achieves **`0.585–0.633` pure-generation RTF** (`17.05–18.44 s`), whereas 32-step reference quality runs at **`1.031–1.106` pure-generation RTF** (`30.73–32.91 s`).
2. **Memory Boundaries Across 16 GB – 64 GB+ Macs**:
   - **Pre-exported MRT3 `.mlxfn`** achieves tiny unified memory footprints: official 8-bit `mrt3_base.mlxfn` (`2.69 GB`) uses **`3.93–3.96 GiB` peak RSS**, **`3.67–3.71 GiB` physical footprint**, and **`2.72 GiB` MLX GPU peak**; the 4-bit `mrt3_base_q4_probe.mlxfn` (`1.6 GB`) drops further to **`3.03 GiB` RSS**, **`2.78 GiB` physical footprint**, and **`1.79 GiB` MLX GPU peak** (C++ `benchmark_mlxfn_a2a` reaches `2.21 GB` peak footprint).
   - **Critical Deployment Pitfall**: Loading MRT3 directly from Python `checkpoints/mrt3_base.safetensors` (`9,473.00 MB` F32) spikes to **`19.33 GB` MLX peak / `19.98 GB` RSS** during `F32 → bf16 → quantize` initialization—unsafe on 16 GB Macs and tight on 24 GB Macs. Also, `SpectroStream` (`52.46M` params / `209.85 MB` F32 across 168 `Conv2D`/`Conv2DTranspose` layers + quantizer embedding) is left unquantized in FP32 to preserve waveform fidelity.
   - **YuE2-MLX (local BF16)** consumes **`7.58–8.23 GiB` peak RSS**, **`9.45–10.72 GiB` physical footprint**, and **`10.48 GiB` (`11.26 GB`) MLX GPU peak**. Thus 24 GB–32 GB+ is strongly recommended for comfortable production use (even with `ar-8bit` documented in `yue2-mlx/README.md` reducing AR weights from `4.33 GB` to `2.66 GB`).
3. **Complementary Acoustic & Musical Niches**:
   - **MRT3** excels at controllable real-time instrumental accompaniment (`bass`, `drums`, `bass+drums+other`), concentrating **`64.86%–90.47%`** of energy in `20–250 Hz` when prompted for `bass` and shifting spectral centroid to `921.8–1134.0 Hz` with `4453–5988 Hz` 95% rolloff for `drums`. It runs at conservative headroom (`-24.7` to `-16.0 LUFS`) and does **not** sing lexical lyrics.
   - **YuE2-MLX** excels at offline complete songs and cross-language vocal covers with coherent lyrics, multi-section arrangement, mastering-grade loudness (`-14.1` to `-12.1 LUFS`), and stronger ultrasonic detail above `16 kHz` (`0.006%–0.053%` vs. `0.000%–0.019%`).

---

## 2. Shared Test Corpus & Controlled Methodology

All 3 shared inputs reside read-only under `/Users/vanch/yue2-mlx/inputs/covers/`:
1. **`see_tinh_chorus_30s`** (`see_tinh_chorus_30s.wav`, `30.0000 s`, 44.1 kHz stereo PCM, `-7.5 LUFS`, `+0.8 dBTP`, SHA256 `a0c42f32...`): Upbeat dance-pop full mix.
2. **`see_tinh_vocals_30s`** (`separated/.../vocals.wav`, `30.0000 s`, 44.1 kHz stereo PCM, `-13.4 LUFS`, `-1.4 dBTP`, SHA256 `c3e6db01...`): Isolated vocal stem specifically testing live vocal accompaniment (`MRT3`) vs. vocal-to-full-band cover (`YuE2`).
3. **`tiaolouji_chorus_28s`** (`tiaolouji_chorus_orig.mp3`, `28.5137 s` decoded, 44.1 kHz stereo, `-9.9 LUFS`, `+1.3 dBTP`, SHA256 `f00b62ca...`): Emotional pop ballad mix verifying cross-genre adaptability and `.mp3` resampling compatibility.

Every worker ran in an isolated process monitored via Darwin `proc_pid_rusage` (`phys_footprint`), `host_statistics64` (`swapouts`), `psutil` RSS, and `mlx.core.get_peak_memory()`. Output `.wav` files (`48 kHz`, 2ch `pcm_s16le`) were verified purely on CPU by [`bench/audio_metrics.py`](../bench/audio_metrics.py).

---

## 3. Latency, 25 Hz Frame Budget (`40 ms`), RTF & 30s Generation Time

### 3.1 YuE2-MLX 3B Native Pipeline (6 Runs)

| Case ID | Action / Steps | Audio (s) | Frames | Load (s) | Transcribe (s) | AR (s / tok/s) | NAR (s) | VAE (s) | Pure Gen (s / RTF) | Total Wall (s / RTF) | Norm 30s Wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `yue2_see_tinh_chorus_30s_cover_8step` | `cover` / 8 | 29.7987 | 745 | 4.5636 | 5.8873 | 12.3120 (`60.59`) | 4.3736 | 0.9063 | 17.5919 (`0.5904`) | 31.0166 (`1.0409`) | 31.2262 |
| `yue2_see_tinh_vocals_30s_cover_8step` | `cover` / 8 | 29.1587 | 729 | 4.3563 | 5.6914 | 11.6959 (`62.42`) | 4.4896 | 0.8632 | 17.0487 (`0.5847`) | 29.4891 (`1.0113`) | 30.3400 |
| `yue2_tiaolouji_chorus_28s_cover_8step` | `cover` / 8 | 29.1587 | 729 | 4.3748 | 6.1685 | 13.3348 (`54.74`) | 4.2379 | 0.8713 | 18.4440 (`0.6325`) | 31.3006 (`1.0735`) | 32.2037 |
| `yue2_see_tinh_chorus_30s_cover_32step` | `cover` / 32 | 29.7987 | 745 | 4.4184 | 5.3224 | 11.7930 (`63.26`) | 17.5567 | 1.3755 | 30.7253 (`1.0311`) | 42.9015 (`1.4397`) | 43.1914 |
| `yue2_see_tinh_chorus_30s_generate_8step` | `generate` / 8 | 29.7587 | 744 | 4.7620 | 0.0000 | 12.2050 (`61.04`) | 4.6445 | 1.1389 | 17.9885 (`0.6045`) | 24.2574 (`0.8151`) | 24.4541 |
| `yue2_see_tinh_chorus_30s_generate_32step` | `generate` / 32 | 29.7587 | 744 | 4.8722 | 0.0000 | 11.6637 (`63.87`) | 18.3496 | 2.8941 | 32.9075 (`1.1058`) | 38.9760 (`1.3097`) | 39.2921 |

### 3.2 MRT3 MLX A2A Streaming Accompaniment (10 Runs)

| Case ID | Model / Quant | Role | Audio (s) | Cold Start (s) | Stream TTFA (ms) | Stream Wall (s) | Encode P50 (ms) | Model P50 (ms) | Total P50 / P95 / Max (ms) | `≤40ms` (%) | Stream RTF | Norm 30s Stream (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mrt3_see_tinh_chorus_30s_bass` | `mrt3_base` (8b) | `bass` | 30.00 | 1.0326 | 36.519 | 21.6804 | 3.964 | 24.373 | 28.568 / 31.795 / 44.291 | 99.87% | 0.7227 | 21.6804 |
| `mrt3_see_tinh_chorus_30s_drums` | `mrt3_base` (8b) | `drums` | 30.00 | 1.0049 | 37.659 | 21.1286 | 3.931 | 23.834 | 27.955 / 29.739 / 34.188 | 100.0% | 0.7043 | 21.1286 |
| `mrt3_see_tinh_chorus_30s_bass_drums_other` | `mrt3_base` (8b) | `bass+drums+other` | 30.00 | 1.8706 | 142.602 | 21.7716 | 3.979 | 24.069 | 28.165 / 31.628 / 108.626 | 98.80% | 0.7257 | 21.7716 |
| `mrt3_see_tinh_vocals_30s_bass` | `mrt3_base` (8b) | `bass` | 30.00 | 1.0083 | 36.151 | 21.2790 | 3.948 | 24.063 | 28.145 / 29.860 / 39.612 | 100.0% | 0.7093 | 21.2790 |
| `mrt3_see_tinh_vocals_30s_drums` | `mrt3_base` (8b) | `drums` | 30.00 | 1.0514 | 37.103 | 21.6126 | 4.004 | 24.123 | 28.289 / 32.354 / 40.853 | 99.87% | 0.7204 | 21.6126 |
| `mrt3_see_tinh_vocals_30s_bass_drums_other` | `mrt3_base` (8b) | `bass+drums+other` | 30.00 | 1.0183 | 34.855 | 21.6452 | 3.988 | 24.400 | 28.601 / 30.942 / 48.530 | 99.87% | 0.7215 | 21.6452 |
| `mrt3_tiaolouji_chorus_28s_bass` | `mrt3_base` (8b) | `bass` | 28.48 | 0.9798 | 34.761 | 22.1255 | 4.275 | 25.382 | 29.931 / 37.008 / 71.773 | 96.21% | 0.7769 | 23.3064 |
| `mrt3_tiaolouji_chorus_28s_drums` | `mrt3_base` (8b) | `drums` | 28.48 | 0.9756 | 34.889 | 20.6757 | 3.976 | 24.528 | 28.764 / 30.957 / 46.152 | 99.58% | 0.7260 | 21.7792 |
| `mrt3_tiaolouji_chorus_28s_bass_drums_other` | `mrt3_base` (8b) | `bass+drums+other` | 28.48 | 0.9417 | 37.861 | 21.1954 | 4.066 | 24.770 | 29.154 / 33.765 / 50.734 | 99.30% | 0.7442 | 22.3266 |
| `mrt3_see_tinh_chorus_30s_bass_drums_other_q4` | `mrt3_base_q4_probe` (4b) | `bass+drums+other` | 30.00 | 0.9577 | 34.282 | 19.1303 | 4.105 | 20.538 | 24.846 / 28.039 / 61.844 | 98.67% | 0.6377 | 19.1303 |

- **Pairwise End-to-End Comparison (30s Normalized)**: MRT3 (`21.51–22.47 s` 8-bit mean; `19.13 s` 4-bit) outperforms YuE2 8-step `cover` (`30.34–32.20 s`) by **`1.41×–1.45×`** in wall time and **>200×** in TTFA. Excluding transcription and model load, YuE2 8-step batch synthesis (`17.54–18.98 s` per 30 s) achieves `0.82×–0.84×` the runtime of MRT3 8-bit streaming, yet remains strictly offline/non-streaming.
- **C++ Runtime Parity** ([`mrt3_quant_and_cpp_probe.json`](../outputs/mrt3_smoke/mrt3_quant_and_cpp_probe.json)): `benchmark_mlxfn_a2a` (100 steps) recorded **`27.9–28.3 ms/step`** (`P95 29.9–30.3 ms`, `35.3–35.9 steps/s`) for official `mrt3_base` and **`24.8 ms/step`** (`P95 26.5 ms`, `P99 27.1 ms`, `40.3 steps/s`) for 4-bit `mrt3_base_q4_probe`. `hello_a2a.app` launches natively on macOS 27.3 with `AVAudioFormat` (48 kHz), `WKWebView`, and `MusicCoCa` TFLite XNNPACK.

---

## 4. Memory Footprint & Unified Memory Matrix (16 GB – 64 GB+)

- **Measured Peaks (`0 B` new swap-out)**:
  - **MRT3 Official 8-bit `.mlxfn`**: `3.93–3.96 GiB` RSS / `3.67–3.71 GiB` physical footprint / `2.72 GiB` MLX GPU peak (C++ `3.20 GB` peak footprint).
  - **MRT3 4-bit `.mlxfn` Probe**: `3.03 GiB` RSS / `2.78 GiB` physical footprint / `1.79 GiB` MLX GPU peak (C++ `2.21 GB` peak footprint).
  - **MRT3 Python `checkpoints/mrt3_base.safetensors` (`9.47 GB` F32)**: `19.33 GB` MLX init peak / `19.98 GB` max RSS during F32→BF16→quantize conversion (steady-state `5.04 GB` BF16 / `2.90 GB` INT8 / `1.91 GB` INT4).
  - **YuE2-MLX (BF16)**: `7.58–8.23 GiB` RSS / `9.45–10.72 GiB` physical footprint / `10.48 GiB` (`11.26 GB`) MLX GPU peak. (Upstream `yue2-mlx/README.md` documents `ar-8bit` reducing AR weights `4.33 GB → 2.66 GB` and boosting AR throughput `59.4 → 83.1 tok/s`; `ar-8bit` was absent in this local checkout and not re-measured.)

| Unified Memory Tier | MRT3 MLX Deployment Guidance | YuE2-MLX Deployment Guidance | Concurrent DAW / Workflow Fit |
|---|---|---|---|
| **16 GB** | **Use pre-exported `.mlxfn` only** (`4-bit` `3.03 GiB` RSS / `1.79 GiB` MLX strongly preferred; `8-bit` `3.96 GiB` RSS viable). **Never** load `9.47 GB` F32 `.safetensors` (`19.33 GB` OOM spike). | **Tight / Not recommended in BF16** (`10.48 GiB` MLX peak nears OS pressure); requires `ar-8bit` + `--vae-core-frames 256` with heavy desktop apps closed. | Only MRT3 4-bit leaves comfortable headroom alongside Logic / Ableton. |
| **24 GB** | **Sweet spot** for both official 8-bit and 4-bit `.mlxfn` streaming; avoid F32 checkpoint runtime loading. | **Viable** with `ar-8bit` (or BF16 8-step solo), leaving ~10–13 GiB for macOS + audio tools. | Alternate MRT3 live jamming and YuE2 offline generation serially. |
| **32 GB** | **Effortless** across `.mlxfn` and checkpoint probing (`47–75 ms/step` in Python uncompiled mode vs. `25–30 ms` in `.mlxfn`). | **Full capability**: BF16 32-step full songs and SheetSage2 covers run swap-free (`16 GiB` guard respected). | Supports persistent DAW + MRT3 plugin or standalone YuE2 batching. |
| **64 GB / 128 GB+** | **Maximum real-time stability**: `96.2%–100.0%` <= 40 ms on 8-bit and `24.85 ms` p50 on 4-bit (~15 ms headroom). | **Full production fidelity**: BF16 32-step reference masters + multi-language covers with zero memory pressure. | Run workloads serially via GPU lock to avoid Metal kernel contention. |

---

## 5. Audio Quality, Loudness & Spectral Fidelity

All 16 generated `.wav` outputs (`48,000 Hz`, 2ch `pcm_s16le`) passed strict CPU non-silence and finite checks:
- **Loudness & Headroom**: YuE2-MLX outputs broadcast/streaming-ready levels (`-14.1` to `-12.1 LUFS`, True Peak `-1.6` to `+0.1 dBTP`). MRT3 outputs preserve wide mixing headroom (`-24.7` to `-16.0 LUFS`, LRA `1.6–3.7 LU`, Crest Factor `18.12–27.61 dB`) due to `_float_samples_to_int16` `0.5×` gain scaling; `drums` and full accompaniment peaks occasionally reach `+0.2` to `+0.8 dBTP`, so a downstream true-peak limiter is recommended in DAW chains.
- **Role-Conditioned Spectral Separation (MRT3)**: On `see_tinh_chorus_30s` and `tiaolouji_chorus_28s`, `bass` puts **`76.50%`** and **`90.47%`** of spectral energy below `250 Hz` (`centroid 451.2 Hz` / `175.8 Hz`), whereas `drums` lifts centroid to **`1134.0 Hz`** / **`958.4 Hz`** (`95%` rolloff `4511.7 Hz` / `5988.3 Hz`).
- **High-Frequency Bandwidth**: YuE2's FP32 Oobleck VAE retains slightly more `16–24 kHz` air (`0.006%–0.053%`) than MRT3's SpectroStream (`0.000%–0.019%`).

---

## 6. Applicability Matrix & Reproducibility

| Use Case | Winner | Why (Grounded in Measurements) |
|---|---|---|
| Real-time instrument / vocal jamming | **MRT3 (`mrt3_base` / 4-bit `.mlxfn`)** | `24.85–29.93 ms` median frame latency (`< 40 ms`), `~35 ms` TTFA, live `role` & `MusicCoCa` style steering |
| Low-RAM (16 GB) DAW live accompaniment | **MRT3 4-bit `.mlxfn`** | `1.79 GiB` MLX GPU peak, `3.03 GiB` Python RSS (`2.21 GB` C++ footprint), `0.638` RTF |
| Full lyrical vocals & structured songs | **YuE2-MLX (3B)** | Multi-language sung lyrics, Verse/Chorus structure, SheetSage2 cover transcription, `-12` to `-14 LUFS` full mix |
| Mastering-grade offline score rendering | **YuE2-MLX (32-step BF16)** | Full 64-NFE midpoint ODE + FP32 Oobleck VAE (`16–24 kHz` tail preserved) |

### Reproducibility Commands
```bash
# Dry-run test matrices (CPU-only)
/Users/vanch/yue2-mlx/.runtime/bin/python bench/run_yue2_bench.py --dry-run
/Users/vanch/magenta-rt3-mlx/.venv/bin/python bench/run_mrt3_bench.py --dry-run

# Re-verify all 16 WAV files and regenerate reports/benchmark_results.json (CPU-only)
/Users/vanch/yue2-mlx/.runtime/bin/python bench/aggregate_results.py --reanalyze-audio
```
