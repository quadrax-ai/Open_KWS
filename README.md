# Open_KWS

**Open-source zero-shot configurable Mandarin Keyword Spotting (KWS)** — add or change arbitrary Chinese wake words and command words on the fly with **no retraining**, powered by pure NumPy + ONNX Runtime.

> **在线体验商业版 / Try Commercial DeepVoice v3 Live in Browser:** [QuadraX KWS PlayGround (quadrax.cn/kws.html)](https://www.quadrax.cn/kws.html)

---

## Highlights / 核心特性

- **Zero-Shot Custom Keywords (零样本自定义唤醒词)**: Pass any Chinese text (e.g. `嗨小问`, `打开空调`) or toneless pinyin (`hai xiao wen`). No keyword-specific training or audio enrollment required.
- **Ultra-Fast CPU Inference (极速纯 CPU 推理)**: Single-thread CPU **RTF = 0.00124 (809× real-time)** — processes 10 seconds of 16 kHz audio in **12.36 ms** (9.48 ms frontend + ONNX + 2.87 ms 2-keyword streaming CTC decoder) on Apple Silicon CPU.
- **Lightweight Footprint (轻量级模型)**: `480,234` parameters (~469 KB INT8 weights; 1.88 MB FP32 ONNX with embedded CMVN & log-softmax), 25 fps output.
- **History-Independent Streaming Decoder (无历史漂移流式解码)**: Pure-NumPy filler-normalized streaming CTC `sum` decoder with duration bounds — bounded scores (`<= 0.0`) that stay stable over arbitrarily long continuous audio streams.
- **Quick Length-Based Thresholds (快速阈值查表)**: Out-of-the-box `fast_threshold()` lookup across `0.2 / 1.0 / 3.0 FA/h` tiers, plus a keyword linter (`tools/keyword_linter.py`) to flag short or high-FA wake words before deployment.

---

## Architecture & Pipeline / 技术原理简介

1. **Acoustic Features / 语音特征 (`open_kws/frontend.py`)**
   - 输入 `16 kHz` 单声道音频，经过 `0.97` 预加重后按 **25 ms 窗长（400 samples）/ 10 ms 帧移（160 samples）** 分帧（100 fps）。
   - 执行 **512 点 FFT** 计算功率谱，经 40 通道 Mel 三角滤波器组取自然对数，得到 **40 维 logFbank** 特征（均值方差归一化 CMVN 已固化在 ONNX 模型内部，前端无需额外统计）。
2. **Model Structure & Vocabulary / 模型结构与词表 (`models/open_kws_500k_community.onnx`)**
   - 采用轻量级 **DSCNN + FSMN（深度可分离卷积 + 时序记忆网络）** 声学结构（`480,234` 参数，FP32 ONNX 1.88 MB / INT8 约 469 KB），内置 **4× 时域下采样**，输出帧率为 **25 fps**（每帧 40 ms）。
   - 输入张量 `logfbank: [B, T, 40]`，输出张量 `log_probs: [B, T_out, 58]`（已内置 CMVN 与 `log_softmax`）。
   - 词表为 **58 类无声调普通话声韵母**：`<blank>` (0) + 21 个声母 + 36 个韵母（支持中文自动转拼音或直接输入无声调拼音）。
3. **Streaming Decoding / 主要解码方式 (`open_kws/decoder.py`)**
   - **无历史漂移流式 CTC `sum` 解码（Filler-Normalized Streaming CTC）**：将目标唤醒词拆分为长度 $L$ 的声韵母序列并构建 $2L+1$ 状态 CTC 拓扑（支持从任意帧的自由语音 Filler 状态直接进入，并支持跳过 `<blank>` 转移）。
   - 每一帧以全词表 `logsumexp` 作为自由语音背景（Filler）对数似然基准进行归一化，对前向路径执行 `logaddexp` 求和并除以音素长度 $L$，使输出得分严格有界（$\le 0.0$），在任意长度连续音频流上无历史累积漂移。
   - 结合起止时长约束（`[min_f, max_f]`）与不应期（默认 `1.0 s`）抑制短片段误触与重复触发，并配合 `fast_threshold()` 查表即可开箱使用（默认推理在音频首尾各补 `0.3 s` 静音以保证边界音素完整）。

---

## Benchmarks / 公开基准对比

### 1. WenetPhrase 5k Open-Vocabulary KWS (4,782 Tight-Cut Clips, 1:1 Easy/Hard)

Evaluated **zero-shot** on the exact same 4,782-clip WenetPhrase Easy/Hard benchmark (`0.3 s` silence padded on both head and tail):

| Model | Params | Easy AUC | Easy EER | Easy FRR @1% FAR | Easy FRR @5% FAR | Hard AUC | Hard EER | Availability |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Open_KWS Community 500K** | **480K** | **99.44%** | **3.37%** | **7.84%** | **2.47%** | 73.79% | 32.04% | **Open-Source (Apache-2.0, this repo)** |
| **QuadraX DeepVoice v3 500K** | 483K | 99.09% | 4.43% | 10.73% | 4.10% | **76.56%** | **29.57%** | [Commercial SDK / PlayGround](https://www.quadrax.cn/kws.html) |
| **sherpa-onnx Zipformer 3.3M (INT8)** | 3.3M | 93.19% | 11.98% | 13.48% | 12.93% | **91.58%** | **12.54%** | Open-Source (k2-fsa, 10,000h, RTF ~0.19) |

> With `0.5 s` head/tail silence padding on WenetPhrase, **Open_KWS Community 500K** reaches **Easy AUC = 99.61% / EER = 2.80% / FRR@1%FAR = 5.83%**.

### 2. MobvoiHotwords Far-Field Streaming (800 pos + 10.96h neg, Zero-Shot)

All models below are evaluated **zero-shot** (never trained on MobvoiHotwords keywords) on **OpenSLR 87 MobvoiHotwords** far-field test set (`1m / 3m / 5m × TV / music` + **10.96 hours** continuous negative speech, history-independent streaming):

| Model | Params | INT8 Weights | SRAM | Compute | Mobvoi @0.2 FA/h | Mobvoi @1.0 FA/h | Mobvoi @5.0 FA/h | Availability |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Open_KWS Community 500K** | 480K | ~469 KB | — | — | 63.0% | 75.0% | 84.8% | **Open-Source (Apache-2.0, this repo)** |
| **QuadraX DeepVoice v3 128K** | 107K | 111 KB | 15.4 KB | 25.2 MMAC/s | 73.3% | 81.1% | — | [Commercial SDK / PlayGround](https://www.quadrax.cn/kws.html) |
| **QuadraX DeepVoice v3 180K** | 175K | 179 KB | 28.7 KB | 20.8 MMAC/s | — | 84.3% | — | [Commercial SDK / PlayGround](https://www.quadrax.cn/kws.html) |
| **QuadraX DeepVoice v3 500K** | 483K | 486 KB | 47.0 KB | 60.6 MMAC/s | **78.0%** | **82.9%** | **91.9%** | [Commercial SDK / PlayGround](https://www.quadrax.cn/kws.html) |

> **Community vs. Commercial:** `open_kws_500k_community.onnx` is trained purely on open-source Mandarin speech & noise corpora (~265h) and is ideal for local prototyping, near-field commands, and custom wake-word evaluation. For noisy far-field production, confusable/tonal hard-negative rejection, ultra-low-power MCU/DSP deployment (15–47 KB SRAM), or multi-command wake-up (50+ commands), try **QuadraX DeepVoice v3** live at [https://www.quadrax.cn/kws.html](https://www.quadrax.cn/kws.html).

---

## Community Edition Detailed Benchmarks / 社区版详细评测

### 1. MobvoiHotwords Far-Field Breakdown (800 pos + 10.96h neg, per-word calibrated)

| Operating Point | Overall Recall | `嗨小问` | `你好问问` | 1m TV | 1m Music | 3m TV | 3m Music | 5m TV | 5m Music |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0.2 FA/h** | 63.00% | 57.07% | 69.45% | 77.07% | 63.64% | 62.80% | 59.62% | 61.25% | 49.14% |
| **0.5 FA/h** | 68.88% | 64.75% | 73.37% | 80.25% | 70.71% | 68.29% | 66.35% | 67.50% | 56.90% |
| **1.0 FA/h** | 75.00% | 71.22% | 79.11% | 84.08% | 76.77% | 78.05% | 67.31% | 72.50% | 67.24% |
| **3.0 FA/h** | 81.38% | 80.10% | 82.77% | 89.17% | 86.87% | 82.32% | 75.00% | 79.38% | 73.28% |
| **5.0 FA/h** | 84.75% | 83.69% | 85.90% | 91.72% | 90.91% | 83.54% | 80.77% | 81.88% | 79.31% |

### 2. CPU Single-Thread Latency (10s 16 kHz Audio)

- Frontend (logFbank) + ONNX Runtime (1 thread, with `0.3 s` head/tail silence padding): **9.48 ms**
- Streaming CTC `sum` Decoder (2 keywords): **2.87 ms**
- **Total**: **12.36 ms** (**RTF = 0.00124**, **809× real-time**)

---

## Quickstart / 快速上手

### Install

```bash
pip install -r requirements.txt
```

### 1. Check Your Custom Keywords & Recommended Thresholds

```bash
python tools/keyword_linter.py 嗨小问 你好问问 打开空调 因为
```

### 2. Run Detection on WAV Files

```bash
python demo_wav.py path/to/audio.wav -k 嗨小问 你好问问 --fa-level 1.0
```

You can also override the quick threshold manually:

```bash
python demo_wav.py path/to/audio.wav -k 打开空调 关闭灯光 --threshold -2.40
```

### 3. Python API

```python
from open_kws import OpenKWSEngine

engine = OpenKWSEngine(num_threads=1)
hits = engine.detect_wav(
    "sample.wav",
    keywords=["嗨小问", "你好问问", "打开空调"],
    fa_level="1.0",
)
for hit in hits:
    print(f"{hit.time_sec:.2f}s  {hit.name}  score={hit.score:.3f} (thr={hit.threshold:.3f})")
```

### 4. Reproduce MobvoiHotwords Benchmark

Download [OpenSLR 87 (MobvoiHotwords)](https://www.openslr.org/87/), prepare `pos.jsonl` and `neg.jsonl`, and run:

```bash
python eval/evaluate_mobvoi.py \
  --pos-jsonl /path/to/pos.jsonl \
  --neg-jsonl /path/to/neg.jsonl \
  --fast-threshold \
  --out-json mobvoi_results.json
```

---

## Deployment Examples / 端侧部署示例与教程

| Platform | Language & Runtime | Core Dependencies | Guide |
|---|---|---|---|
| **Embedded Linux** (ARM64 / x86_64) | Pure **C99** + CMake + ONNX Runtime C API | `libc` + `libm` + `libonnxruntime.so` | [`examples/embedded_linux/README.md`](examples/embedded_linux/README.md) |
| **Android** (ARM64-v8a / armeabi-v7a) | **Kotlin** + `onnxruntime-android` AAR (optional NDK/JNI reusing C99 core) | `com.microsoft.onnxruntime:onnxruntime-android` | [`examples/android/README.md`](examples/android/README.md) |

- **Zero-dependency C99 core** (`examples/embedded_linux/open_kws_c.{h,c}`): implements 40-dim logFbank (with built-in radix-2 FFT), 58-class toneless pinyin tokenizer, `fast_threshold()`, and streaming CTC `sum` decoder — verified against Python (`logFbank max_diff = 3.34e-5`, `CTC score max_diff = 5.14e-7`, 0 tokenizer mismatches).
- **Android ready** (`examples/android/`): drop `open_kws_500k_community.onnx` into `app/src/main/assets/`, copy `OpenKwsCore.kt` & `OpenKwsEngine.kt`, and run real-time `AudioRecord` wake-word spotting on-device.

---

## Repository Structure / 目录结构

```text
Open_KWS/
├── models/
│   └── open_kws_500k_community.onnx   # Community 500K acoustic model (FP32 ONNX, 1.88 MB)
├── open_kws/
│   ├── frontend.py                    # Pure-NumPy 40-dim logFbank frontend (16 kHz)
│   ├── pinyin.py                      # 58-class toneless Mandarin initial/final tokenizer
│   ├── decoder.py                     # History-independent streaming CTC decoder
│   └── engine.py                      # High-level ONNX Runtime engine & fast_threshold()
├── examples/
│   ├── embedded_linux/                # Pure-C99 frontend/tokenizer/CTC + ORT C API CLI & CMake
│   └── android/                       # Kotlin ORT Android engine + AudioRecord tutorial & JNI guide
├── tools/
│   └── keyword_linter.py              # Wake-word quality checker & quick-threshold advisor
├── eval/
│   └── evaluate_mobvoi.py             # MobvoiHotwords benchmark reproduction script
├── demo_wav.py                        # CLI demo for 16 kHz WAV files
├── requirements.txt
└── LICENSE                            # Apache-2.0
```

---

## License & Commercial Licensing / 开源协议与商业合作

- **Open_KWS Community Edition** (code and `open_kws_500k_community.onnx`) is released under the **Apache-2.0 License**.
- For commercial **QuadraX DeepVoice v3** models (111 KB – 486 KB INT8, MCU/DSP C SDK, far-field & multi-command production models, and online browser demo), visit **[https://www.quadrax.cn/kws.html](https://www.quadrax.cn/kws.html)**.
