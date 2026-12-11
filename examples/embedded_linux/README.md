# Embedded Linux Deployment (Pure C99 + ONNX Runtime C API)

This example runs **Open_KWS Community 500K** on Embedded Linux (ARM64 / ARMv7 / x86_64 — e.g. **Raspberry Pi 4/5, RK3588, RK3566, Allwinner, Orange Pi**) with **zero Python dependencies** and **zero external DSP libraries**.

- `open_kws_c.{h,c}`: Pure C99 implementation of the 40-dim logFbank frontend (built-in 512-point radix-2 FFT), 58-class toneless pinyin tokenizer, and history-independent streaming CTC `sum` decoder (`libc + libm` only).
- `main.c`: Complete CLI runner using the official ONNX Runtime C API (`libonnxruntime.so`).

---

## 1. Prepare ONNX Runtime Prebuilt C Library

Download the official release archive matching your Linux architecture (`onnxruntime-linux-aarch64-<ver>.tgz` for ARM64 or `onnxruntime-linux-x64-<ver>.tgz` for x86_64) from the [ONNX Runtime Releases page](https://github.com/microsoft/onnxruntime/releases) and extract it:

```bash
tar -xzf onnxruntime-linux-aarch64-1.20.1.tgz
```

## 2. Build with CMake

```bash
cd examples/embedded_linux
cmake -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DONNXRUNTIME_DIR=/absolute/path/to/onnxruntime-linux-aarch64-1.20.1
cmake --build build -j4
```

### Cross-Compiling for ARM64 from an x86_64 Host

With an ARM64 GCC cross-toolchain (`aarch64-linux-gnu-gcc`) installed:

```bash
cmake -B build-arm64 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=aarch64-linux-gnu-gcc \
  -DONNXRUNTIME_DIR=/absolute/path/to/onnxruntime-linux-aarch64-1.20.1
cmake --build build-arm64 -j4
```

## 3. Run on a 16 kHz Mono WAV File

Pass space-separated toneless pinyin for any custom Chinese wake words:

```bash
./build/open_kws_cli \
  ../../models/open_kws_500k_community.onnx \
  sample.wav \
  "hai xiao wen" \
  "ni hao wen wen" \
  "da kai kong tiao"
```

## 4. Real-Time Microphone Streaming (ALSA)

For 24/7 microphone wake-up on Embedded Linux:

1. Capture 16 kHz mono PCM16 frames from ALSA (`snd_pcm_readi` or `arecord -f S16_LE -r 16000 -c 1 -t raw`) into a rolling 2.0-second ring buffer (stride `0.2 s`, pad `0.3 s` silence on startup).
2. Call `open_kws_extract_logfbank(...)` and run `OrtSession::Run(...)` to get `(T_out, 58)` log-probabilities.
3. Feed each frame into `open_kws_kw_step(&kw, lp, t)` — scores are strictly bounded (`<= 0.0`) with zero drift on long continuous audio streams.

> **Need MCU / Bare-Metal DSP C SDK (15–47 KB SRAM, no ONNX Runtime)?**
> Visit [QuadraX DeepVoice v3](https://www.quadrax.cn/kws.html) for commercial INT8 C SDKs with far-field & multi-command support.
