"""Pure-NumPy logFbank frontend (16 kHz, 25 ms window, 10 ms hop, 40 Mel filters)."""
from __future__ import annotations

import math
from typing import Optional

import numpy as np


def _hz2mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def _mel2hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def build_mel_filterbank(
    nfilt: int = 40,
    nfft: int = 512,
    samplerate: int = 16000,
    lowfreq: float = 0.0,
    highfreq: Optional[float] = None,
) -> np.ndarray:
    highfreq = highfreq or samplerate / 2.0
    melpoints = np.linspace(_hz2mel(lowfreq), _hz2mel(highfreq), nfilt + 2)
    bins = np.floor((nfft + 1) * _mel2hz(melpoints) / samplerate)
    fbank = np.zeros((nfilt, nfft // 2 + 1), dtype=np.float64)
    for j in range(nfilt):
        b0, b1, b2 = int(bins[j]), int(bins[j + 1]), int(bins[j + 2])
        if b1 > b0:
            for i in range(b0, b1):
                fbank[j, i] = (i - b0) / (b1 - b0)
        if b2 > b1:
            for i in range(b1, b2):
                fbank[j, i] = (b2 - i) / (b2 - b1)
    return fbank.astype(np.float32)


_DEFAULT_FBANK = build_mel_filterbank(40, 512, 16000)


def extract_logfbank(
    wav: np.ndarray,
    sr: int = 16000,
    winlen: float = 0.025,
    winstep: float = 0.010,
    nfilt: int = 40,
    nfft: int = 512,
    preemph: float = 0.97,
) -> np.ndarray:
    """Extract (T, 40) float32 logFbank features from 16 kHz mono float32 audio."""
    sig = np.asarray(wav, dtype=np.float32).reshape(-1)
    if sig.size == 0:
        return np.zeros((0, nfilt), dtype=np.float32)

    pre = np.empty_like(sig)
    pre[0] = sig[0]
    if sig.size > 1:
        pre[1:] = sig[1:] - preemph * sig[:-1]

    frame_len = int(round(winlen * sr))
    frame_step = int(round(winstep * sr))
    slen = pre.size
    numframes = 1 if slen <= frame_len else 1 + int(math.ceil((slen - frame_len) / frame_step))
    padlen = (numframes - 1) * frame_step + frame_len
    if padlen > slen:
        pre = np.concatenate([pre, np.zeros(padlen - slen, dtype=np.float32)])

    # Zero-copy strided framing
    strides = (frame_step * pre.strides[0], pre.strides[0])
    frames = np.lib.stride_tricks.as_strided(pre, shape=(numframes, frame_len), strides=strides)

    spec = np.fft.rfft(frames, n=nfft, axis=-1)
    pspec = (spec.real.astype(np.float32) ** 2 + spec.imag.astype(np.float32) ** 2) / float(nfft)
    fb = _DEFAULT_FBANK if (nfilt == 40 and nfft == 512 and sr == 16000) else build_mel_filterbank(nfilt, nfft, sr)
    feat = pspec @ fb.T
    feat = np.maximum(feat, np.float32(2.220446049250313e-16))
    return np.log(feat).astype(np.float32)
