"""High-level Open_KWS inference engine (ONNX Runtime + fast length-based thresholds)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import wave

import numpy as np
import onnxruntime as ort

from .decoder import KeywordDecoder, KeywordHit
from .frontend import extract_logfbank
from .pinyin import text_to_token_ids

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "open_kws_500k_community.onnx"

# Fast length-based threshold lookup table (token_len -> threshold) for community 500K model.
# Calibrated on 10.96h Mandarin negative speech across 30 diverse non-benchmark keywords.
FAST_THRESHOLD_TABLE: Dict[str, Dict[int, float]] = {
    "0.2": {4: -0.227, 6: -2.065, 8: -2.374, 10: -2.374},
    "1.0": {4: -1.119, 6: -2.422, 8: -2.602, 10: -2.602},
    "3.0": {4: -1.421, 6: -2.765, 8: -2.849, 10: -2.849},
}


def fast_threshold(num_tokens: int, fa_level: str = "1.0") -> float:
    """Estimate threshold by phoneme token length (matches web quick-threshold UX)."""
    table = FAST_THRESHOLD_TABLE.get(str(fa_level), FAST_THRESHOLD_TABLE["1.0"])
    keys = sorted(table)
    if num_tokens <= keys[0]:
        return table[keys[0]]
    if num_tokens >= keys[-1]:
        return table[keys[-1]]
    for lo, hi in zip(keys[:-1], keys[1:]):
        if lo <= num_tokens <= hi:
            ratio = (num_tokens - lo) / float(hi - lo)
            return round(table[lo] + ratio * (table[hi] - table[lo]), 4)
    return table[keys[-1]]


def read_wav_16k(path: str | Path) -> np.ndarray:
    """Read 16 kHz mono PCM16 WAV using stdlib wave (fallback to soundfile if installed)."""
    p = Path(path)
    try:
        with wave.open(str(p), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        if sw == 2 and sr == 16000:
            x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            if ch > 1:
                x = x.reshape(-1, ch).mean(axis=1)
            return x
    except wave.Error:
        pass
    import soundfile as sf

    x, sr = sf.read(str(p), dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != 16000:
        n_new = int(round(len(x) * 16000 / sr))
        x = np.interp(np.linspace(0, len(x) - 1, n_new), np.arange(len(x)), x).astype(np.float32)
    return x


class OpenKWSEngine:
    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        num_threads: int = 1,
    ) -> None:
        self.model_path = Path(model_path)
        self.fps = 25.0
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(num_threads)
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    def infer_log_probs(
        self,
        wav: np.ndarray,
        pad_head_sec: float = 0.3,
        pad_tail_sec: float = 0.3,
    ) -> np.ndarray:
        """Compute (T', 58) log_probs from 16 kHz mono float32 waveform."""
        x = np.asarray(wav, dtype=np.float32).reshape(-1)
        parts = []
        if pad_head_sec > 0:
            parts.append(np.zeros(int(round(pad_head_sec * 16000)), dtype=np.float32))
        parts.append(x)
        if pad_tail_sec > 0:
            parts.append(np.zeros(int(round(pad_tail_sec * 16000)), dtype=np.float32))
        x = np.concatenate(parts) if len(parts) > 1 else x
        feats = extract_logfbank(x)
        if feats.shape[0] == 0:
            return np.zeros((0, 58), dtype=np.float32)
        out = self.session.run(None, {"logfbank": feats[None, :, :]})[0]
        return out[0]

    def compile_keywords(
        self,
        keywords: Sequence[str],
        fa_level: str = "1.0",
        custom_thresholds: Optional[Dict[str, float]] = None,
    ) -> List[Tuple[str, List[int], float]]:
        compiled: List[Tuple[str, List[int], float]] = []
        custom = custom_thresholds or {}
        for kw in keywords:
            toks, _py, _nsyl = text_to_token_ids(kw)
            thr = custom[kw] if kw in custom else fast_threshold(len(toks), fa_level=fa_level)
            compiled.append((kw, toks, thr))
        return compiled

    def detect_wav(
        self,
        wav_path: str | Path,
        keywords: Sequence[str],
        fa_level: str = "1.0",
        custom_thresholds: Optional[Dict[str, float]] = None,
        pad_head_sec: float = 0.3,
        pad_tail_sec: float = 0.3,
        refractory_sec: float = 1.0,
    ) -> List[KeywordHit]:
        wav = read_wav_16k(wav_path)
        lp = self.infer_log_probs(wav, pad_head_sec=pad_head_sec, pad_tail_sec=pad_tail_sec)
        compiled = self.compile_keywords(keywords, fa_level=fa_level, custom_thresholds=custom_thresholds)
        decoder = KeywordDecoder(compiled, fps=self.fps, refractory_sec=refractory_sec)
        return decoder.detect(lp)
