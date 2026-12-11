"""History-independent streaming CTC keyword scorer (pure NumPy, sum/max modes)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

NEG_INF = np.float32(-1e4)


@dataclass
class KeywordHit:
    name: str
    frame: int
    time_sec: float
    score: float
    threshold: float


class KeywordDecoder:
    """Streaming CTC keyword decoder with history-independent filler normalization.

    In default `mode="sum"`, scores equal the length-normalized CTC forward log-probability
    relative to the free-speech filler (logsumexp(log_probs) == 0 for log-softmax), keeping
    scores strictly bounded (<= 0.0) and stable on arbitrarily long audio streams.
    """

    def __init__(
        self,
        keywords: Sequence[tuple[str, Sequence[int], float]],
        fps: float = 25.0,
        refractory_sec: float = 1.0,
        mode: str = "sum",
        blank_id: int = 0,
    ) -> None:
        if mode not in ("sum", "max"):
            raise ValueError(f"Unsupported mode: {mode!r} (expected 'sum' or 'max')")
        self.fps = float(fps)
        self.refractory_frames = int(round(refractory_sec * self.fps))
        self.mode = mode
        self.blank_id = int(blank_id)
        self.names: List[str] = []
        self.thresholds: List[float] = []
        self._ext: List[np.ndarray] = []
        self._skip: List[np.ndarray] = []
        self._lens: List[int] = []
        self._min_f: List[int] = []
        self._max_f: List[int] = []

        for name, toks, thr in keywords:
            tok_arr = np.asarray(toks, dtype=np.int32)
            L = int(tok_arr.size)
            if L == 0:
                continue
            S = 2 * L + 1
            ext = np.full(S, self.blank_id, dtype=np.int32)
            ext[1::2] = tok_arr
            skip = np.zeros(S, dtype=bool)
            if S >= 3:
                skip[2:] = (ext[2:] != self.blank_id) & (ext[2:] != ext[:-2])
            skip[1] = True  # s=1 can enter directly from filler (score 0)
            self.names.append(name)
            self.thresholds.append(float(thr))
            self._ext.append(ext)
            self._skip.append(skip)
            self._lens.append(L)
            self._min_f.append(max(L // 2 + 1, int(0.06 * self.fps * L)))
            self._max_f.append(int(self.fps * (0.35 * L + 0.6)))

    def trace(self, log_probs: np.ndarray) -> np.ndarray:
        """Compute (T, K) per-frame normalized keyword scores."""
        lp = np.asarray(log_probs, dtype=np.float32)
        T = lp.shape[0]
        K = len(self.names)
        out = np.full((T, K), NEG_INF, dtype=np.float32)
        if T == 0 or K == 0:
            return out

        if self.mode == "max":
            rel = lp - lp.max(axis=-1, keepdims=True)
        else:
            # For log-softmax, logsumexp(lp) == 0. Compute explicitly for numerical safety.
            m_lp = lp.max(axis=-1, keepdims=True)
            filler = m_lp + np.log(np.exp(lp - m_lp).sum(axis=-1, keepdims=True))
            rel = lp - filler

        for k in range(K):
            ext = self._ext[k]
            skip = self._skip[k]
            L = self._lens[k]
            inv_L = np.float32(1.0 / L)
            min_f = self._min_f[k]
            max_f = self._max_f[k]
            S = ext.size

            r = np.full(S, NEG_INF, dtype=np.float32)
            st = np.zeros(S, dtype=np.int32)
            c1 = np.empty(S, dtype=np.float32)
            c2 = np.empty(S, dtype=np.float32)
            s1 = np.empty(S, dtype=np.int32)
            s2 = np.empty(S, dtype=np.int32)

            for t in range(T):
                em = rel[t, ext]
                # c1: transition from s-1 (s=0 enters from filler at score 0)
                c1[0] = 0.0
                c1[1:] = r[:-1]
                s1[0] = t
                s1[1:] = st[:-1]
                s1[1] = t  # entering first phoneme unit marks start frame

                # c2: skip-blank transition from s-2 (s=1 enters from filler at score 0)
                c2[0] = NEG_INF
                c2[1] = 0.0
                if S >= 3:
                    c2[2:] = r[:-2]
                c2 = np.where(skip, c2, NEG_INF)
                s2[0] = t
                s2[1] = t
                if S >= 3:
                    s2[2:] = st[:-2]

                m01 = c1 > r
                b01 = np.where(m01, c1, r)
                st01 = np.where(m01, s1, st)
                m2 = c2 > b01
                st = np.where(m2, s2, st01)

                if self.mode == "max":
                    best = np.where(m2, c2, b01)
                else:
                    best = np.logaddexp(np.logaddexp(r, c1), c2)

                r = np.maximum(best + em, NEG_INF)

                a, b = r[S - 1], r[S - 2]
                if self.mode == "max":
                    sc = (a if a >= b else b) * inv_L
                    st_end = st[S - 1] if a >= b else st[S - 2]
                else:
                    sc = np.logaddexp(a, b) * inv_L
                    st_end = st[S - 2] if b > a else st[S - 1]

                dur = (t + 1) - int(st_end)
                if min_f <= dur <= max_f:
                    out[t, k] = sc

        return out

    def detect(self, log_probs: np.ndarray) -> List[KeywordHit]:
        """Run greedy non-overlapping keyword detection on a (T, V) log_probs sequence."""
        tr = self.trace(log_probs)
        T, K = tr.shape
        hits: List[KeywordHit] = []
        last_fire = [-10**9] * K
        for t in range(T):
            best_k = -1
            best_margin = 0.0
            for k in range(K):
                if t - last_fire[k] < self.refractory_frames:
                    continue
                margin = float(tr[t, k]) - self.thresholds[k]
                if margin >= 0.0 and (best_k < 0 or margin > best_margin):
                    best_k = k
                    best_margin = margin
            if best_k >= 0:
                hits.append(
                    KeywordHit(
                        name=self.names[best_k],
                        frame=t,
                        time_sec=round(t / self.fps, 3),
                        score=round(float(tr[t, best_k]), 4),
                        threshold=round(self.thresholds[best_k], 4),
                    )
                )
                last_fire[best_k] = t
        return hits
