#!/usr/bin/env python3
"""Evaluate Open_KWS on MobvoiHotwords (OpenSLR 87) JSONL manifests.

Manifest format (one JSON object per line):
  pos.jsonl: {"wav": "/path/to.wav", "keyword": "hai xiao wen", "distance": "1m", "noise_type": "TV", ...}
  neg.jsonl: {"wav": "/path/to.wav", "duration": 4.2, ...}
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from open_kws import DEFAULT_MODEL_PATH, KeywordDecoder, OpenKWSEngine, fast_threshold, read_wav_16k, text_to_token_ids


def load_jsonl(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def count_streaming_fas(traces: List[np.ndarray], k_idx: int, thr: float, ref_frames: int = 25) -> int:
    total = 0
    for tr in traces:
        idx = np.flatnonzero(tr[:, k_idx] >= thr)
        if idx.size == 0:
            continue
        last = -10**9
        for t in idx:
            if t - last >= ref_frames:
                total += 1
                last = int(t)
    return total


def calibrate_threshold(
    traces: List[np.ndarray], k_idx: int, neg_hours: float, target_fa_per_h: float, ref_frames: int = 25
) -> Tuple[float, int]:
    max_allowed = int(np.floor(target_fa_per_h * neg_hours + 1e-9))
    lo, hi = -8.0, 0.05
    if count_streaming_fas(traces, k_idx, hi, ref_frames) > max_allowed:
        return hi, count_streaming_fas(traces, k_idx, hi, ref_frames)
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        if count_streaming_fas(traces, k_idx, mid, ref_frames) <= max_allowed:
            hi = mid
        else:
            lo = mid
    return float(hi), int(count_streaming_fas(traces, k_idx, hi, ref_frames))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Evaluate Open_KWS on MobvoiHotwords JSONL manifests.")
    ap.add_argument("--pos-jsonl", type=Path, required=True, help="Positive utterances manifest.")
    ap.add_argument("--neg-jsonl", type=Path, required=True, help="Negative speech manifest.")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="ONNX model path.")
    ap.add_argument("--threads", type=int, default=1, help="CPU threads for ONNX Runtime.")
    ap.add_argument(
        "--fast-threshold",
        action="store_true",
        help="Also evaluate zero-calibration fast_threshold() across 0.2 / 1.0 / 3.0 FA/h tiers.",
    )
    ap.add_argument("--out-json", type=Path, default=None, help="Optional output JSON path.")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    engine = OpenKWSEngine(model_path=args.model, num_threads=args.threads)

    pos_items = load_jsonl(args.pos_jsonl)
    neg_items = load_jsonl(args.neg_jsonl)
    kw_list = sorted({x["keyword"] for x in pos_items if x.get("keyword")})
    kw_to_i = {k: i for i, k in enumerate(kw_list)}
    compiled = [(k, text_to_token_ids(k)[0], -1.0) for k in kw_list]
    decoder = KeywordDecoder(compiled, fps=engine.fps, refractory_sec=1.0, mode="sum")

    t0 = time.perf_counter()
    pos_max = np.empty((len(pos_items), len(kw_list)), dtype=np.float32)
    for i, item in enumerate(pos_items):
        lp = engine.infer_log_probs(read_wav_16k(item["wav"]), pad_tail_sec=0.3)
        pos_max[i] = decoder.trace(lp).max(axis=0)

    neg_traces: List[np.ndarray] = []
    neg_sec = 0.0
    for item in neg_items:
        wav = read_wav_16k(item["wav"])
        neg_sec += float(item.get("duration", len(wav) / 16000.0))
        lp = engine.infer_log_probs(wav, pad_tail_sec=0.3)
        neg_traces.append(decoder.trace(lp))
    neg_hours = neg_sec / 3600.0
    print(f"Evaluated {len(pos_items)} pos + {len(neg_items)} neg ({neg_hours:.2f}h) in {time.perf_counter()-t0:.1f}s")

    results: Dict[str, object] = {
        "n_pos": len(pos_items),
        "n_neg": len(neg_items),
        "neg_hours": round(neg_hours, 4),
        "calibrated": {},
    }

    for target in (0.2, 0.5, 1.0, 3.0, 5.0):
        thrs, fas = {}, {}
        for i, k in enumerate(kw_list):
            thr, cnt = calibrate_threshold(neg_traces, i, neg_hours, target)
            thrs[k] = round(thr, 4)
            fas[k] = round(cnt / neg_hours, 4)
        hits = 0
        by_kw, tot_kw = defaultdict(int), defaultdict(int)
        by_cond, tot_cond = defaultdict(int), defaultdict(int)
        for idx, item in enumerate(pos_items):
            k = item["keyword"]
            tot_kw[k] += 1
            cond = f"{item.get('distance', 'unk')}_{item.get('noise_type', 'unk')}"
            tot_cond[cond] += 1
            if pos_max[idx, kw_to_i[k]] >= thrs[k]:
                hits += 1
                by_kw[k] += 1
                by_cond[cond] += 1
        rec = round(hits / len(pos_items) * 100.0, 2)
        results["calibrated"][str(target)] = {
            "overall_recall": rec,
            "thresholds": thrs,
            "actual_fa_per_h": fas,
            "per_keyword_recall": {k: round(by_kw[k] / tot_kw[k] * 100.0, 2) for k in kw_list},
            "by_condition": {c: round(by_cond[c] / tot_cond[c] * 100.0, 2) for c in sorted(tot_cond)},
        }
        print(f"  Calibrated @{target:>3} FA/h: recall={rec:5.2f}%  per_kw={results['calibrated'][str(target)]['per_keyword_recall']}")

    if args.fast_threshold:
        results["fast_threshold"] = {}
        for fa_str in ("0.2", "1.0", "3.0"):
            thrs = {k: fast_threshold(len(text_to_token_ids(k)[0]), fa_str) for k in kw_list}
            fas = {k: round(count_streaming_fas(neg_traces, kw_to_i[k], thrs[k]) / neg_hours, 4) for k in kw_list}
            hits = sum(
                1 for idx, item in enumerate(pos_items)
                if pos_max[idx, kw_to_i[item["keyword"]]] >= thrs[item["keyword"]]
            )
            rec = round(hits / len(pos_items) * 100.0, 2)
            mean_fa = round(float(np.mean(list(fas.values()))), 4)
            results["fast_threshold"][fa_str] = {
                "overall_recall": rec,
                "mean_fa_per_h": mean_fa,
                "thresholds": thrs,
                "actual_fa_per_h": fas,
            }
            print(f"  Fast-Threshold tier={fa_str}: recall={rec:5.2f}%  actual_mean_FA/h={mean_fa:.3f}")

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
