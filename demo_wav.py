#!/usr/bin/env python3
"""Run custom Mandarin keyword spotting on one or more 16 kHz WAV files."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from open_kws import DEFAULT_MODEL_PATH, OpenKWSEngine, fast_threshold, text_to_token_ids


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Open_KWS demo: zero-shot custom Mandarin keyword spotting on WAV files."
    )
    ap.add_argument("wavs", nargs="+", help="Path(s) to 16 kHz WAV file(s).")
    ap.add_argument(
        "-k",
        "--keywords",
        nargs="+",
        required=True,
        help="One or more Mandarin keywords (Chinese characters or space-separated pinyin).",
    )
    ap.add_argument(
        "--fa-level",
        default="1.0",
        choices=["0.2", "1.0", "3.0"],
        help="Quick false-alarm tier for length-based threshold lookup (default: 1.0 FA/h).",
    )
    ap.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional uniform manual threshold override (e.g. -1.25). Overrides --fa-level.",
    )
    ap.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to ONNX acoustic model.",
    )
    ap.add_argument("--threads", type=int, default=1, help="ONNX Runtime CPU threads (default: 1).")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    engine = OpenKWSEngine(model_path=args.model, num_threads=args.threads)

    custom_thrs = {}
    print("Compiled keywords:")
    for kw in args.keywords:
        toks, py, nsyl = text_to_token_ids(kw)
        if not toks:
            print(f"  [SKIP] {kw!r}: no valid Mandarin syllables found", file=sys.stderr)
            continue
        thr = args.threshold if args.threshold is not None else fast_threshold(len(toks), fa_level=args.fa_level)
        if args.threshold is not None:
            custom_thrs[kw] = args.threshold
        print(f"  - {kw}  (pinyin={py!r}, syllables={nsyl}, tokens={len(toks)}, threshold={thr:.3f})")

    print()
    for wav_str in args.wavs:
        wav_path = Path(wav_str)
        t0 = time.perf_counter()
        hits = engine.detect_wav(
            wav_path,
            keywords=args.keywords,
            fa_level=args.fa_level,
            custom_thresholds=custom_thrs or None,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if not hits:
            print(f"[{wav_path.name}] No keyword detected ({elapsed_ms:.1f} ms)")
        else:
            print(f"[{wav_path.name}] {len(hits)} hit(s) ({elapsed_ms:.1f} ms):")
            for h in hits:
                print(
                    f"    t={h.time_sec:6.3f}s  keyword={h.name}  "
                    f"score={h.score:.4f} (thr={h.threshold:.4f})"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
