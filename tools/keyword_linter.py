#!/usr/bin/env python3
"""Mandarin keyword linter & quick-threshold advisor for Open_KWS."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from open_kws import fast_threshold, text_to_token_ids


def lint_keyword(kw: str) -> dict:
    toks, py, nsyl = text_to_token_ids(kw)
    syls = py.split() if py else []
    warnings: List[str] = []

    if nsyl == 0:
        warnings.append("No valid Mandarin syllables parsed.")
    elif nsyl < 3:
        warnings.append("Short keyword (<3 syllables): higher false-alarm risk in continuous speech.")
    elif nsyl > 6:
        warnings.append("Long keyword (>6 syllables): higher latency and miss risk in noisy far-field.")

    if 0 < len(toks) < 4:
        warnings.append(
            f"Very few phoneme tokens ({len(toks)} < 4, often due to zero-initial syllables like 'yin/wei/you'): "
            "strongly recommend adding syllables or choosing consonant-initial words."
        )

    if nsyl >= 2 and len(set(syls)) == 1:
        warnings.append("All syllables are identical: repetitive patterns are easier to false-trigger.")

    return {
        "keyword": kw,
        "pinyin": py,
        "syllables": nsyl,
        "tokens": len(toks),
        "fast_thresholds": {
            "0.2_FA/h": fast_threshold(len(toks), "0.2") if toks else None,
            "1.0_FA/h": fast_threshold(len(toks), "1.0") if toks else None,
            "3.0_FA/h": fast_threshold(len(toks), "3.0") if toks else None,
        },
        "warnings": warnings,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Lint custom Mandarin keywords and show quick thresholds.")
    ap.add_argument("keywords", nargs="+", help="Mandarin keywords (Chinese characters or pinyin).")
    args = ap.parse_args()

    for kw in args.keywords:
        info = lint_keyword(kw)
        status = "OK" if not info["warnings"] else "WARN"
        thrs = info["fast_thresholds"]
        print(
            f"[{status}] {info['keyword']} -> pinyin={info['pinyin']!r} "
            f"(syllables={info['syllables']}, tokens={info['tokens']})"
        )
        if thrs["1.0_FA/h"] is not None:
            print(
                f"       quick thresholds: strict(0.2)={thrs['0.2_FA/h']:.3f}  "
                f"balanced(1.0)={thrs['1.0_FA/h']:.3f}  sensitive(3.0)={thrs['3.0_FA/h']:.3f}"
            )
        for w in info["warnings"]:
            print(f"       ! {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
