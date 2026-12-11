"""Toneless Mandarin pinyin tokenizer (58-class initial/final vocabulary)."""
from __future__ import annotations

import re
import unicodedata
from typing import List, Tuple

BLANK = "<blank>"

INITIALS: Tuple[str, ...] = (
    "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h",
    "j", "q", "x", "zh", "ch", "sh", "r", "z", "c", "s",
)

FINALS: Tuple[str, ...] = (
    "a", "o", "e", "i", "u", "v",
    "ai", "ei", "ao", "ou", "an", "en", "ang", "eng", "er",
    "ia", "ie", "iao", "iou", "ian", "in", "iang", "ing", "iong",
    "ua", "uo", "uai", "uei", "uan", "uen", "uang", "ueng", "ong",
    "ve", "van", "vn",
)

TOKENS: Tuple[str, ...] = (BLANK,) + INITIALS + FINALS
TOKEN2ID = {t: i for i, t in enumerate(TOKENS)}
ID2TOKEN = list(TOKENS)
BLANK_ID = 0
VOCAB_SIZE = len(TOKENS)

_INITIALS_BY_LEN = sorted(INITIALS, key=len, reverse=True)

_Y_FINAL = {
    "i": "i", "a": "ia", "e": "ie", "ao": "iao", "ou": "iou", "an": "ian",
    "in": "in", "ang": "iang", "ing": "ing", "ong": "iong",
    "u": "v", "ue": "ve", "uan": "van", "un": "vn",
}
_W_FINAL = {
    "u": "u", "a": "ua", "o": "uo", "ai": "uai", "ei": "uei",
    "an": "uan", "en": "uen", "ang": "uang", "eng": "ueng",
}
_FINAL_ALIAS = {"iu": "iou", "ui": "uei", "un": "uen", "ue": "ve", "ü": "v"}

_TONE_MARKS = str.maketrans({
    "ā": "a", "á": "a", "ǎ": "a", "à": "a",
    "ō": "o", "ó": "o", "ǒ": "o", "ò": "o",
    "ē": "e", "é": "e", "ě": "e", "è": "e",
    "ī": "i", "í": "i", "ǐ": "i", "ì": "i",
    "ū": "u", "ú": "u", "ǔ": "u", "ù": "u",
    "ǖ": "v", "ǘ": "v", "ǚ": "v", "ǜ": "v", "ü": "v",
    "ń": "n", "ň": "n", "ǹ": "n",
})


def strip_tones(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(_TONE_MARKS)
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.replace("ü", "v").replace("u:", "v").replace("U:", "v")
    text = re.sub(r"[0-5](?![0-9])", "", text)
    return text.lower().strip()


def split_syllable(syl: str) -> Tuple[str, str]:
    syl = strip_tones(syl)
    if not syl:
        raise ValueError("Empty syllable")
    if syl[0] in "yw" and len(syl) > 1:
        table = _Y_FINAL if syl[0] == "y" else _W_FINAL
        rest = syl[1:]
        if rest not in table:
            raise ValueError(f"Unsupported syllable: {syl}")
        return "", table[rest]
    for ini in _INITIALS_BY_LEN:
        if syl.startswith(ini):
            rest = syl[len(ini):]
            if not rest:
                raise ValueError(f"Missing final in syllable: {syl}")
            if ini in ("j", "q", "x") and rest[0] == "u":
                rest = "v" + rest[1:]
            elif ini in ("n", "l") and rest == "ue":
                rest = "ve"
            rest = _FINAL_ALIAS.get(rest, rest)
            if rest not in TOKEN2ID:
                raise ValueError(f"Unknown final {rest!r} in syllable {syl!r}")
            return ini, rest
    rest = _FINAL_ALIAS.get(syl, syl)
    if rest not in TOKEN2ID:
        raise ValueError(f"Unknown syllable: {syl!r}")
    return "", rest


def text_to_pinyin(text: str) -> str:
    """Convert Mandarin text (or space-separated pinyin) to normalized toneless pinyin."""
    text = text.strip()
    if not text:
        return ""
    if re.fullmatch(r"[a-zA-Z0-9vVüÜ\s'’\-]+", text):
        parts = [p for p in re.split(r"[\s\-_,;]+", strip_tones(text.replace("'", " "))) if p]
        return " ".join(parts)
    try:
        from pypinyin import Style, lazy_pinyin
    except ImportError as exc:
        raise ImportError(
            "Install pypinyin for Chinese characters (`pip install pypinyin`), "
            "or pass space-separated pinyin directly."
        ) from exc
    out: List[str] = []
    for s in lazy_pinyin(text, style=Style.NORMAL, errors=lambda x: list(x)):
        s = strip_tones(s)
        if not re.fullmatch(r"[a-zv]+", s):
            continue
        try:
            split_syllable(s)
        except ValueError:
            continue
        out.append(s)
    return " ".join(out)


def text_to_token_ids(text: str) -> Tuple[List[int], str, int]:
    """Return (token_ids, normalized_pinyin, num_syllables)."""
    py = text_to_pinyin(text)
    syls = [s for s in py.split() if s]
    ids: List[int] = []
    for s in syls:
        ini, fin = split_syllable(s)
        if ini:
            ids.append(TOKEN2ID[ini])
        ids.append(TOKEN2ID[fin])
    return ids, py, len(syls)
