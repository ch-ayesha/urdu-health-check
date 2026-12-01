"""Sentence splitting and language checks that work for English and Urdu."""
import re

_URDU = re.compile(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")
_LATIN = re.compile(r"[A-Za-z]")
# Split after ., !, ?, Urdu full stop (۔) and Arabic question mark (؟), or at line breaks.
_SPLIT = re.compile(r"(?<=[.!?۔؟])\s+|\n+")


def clean(text: str) -> str:
    text = re.sub(r"[*#_`>]+", " ", str(text))          # strip markdown
    text = re.sub(r"^\s*(\d+[.)]|[-•])\s*", "", text, flags=re.M)  # list markers
    return re.sub(r"[ \t]+", " ", text).strip()


def split_sentences(text: str, min_words: int = 3):
    parts = [p.strip(" -•\t") for p in _SPLIT.split(clean(text))]
    return [p for p in parts if len(p.split()) >= min_words]


def urdu_ratio(text: str) -> float:
    """Share of letters that are in Arabic script (Urdu). 1.0 = fully Urdu, 0.0 = fully Latin."""
    u, l = len(_URDU.findall(text)), len(_LATIN.findall(text))
    return u / (u + l) if (u + l) else 0.0


def in_expected_language(text: str, lang: str) -> bool:
    r = urdu_ratio(text)
    return r >= 0.8 if lang == "ur" else r <= 0.2
