"""Transcript text: the word error rule of Google's quick-start notebook (Apache-2.0, Google-Health/medasr) and
the clean-up of the model's dictation markup.

The word error rule is a modified re-implementation of the notebook's `normalize` (Apache-2.0, Copyright 2025 Google
LLC). See NOTICE."""

from __future__ import annotations

import re

SPOKEN = {"period": ".", "comma": ",", "colon": ":", "semicolon": ";", "question mark": "?", "exclamation point": "!",
          "hyphen": "-", "slash": "/", "open paren": "(", "close paren": ")", "new paragraph": "\n\n", "new line": "\n",
          "next line": "\n"}


def words(text: str) -> list[str]:
    """Lower case, `</s>` and `<epsilon>` removed, everything but [a-z0-9'] is a space."""
    text = text.lower().replace("</s>", "").replace("<epsilon>", "")
    return re.sub(r"[^ a-z0-9']", " ", text).split()


def edits(ref: list[str], hyp: list[str]) -> int:
    """Word-level Levenshtein distance."""
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        new = [i]
        for j, h in enumerate(hyp, 1):
            new.append(min(row[j] + 1, new[-1] + 1, row[j - 1] + (r != h)))
        row = new
    return row[-1]


def wer(refs: list[str], hyps: list[str]) -> float:
    """Pooled word error rate: all edits over all reference words."""
    pairs = [(words(r), words(h)) for r, h in zip(refs, hyps, strict=True)]
    total = sum(len(r) for r, _ in pairs)
    if not total:
        raise ValueError("no reference words")
    return sum(edits(r, h) for r, h in pairs) / total


def clean(raw: str) -> str:
    """Model markup to readable text: '{period}' -> '.', '[FINDINGS]' -> a new line 'FINDINGS:'."""
    t = raw.replace("</s>", "").replace("<epsilon>", "")
    t = re.sub(r"\{([^{}]*)\}", lambda m: SPOKEN.get(m[1].strip().lower(), " " + m[1].strip() + " "), t)
    t = re.sub(r"[ \t]*\[([^\[\]]+)\]\s*:?\s*", lambda m: f"\n{m[1].strip().upper()}: ", t)
    t = re.sub(r"[.:]?[\[\]]", " ", t)  # half of a garbled heading
    t = re.sub(r"[ \t]+([.,:;?!)])", r"\1", t)
    t = re.sub(r"[ \t]+", " ", t)
    return re.sub(r"\n{3,}", "\n\n", re.sub(r" *\n *", "\n", t)).strip()
