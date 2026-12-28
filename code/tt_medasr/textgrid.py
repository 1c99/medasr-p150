"""Reader of a Praat TextGrid text file (long or short form) that holds one interval tier.

As Praat does, it reads only the quoted strings and the free-standing numbers and skips the labels and the `[n]`
indices. Every value must be used: a file with more or fewer values than its counts announce is an error."""

from __future__ import annotations

import codecs
import re
from decimal import Decimal

TOKEN = re.compile(r'"(?:[^"]|"")*"|\[[^\]\n]*\]|(?<![^\s=])-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?!\S)')


def decode(data: bytes) -> str:
    """UTF-16 or UTF-8 by the byte-order mark; UTF-8 without one."""
    utf16 = data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
    return data.decode("utf-16" if utf16 else "utf-8-sig")


def read(data: bytes) -> list[tuple[Decimal, Decimal, str]]:
    """(start, end, text) of every interval of the one tier; ValueError on anything else."""
    body = decode(data)
    if '"' in TOKEN.sub("", body):
        raise ValueError("unterminated string")
    values = [m[0] for m in TOKEN.finditer(body) if not m[0].startswith("[")]
    at = 0

    def take(string: bool):
        nonlocal at
        if at >= len(values) or values[at].startswith('"') != string:
            raise ValueError(f"value {at}: expected a {'string' if string else 'number'}")
        at += 1
        return values[at - 1][1:-1].replace('""', '"') if string else Decimal(values[at - 1])

    if (take(True), take(True)) != ("ooTextFile", "TextGrid"):
        raise ValueError("not a TextGrid text file")
    take(False), take(False)
    if take(False) != 1:
        raise ValueError("not exactly one tier")
    if take(True) != "IntervalTier":
        raise ValueError("the tier is not an interval tier")
    take(True), take(False), take(False)
    count = take(False)
    out = []
    while len(out) < count:
        start, end, label = take(False), take(False), take(True)
        if end < start:
            raise ValueError(f"interval {len(out) + 1} ends before it starts")
        out.append((start, end, label))
    if len(out) != count or at != len(values):
        raise ValueError("more or fewer values than the counts announce")
    return out
