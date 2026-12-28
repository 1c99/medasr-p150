"""The segments of the real-speech gate: the selection rule of docs/GATES_RS.md section 1, and the inputs record of
section 2.

    python -m tt_medasr.rs_select <corpus folder> <out folder> [--check]

Writes <out folder>/selection.json and docs/GATES_RS_INPUTS.md, once. With --check the record must already exist and
the selection must give it again, byte for byte. Neither file holds transcript text.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import statistics
import wave
from decimal import Decimal
from pathlib import Path

import numpy as np

from . import text, textgrid
from .features import RATE

ROOT = Path(__file__).resolve().parents[2]
FILES_TSV = ROOT / "docs/primock57_files.tsv"
INPUTS_FILE = ROOT / "docs/GATES_RS_INPUTS.md"
CORPUS = {"repo": "babylonhealth/primock57", "commit": "cd2ac707ad03cb4d2531f4ec6b90c659bf4357c5",
          "files_tsv_sha256": "4fa88503540ccb6b41cd2175073abdbcc8f4d339c2ec9d4000452f4b1401b8a7"}
SEED = "medasr-rs-2026-12-28"
PER_FILE = {"doctor": 2, "patient": 1}
CONSULTATIONS = 57
ITEMS = 171
MAX_SPAN_S, PAD_S, MIN_UTTERANCE_S = Decimal("19.5"), Decimal("0.25"), Decimal("0.5")
MAX_SAMPLES = 320000
SHORT_SAMPLES = 80000


class Stop(Exception):
    """A stop of docs/GATES_RS.md section 9: nothing further runs."""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def markup_free(label: str) -> str:
    """Every <...> tag removed, the words between tags kept, white space collapsed."""
    return " ".join(re.sub(r"<[^<>]*>", " ", label).split())


def utterances(intervals) -> list[tuple[Decimal, Decimal, str]]:
    """The intervals that hold text once the markup is removed, by start time."""
    kept = [(start, end, markup_free(label)) for start, end, label in intervals]
    return sorted((u for u in kept if u[2]), key=lambda u: u[0])


def unintelligible(intervals) -> list[tuple[Decimal, Decimal]]:
    """The spans of the intervals that hold only <UNIN/> tags."""
    return [(start, end) for start, end, label in intervals if re.fullmatch(r"(?:\s*<UNIN\s*/>)+\s*", label)]


def candidates(utts) -> list[int]:
    return [i for i, (start, end, _) in enumerate(utts) if MIN_UTTERANCE_S <= end - start <= MAX_SPAN_S]


def segment(utts, i: int, n_samples: int) -> tuple[int, int, int]:
    """(first sample, sample after the last, index of the last utterance) of the segment that starts at utterance i."""
    start = utts[i][0]
    j = i
    while j + 1 < len(utts) and utts[j + 1][1] - start <= MAX_SPAN_S:
        j += 1
    end = utts[j][1]

    def pad(gap: Decimal) -> Decimal:
        return max(Decimal(0), min(PAD_S, gap / 2))

    before = PAD_S if i == 0 else pad(start - utts[i - 1][1])
    after = PAD_S if j + 1 == len(utts) else pad(utts[j + 1][0] - end)
    first = max(0, math.floor(RATE * (start - before)))
    last = min(math.ceil(RATE * (end + after)), first + MAX_SAMPLES, n_samples)
    if last <= first:
        raise Stop(f"the segment at utterance {i} lies outside the audio")
    return first, last, j


def rank(stem: str, i: int) -> str:
    return sha256(f"{SEED}|{stem}|{i}".encode())


def pick(stem: str, utts, n_samples: int, count: int) -> list[tuple[int, int, int, int]]:
    """`count` segments (first sample, end sample, first utterance, last utterance), taken in rank order, none
    overlapping another."""
    out: list[tuple[int, int, int, int]] = []
    for i in sorted(candidates(utts), key=lambda i: rank(stem, i)):
        first, last, j = segment(utts, i, n_samples)
        if all(last <= a or first >= b for a, b, _, _ in out):
            out.append((first, last, i, j))
        if len(out) == count:
            return out
    raise Stop(f"{stem}: {len(out)} segments, {count} needed")


def read_wav(data: bytes, name: str) -> np.ndarray:
    """The samples of a RIFF PCM, 16 kHz, mono, 16-bit WAV file, little-endian int16."""
    try:
        with wave.open(io.BytesIO(data)) as w:
            got = (w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getcomptype())
            n = w.getnframes()
            frames = w.readframes(n)
    except (wave.Error, EOFError) as e:
        raise Stop(f"{name}: not a PCM WAV file ({e})") from e
    if got != (RATE, 1, 2, "NONE"):
        raise Stop(f"{name}: {got}, not 16 kHz mono 16-bit PCM")
    if len(frames) != 2 * n:
        raise Stop(f"{name}: truncated")
    return np.frombuffer(frames, dtype="<i2")


def read_files_list(path: Path, digest: str) -> dict[str, tuple[int, str, str]]:
    """{path in the corpus: (bytes, hash type, hash)} of docs/primock57_files.tsv."""
    data = Path(path).read_bytes()
    if sha256(data) != digest:
        raise Stop("the file list is not the registered one")
    out = {}
    for line in data.decode().splitlines():
        if not line.startswith("#"):
            name, _, size, kind, value = line.split("\t")
            out[name] = (int(size), kind, value)
    return out


def read_listed(corpus: Path, files: dict, name: str) -> bytes:
    """The bytes of one corpus file, after checking size and published hash."""
    if name not in files:
        raise Stop(f"{name}: not in the file list")
    size, kind, value = files[name]
    path = Path(corpus) / name
    if not path.is_file():
        raise Stop(f"{name}: missing")
    data = path.read_bytes()
    got = sha256(data) if kind == "sha256" else hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    if kind not in ("sha256", "git-blob-sha1") or len(data) != size or got != value:
        raise Stop(f"{name}: not the published file")
    return data


def read_transcript(corpus: Path, files: dict, stem: str):
    name = f"transcripts/{stem}.TextGrid"
    try:
        return textgrid.read(read_listed(corpus, files, name))
    except (ValueError, ArithmeticError) as e:
        raise Stop(f"{name}: parse error: {e}") from e


def select(corpus: str | Path, tsv: Path | None = None, tsv_sha256: str | None = None) -> dict:
    """The selection of section 1 as a record with no transcript text."""
    digest = tsv_sha256 or CORPUS["files_tsv_sha256"]
    files = read_files_list(tsv or FILES_TSV, digest)
    audio = sorted(name for name in files if name.startswith("audio/") and name.endswith(".wav"))
    channels = [Path(name).stem.rsplit("_", 1)[-1] for name in audio]
    if sorted(channels) != sorted(list(PER_FILE) * CONSULTATIONS):
        raise Stop(f"the file list does not hold {CONSULTATIONS} doctor and {CONSULTATIONS} patient recordings")
    items, excluded = [], {}
    for name, channel in zip(audio, channels):
        stem = Path(name).stem
        data = read_listed(corpus, files, name)
        samples = read_wav(data, name)
        intervals = read_transcript(corpus, files, stem)
        utts = utterances(intervals)
        excluded[name] = len(utts) - len(candidates(utts))
        unin = unintelligible(intervals)
        for first, last, i, j in sorted(pick(stem, utts, len(samples), PER_FILE[channel])):
            t0, t1 = Decimal(first) / RATE, Decimal(last) / RATE
            items.append({"file": name, "file_sha256": sha256(data), "start": first, "end": last,
                          "sha256": sha256(samples[first:last].tobytes()),
                          "words": sum(len(text.words(u[2])) for u in utts[i:j + 1]),
                          "first_utterance": i, "last_utterance": j,
                          "unintelligible": any(a < t1 and b > t0 for a, b in unin)})
    if len(items) != ITEMS:
        raise Stop(f"{len(items)} items, {ITEMS} registered")
    for n, item in enumerate(items, 1):
        item["id"] = f"rs{n:03d}"
    return {"seed": SEED, "corpus": {**CORPUS, "files_tsv_sha256": digest}, "items": items, "excluded": excluded}


def selection_bytes(selection: dict) -> bytes:
    return (json.dumps(selection, indent=1, sort_keys=True) + "\n").encode()


def reference_texts(corpus: str | Path, selection: dict, tsv: Path | None = None) -> dict[str, str]:
    """{item: its utterances' texts, markup removed, joined with spaces}. For the word error rate; never written."""
    files = read_files_list(tsv or FILES_TSV, selection["corpus"]["files_tsv_sha256"])
    out, cache = {}, {}
    for item in selection["items"]:
        stem = Path(item["file"]).stem
        if stem not in cache:
            cache[stem] = utterances(read_transcript(corpus, files, stem))
        out[item["id"]] = " ".join(u[2] for u in cache[stem][item["first_utterance"]:item["last_utterance"] + 1])
    return out


def channel_of(file: str) -> str:
    return Path(file).stem.rsplit("_", 1)[-1]


def render_inputs(selection: dict) -> str:
    """docs/GATES_RS_INPUTS.md (section 2)."""
    items = selection["items"]
    lines = ["# medasr-p150 real-speech gate: the inputs record", "",
             "Written by `code/tt_medasr/rs_select.py`, after the file checks and before any model run",
             "(`docs/GATES_RS.md` section 2). It holds no reference text.", "",
             f"Selection JSON sha256: `{sha256(selection_bytes(selection))}`", "",
             "| row | id | file | file sha256 | start sample | end sample | seconds | segment sha256 | words |",
             "|---|---|---|---|---|---|---|---|---|"]
    for i in items:
        seconds = Decimal(i["end"] - i["start"]) / RATE
        lines.append(f"| item | {i['id']} | {i['file']} | {i['file_sha256']} | {i['start']} | {i['end']} | {seconds} | "
                     f"{i['sha256']} | {i['words']} |")
    lines += ["", "## Totals", "",
              "| channel | items | seconds | words | segments under 5 s | median reference words |",
              "|---|---|---|---|---|---|"]
    for channel in PER_FILE:
        mine = [i for i in items if channel_of(i["file"]) == channel]
        lengths = [i["end"] - i["start"] for i in mine]
        lines.append(f"| {channel} | {len(mine)} | {Decimal(sum(lengths)) / RATE} | {sum(i['words'] for i in mine)} | "
                     f"{sum(n < SHORT_SAMPLES for n in lengths)} | {statistics.median(i['words'] for i in mine)} |")
    lines += ["", "Items whose time span overlaps an interval that holds only `<UNIN/>` tags: "
              f"{sum(i['unintelligible'] for i in items)}", "",
              "## Candidates excluded by step 3", "", "| file | excluded |", "|---|---|"]
    lines += [f"| {name} | {n} |" for name, n in sorted(selection["excluded"].items())]
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus")
    parser.add_argument("out")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    out = Path(args.out) / "selection.json"
    if out.exists() or (not args.check and INPUTS_FILE.exists()):
        raise Stop("an output of this step exists")
    selection = select(args.corpus)
    record = render_inputs(selection)
    if args.check and record != INPUTS_FILE.read_text():
        raise Stop("the selection does not give the recorded inputs")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    with open(out, "xb") as f:
        f.write(selection_bytes(selection))
    if not args.check:
        with open(INPUTS_FILE, "x") as f:
            f.write(record)
    print(len(selection["items"]), "items")


if __name__ == "__main__":
    try:
        main()
    except Stop as e:
        raise SystemExit(f"STOP: {e}")
