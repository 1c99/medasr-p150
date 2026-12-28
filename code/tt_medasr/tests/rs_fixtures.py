"""Made-up corpus, outputs and run folders for the real-speech gate's host tests. No file of any corpus is used."""

from __future__ import annotations

import hashlib
import sys
import wave
from decimal import Decimal
from pathlib import Path

import numpy as np
import torch

from tt_medasr import gate_rs, rs_select
from tt_medasr._vendor.tt_med_common import refmanifest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "dev"))

RATE = 16000
CONSULTATIONS = 2
ITEMS = 6
# (start, end, text) of every made-up recording: utterances far apart, so that each file gives its segments
UTTERANCES = [("0.5", "1.3", "alpha um beta"), ("2.0", "2.9", "gamma <UNSURE>delta</UNSURE>"),
              ("3.5", "4.4", "epsilon"), ("4.6", "4.7", "<UNIN/>"), ("5.0", "6.0", "zeta eta <UNIN/> theta")]
SECONDS = 7
CANONICAL = {"label": "made-up", "torch": "2.11.0+cpu", "aten_cpu_capability": "AVX2", "torch_threads": 8,
             "env": dict(refmanifest.CANONICAL_ENV)}


def textgrid(intervals, tiers: int = 1) -> str:
    end = intervals[-1][1] if intervals else "1"
    lines = ['File type = "ooTextFile"', 'Object class = "TextGrid"', "", "xmin = 0", f"xmax = {end}",
             "tiers? <exists>", f"size = {tiers}", "item []:"]
    for t in range(1, tiers + 1):
        lines += [f"    item [{t}]:", '        class = "IntervalTier"', '        name = "words"', "        xmin = 0",
                  f"        xmax = {end}", f"        intervals: size = {len(intervals)}"]
        for n, (a, b, label) in enumerate(intervals, 1):
            quoted = label.replace('"', '""')
            lines += [f"        intervals [{n}]:", f"            xmin = {a}", f"            xmax = {b}",
                      f'            text = "{quoted}"']
    return "\n".join(lines) + "\n"


def write_wav(path: Path, samples: np.ndarray, rate: int = RATE, channels: int = 1, width: int = 2) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(samples.astype("<i2").tobytes())


def write_tsv(corpus: Path, tsv: Path) -> str:
    rows = ["# made-up", "# path\tkind\tbytes\thash_type\thash"]
    for path in sorted(p for p in corpus.rglob("*") if p.is_file()):
        data = path.read_bytes()
        name = path.relative_to(corpus).as_posix()
        if name.startswith("audio/"):
            rows.append(f"{name}\taudio\t{len(data)}\tsha256\t{hashlib.sha256(data).hexdigest()}")
        else:
            digest = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
            rows.append(f"{name}\ttranscript\t{len(data)}\tgit-blob-sha1\t{digest}")
    tsv.write_text("\n".join(rows) + "\n")
    return hashlib.sha256(tsv.read_bytes()).hexdigest()


def stems() -> list[str]:
    return [f"day1_consultation{n:02d}_{c}" for n in range(1, CONSULTATIONS + 1) for c in ("doctor", "patient")]


class Corpus:
    def __init__(self, base: Path):
        self.folder, self.tsv = base / "corpus", base / "files.tsv"
        rng = np.random.default_rng(1)
        (self.folder / "audio").mkdir(parents=True)
        (self.folder / "transcripts").mkdir()
        for stem in stems():
            write_wav(self.folder / f"audio/{stem}.wav", rng.integers(-3000, 3000, SECONDS * RATE))
            (self.folder / f"transcripts/{stem}.TextGrid").write_text(textgrid(UTTERANCES))
        self.digest = write_tsv(self.folder, self.tsv)

    def refresh(self) -> str:
        """Re-list the files after a test changed one, so that only the changed property is wrong."""
        self.digest = write_tsv(self.folder, self.tsv)
        return self.digest


def small_corpus(tmp_path: Path, monkeypatch) -> Corpus:
    """A two-consultation corpus, with the module pointed at it."""
    corpus = Corpus(tmp_path)
    monkeypatch.setattr(rs_select, "CONSULTATIONS", CONSULTATIONS)
    monkeypatch.setattr(rs_select, "ITEMS", ITEMS)
    monkeypatch.setattr(rs_select, "MAX_SPAN_S", Decimal(2))  # short recordings: one utterance per segment
    monkeypatch.setattr(rs_select, "FILES_TSV", corpus.tsv)
    monkeypatch.setattr(rs_select, "INPUTS_FILE", tmp_path / "inputs.md")
    monkeypatch.setitem(rs_select.CORPUS, "files_tsv_sha256", corpus.digest)
    return corpus


def record_inputs(corpus: Corpus) -> dict:
    rs_select.INPUTS_FILE.write_text(rs_select.render_inputs(rs_select.select(corpus.folder)))
    return gate_rs.registry()


def made_outputs(reg: dict, noise: float, seed: int, dtype=torch.float32) -> dict:
    """{item: six outputs}: a base fixed by the item and output, plus `noise` drawn from `seed`."""
    out = {}
    n_frames = gate_rs.frames(reg)
    for n, item in enumerate(reg):
        out[item] = {}
        for k, o in enumerate(gate_rs.OUTPUTS):
            base = torch.randn((n_frames[item], gate_rs.WIDTH[o]),
                               generator=torch.Generator().manual_seed(100 * n + k))
            jitter = torch.randn(base.shape, generator=torch.Generator().manual_seed(seed * 1000 + 100 * n + k))
            out[item][o] = (base + noise * jitter).to(dtype)
    return out


def write_run(folder: Path, outputs: dict) -> None:
    """A device attempt's files: one per item, listed."""
    for item, o in outputs.items():
        gate_rs.append_listed(folder, f"{item}.pt", gate_rs.write_item(folder, item, o))


def write_references(refs: Path, reg: dict, fp32: dict, bf16: dict, host: dict = CANONICAL) -> dict:
    for role, outputs in (("fp32", fp32), ("bf16", bf16)):
        for item, o in outputs.items():
            gate_rs.write_item(refs / role, item, o)
    return gate_rs.build_manifest(refs, list(reg), gate_rs.frames(reg), "c" * 40, host)


def word_decoder(ids) -> str:
    """A stand-in tokenizer: one made-up word per best id."""
    return " ".join(f"w{i}" for i in ids)


def attempt(folder: Path, log: str = "work done\nRC=0\n", host: str = "") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "run.log").write_text(log)
    (folder / "host.log").write_text(host)
    return folder
