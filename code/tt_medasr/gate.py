"""The accuracy gate of docs/GATES.md: which chunks and outputs are compared, the 14 pooled rows, the verdict.

`score` is the one entry point (GATES.md section 9): it reads the recordings' lengths only after checking their
hashes, takes the CPU references only through their v2 manifest, loads the release tokenizer itself and derives all
three transcripts from logits (sections 9 and 10)."""

from __future__ import annotations

import hashlib
import json
import math
import wave
from pathlib import Path

import numpy as np
import torch

from . import chunking, features, samples, text
from ._vendor.tt_med_common import gates_v2, metrics, refmanifest
from .config import VOCAB_SIZE

K = gates_v2.K
KEEP = (4, 8, 12)  # also keep the residual stream after these blocks (1-based, of 17)
OUTPUTS = ("sub",) + tuple(f"h{i}" for i in KEEP) + ("enc", "logits")
TENSOR_ROWS = tuple(f"{o}_{m}" for o in OUTPUTS for m in ("pcc", "nrmse"))
DECISION_ROWS = ("frames_agreement", "words_agreement")
ROWS = TENSOR_ROWS + DECISION_ROWS
WIDTH = {o: (VOCAB_SIZE if o == "logits" else 512) for o in OUTPUTS}
INPUTS_FILE = Path(__file__).resolve().parents[2] / "docs/GATES_INPUTS.md"
LOCK_FILE = Path(__file__).resolve().parents[2] / "upstream.lock.json"
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "added_tokens.json", "spiece.model")
SPLIT = "gate"


def items() -> list[str]:
    return [i.id for i in samples.GATE_ITEMS]


def registered_inputs() -> dict[str, tuple[int, str]]:
    """{gate item: (samples, sha256 of its WAV file)} as committed in docs/GATES_INPUTS.md."""
    out = {}
    for line in INPUTS_FILE.read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells[0] == SPLIT:
            out[cells[1]] = (int(cells[4]), cells[7])
    if sorted(out) != sorted(items()):
        raise ValueError("docs/GATES_INPUTS.md does not list the registered gate items")
    return out


def verify_inputs(folder: str | Path) -> dict[str, int]:
    """{item: samples} of the gate recordings in `folder`; ValueError unless every file has its registered hash and
    length. Every run reads its audio from a folder that passed this (GATES.md 2.3)."""
    out = {}
    for item, (n, digest) in registered_inputs().items():
        path = Path(folder) / f"{item}.wav"
        if not path.is_file() or refmanifest.file_sha256(path) != digest:
            raise ValueError(f"{item}: recording missing or not the registered file")
        with wave.open(str(path)) as w:
            if w.getnframes() != n:
                raise ValueError(f"{item}: {w.getnframes()} samples, registered {n}")
        out[item] = n
    return out


def load_audio(folder: str | Path, item: str) -> np.ndarray:
    """One gate recording as float32 in [-1, 1] (int16 / 32768, as the pipeline reads a file), after checking it
    against the registry. Every run of the gate reads its audio through this."""
    n, digest = registered_inputs()[item]
    path = Path(folder) / f"{item}.wav"
    if not path.is_file() or refmanifest.file_sha256(path) != digest:
        raise ValueError(f"{item}: recording missing or not the registered file")
    with wave.open(str(path)) as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()) != (features.RATE, 1, 2, n):
            raise ValueError(f"{item}: not the registered 16 kHz mono int16 recording of {n} samples")
        return np.frombuffer(w.readframes(n), dtype="<i2").astype(np.float32) / 32768


def load_decoder(release_dir: str | Path):
    """decode(ids) -> text with the release's own tokenizer, after checking its files against upstream.lock.json
    (size; git blob sha1 where the lock has one, sha256 once recorded). Needs transformers."""
    lock = json.loads(LOCK_FILE.read_text())["release"]["files"]
    for name in TOKENIZER_FILES:
        path, meta = Path(release_dir) / name, lock[name]
        data = path.read_bytes() if path.is_file() else b""
        ok = len(data) == meta["bytes"]
        if ok and "git_blob_sha1" in meta:
            ok = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == meta["git_blob_sha1"]
        if ok and "sha256" in meta:
            ok = hashlib.sha256(data).hexdigest() == meta["sha256"]
        if not ok:
            raise ValueError(f"{name}: missing or not the pinned release file")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(release_dir))
    return lambda ids: tokenizer.decode(ids, skip_special_tokens=False)


def expected(n_samples: dict[str, int]) -> dict[tuple[str, int], int]:
    """{(item, chunk index): real encoder frames} for the gate items, from each recording's length in samples."""
    if sorted(n_samples) != sorted(items()):
        raise ValueError("the recordings are not the registered gate items")
    return {(item, k): features.encoder_frames(features.mel_frames(end - start))
            for item in items() for k, (start, end, _, _) in enumerate(chunking.chunks(n_samples[item]))}


def pool(run: dict, frames: dict, name: str) -> torch.Tensor | None:
    """Output `name` of every chunk of a run, concatenated in item order then chunk order, as float32; None when a
    chunk lacks it or has another shape. A run is {(item, chunk): {output: (frames, width) tensor}}."""
    parts = []
    for key, t in frames.items():
        v = run.get(key, {}).get(name)
        if v is None or tuple(v.shape) != (t, WIDTH[name]):
            return None
        parts.append(v.float())
    return torch.cat(parts)


def write_reference(root: str | Path, run: dict, audio_dir: str | Path, role: str) -> list[dict]:
    """Save one CPU run (role fp32 or bf16) as one pooled tensor per output under `root`; returns its manifest
    entries (tt_med_common.refmanifest). ValueError unless the run holds exactly the registered chunks."""
    frames = expected(verify_inputs(audio_dir))
    if sorted(run) != sorted(frames) or any(sorted(v) != sorted(OUTPUTS) for v in run.values()):
        raise ValueError(f"{role}: not the registered chunks and outputs")
    entries = []
    for o in OUTPUTS:
        value = pool(run, frames, o)
        if value is None:
            raise ValueError(f"{role}: {o} has a wrong shape")
        path = Path(root) / f"ref_{role}_{o}.pt"
        torch.save(value, path)
        entries.append(refmanifest.entry(Path(root), path, role=role, sample=o, split=SPLIT, tensor=value))
    return entries


def _reference(manifest: dict, root: Path, role: str, output: str, total: int):
    """(gates_v2.Ref, tensor or None) of one reference file."""
    ref = refmanifest.ref_for(manifest, root, role=role, sample=output, split=SPLIT)
    if ref.status != "ok":
        return ref, None
    path = next(e["path"] for e in manifest["entries"]
                if (e["role"], e["sample"], e["split"]) == (role, output, SPLIT))  # the file ref_for checked
    value = torch.load(Path(root) / path, weights_only=True)
    if tuple(value.shape) != (total, WIDTH[output]) or refmanifest.tensor_sha256(value) != ref.tensor_sha256:
        return gates_v2.Ref("checksum_mismatch", ref.tensor_sha256), None
    return ref, value


def words_agreement(fp32_texts: list[str], texts: list[str]) -> float:
    """1 minus the pooled word error rate against the fp32 transcripts, not below 0 (GATES.md 5). NaN when the fp32
    transcripts hold no word at all: there is nothing to compare with, and the row is INCONCLUSIVE."""
    if not any(text.words(t) for t in fp32_texts):
        return math.nan
    return max(0.0, 1.0 - text.wer(fp32_texts, texts))


def frames_agreement(fp32_logits: torch.Tensor, logits: torch.Tensor) -> float:
    """Share of frames whose best id is the fp32 run's; both (frames, vocabulary)."""
    return float((fp32_logits.argmax(-1) == logits.argmax(-1)).double().mean())


def transcripts(logits: torch.Tensor, n_samples: dict[str, int], decode) -> list[str]:
    """The transcript of each gate item from the pooled logits: best id per frame, chunk strides cut and chunks
    joined as the pipeline does, then `decode(ids)` (the release tokenizer with skip_special_tokens=False)."""
    best = logits.argmax(-1)
    frames, at, out = expected(n_samples), 0, []
    for item in items():
        spans = chunking.chunks(n_samples[item])
        per_chunk = []
        for k in range(len(spans)):
            per_chunk.append(best[at:at + frames[(item, k)]].tolist())
            at += frames[(item, k)]
        out.append(decode(chunking.join(per_chunk, spans)))
    return out


def score(refs_root: str | Path, manifest: dict, device: dict, audio_dir: str | Path, release_dir: str | Path):
    """The 14 gate rows (gates_v2.Result). `device` is {(item, chunk): {output: (frames, width) tensor}}, real
    frames only. A missing or mis-shaped device output fails the rows that need it, whatever the references say."""
    if manifest.get("schema") != refmanifest.SCHEMA:
        raise ValueError(f"reference manifest schema {manifest.get('schema')!r}")
    n_samples = verify_inputs(audio_dir)
    decode = load_decoder(release_dir)
    frames = expected(n_samples)
    total = sum(frames.values())
    refs = {o: {role: _reference(manifest, Path(refs_root), role, o, total) for role in refmanifest.ROLES}
            for o in OUTPUTS}
    dev = {o: pool(device, frames, o) for o in OUTPUTS}

    def judge(row, output, value):
        """value(run tensor) is the row's metric against fp32; computed only when both references are usable."""
        (rr, fp32), (rb, bf16) = refs[output]["fp32"], refs[output]["bf16"]
        usable = fp32 is not None and bf16 is not None
        dv = value(fp32, dev[output]) if usable and dev[output] is not None else None
        ev = value(fp32, bf16) if usable else None
        got = gates_v2.evaluate(gates_v2.Row(row, row, dv, ev, rr, rb))
        if dev[output] is None and got.verdict != gates_v2.FAIL:
            got = gates_v2.Result(row, gates_v2.FAIL, got.type, None, got.e_ref, got.bound,
                                  "device output missing or mis-shaped")
        return got

    out = []
    for o in OUTPUTS:
        for m in ("pcc", "nrmse"):
            fn = getattr(metrics, m)
            out.append(judge(f"{o}_{m}", o, lambda r, x, fn=fn: float(fn(r, x))))
    out.append(judge("frames_agreement", "logits", frames_agreement))
    out.append(judge("words_agreement", "logits", lambda r, x: words_agreement(
        transcripts(r, n_samples, decode), transcripts(x, n_samples, decode))))
    return out


def verdict(results) -> str:
    """gates_v2.port_verdict; ValueError unless the results are exactly the 14 registered rows."""
    if [r.key for r in results] != list(ROWS):
        raise ValueError("not the 14 registered rows")
    return gates_v2.port_verdict(results)
