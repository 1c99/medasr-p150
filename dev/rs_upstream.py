"""Upstream's own pipeline on the gate's recordings, and the error split (docs/RS_UPSTREAM.md). Reported, not gated; no
frozen file changes. Transcripts are written to <out>/hyp on the test PC only and are never printed; every other output
is counts and hashes. Run by dev/rs_upstream.sh.

    python dev/rs_upstream.py run <release> <corpus> <out>
    python dev/rs_upstream.py score <release> <corpus> <gate run folder> <out>

Runs: (a) upstream_items is the model card's call, pipe(audio, chunk_length_s=20, stride_length_s=2), on each of the 171
items. (b) upstream_recordings is the same call on each full recording the items come from. fp32 and device are the
gate's own transcripts, derived from its saved logits.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import transformers

import rs_common
import rs_refs
import rs_score
import rs_wer
from tt_medasr import chunking, gate_rs, rs_select, text
from tt_medasr._vendor.tt_med_common import refmanifest
from tt_medasr.features import RATE
from tt_medasr.gate_rs import Stop

THREADS = 4
RECORD = (rs_common.ROOT / "packaging/evidence/p150" / refmanifest.HOST_LABEL
          / "rs/run-2026-12-28/data/wer/device-1/attempt-1/rs_wer.json")  # the gate's word error rate as recorded
GROUPS = ("all",) + tuple(rs_select.PER_FILE)


class Split(NamedTuple):
    substitutions: int
    deletions: int
    insertions: int


def align(ref: list[str], hyp: list[str]) -> list[tuple[str, int | None, int | None]]:
    """One minimum-edit alignment of hyp to ref: ("=" same, "S" substitute, "D" delete, "I" insert, ref index, hyp
    index). Ties in the walk back from the end go to the diagonal, then delete, then insert."""
    vocab: dict[str, int] = {}
    r = [vocab.setdefault(w, len(vocab)) for w in ref]
    h = np.array([vocab.setdefault(w, len(vocab)) for w in hyp], dtype=np.int64)
    cols = np.arange(len(hyp) + 1)
    cost = np.empty((len(ref) + 1, len(hyp) + 1), dtype=np.int32)
    cost[0] = cols
    for i in range(1, len(ref) + 1):
        best = np.empty(len(hyp) + 1, dtype=np.int64)
        best[0] = i
        best[1:] = np.minimum(cost[i - 1, 1:] + 1, cost[i - 1, :-1] + (h != r[i - 1]))
        cost[i] = np.minimum.accumulate(best - cols) + cols  # then any number of insertions to the left
    ops = []
    i, j = len(ref), len(hyp)
    while i or j:
        if i and j and cost[i, j] == cost[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("=" if ref[i - 1] == hyp[j - 1] else "S", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i and cost[i, j] == cost[i - 1, j] + 1:
            ops.append(("D", i - 1, None))
            i -= 1
        else:
            ops.append(("I", None, j - 1))
            j -= 1
    return ops[::-1]


def split(ref: list[str], hyp: list[str]) -> Split:
    """The counts of align(); Stop unless they add up to the scorer's edit distance (text.edits)."""
    count = Counter(op for op, _, _ in align(ref, hyp))
    out = Split(count["S"], count["D"], count["I"])
    if sum(out) != text.edits(ref, hyp):
        raise Stop("the alignment disagrees with the scorer")
    return out


def pooled(refs: dict[str, list[str]], hyps: dict[str, list[str]], channel_of) -> dict:
    """{"all", "doctor", "patient"}: units, reference words, the split and the pooled word error rate."""
    each = {k: split(refs[k], hyps[k]) for k in refs}
    out = {}
    for name in GROUPS:
        mine = [k for k in refs if name in ("all", channel_of(k))]
        words = sum(len(refs[k]) for k in mine)
        total = Split(*(sum(each[k][n] for k in mine) for n in range(3)))
        out[name] = {"units": len(mine), "reference_words": words, **total._asdict(), "errors": sum(total),
                     "wer": sum(total) / words if words else None}
    return out


def notebook_words(transcript: str) -> list[str]:
    """The normalize() of upstream's quick-start notebook: dictation markup and fillers stay as words."""
    return re.sub(r"[^ a-z0-9']", " ", transcript.lower().replace("</s>", "")).split()


def jiwer_errors(refs: dict[str, list[str]], hyps: dict[str, list[str]]) -> int | None:
    """Total edits by jiwer, the library upstream scores with; None when it is not installed. jiwer refuses an empty
    reference, so those units count their hypothesis words as insertions."""
    if importlib.util.find_spec("jiwer") is None:
        return None
    import jiwer

    some = [k for k in refs if refs[k]]
    m = jiwer.process_words([" ".join(refs[k]) for k in some], [" ".join(hyps[k]) for k in some])
    return m.substitutions + m.deletions + m.insertions + sum(len(hyps[k]) for k in refs if not refs[k])


def differing(mine: dict[str, str], fp32: dict[str, str]) -> dict:
    words = {k: (rs_wer.hypothesis_words(mine[k]), rs_wer.hypothesis_words(fp32[k])) for k in fp32}
    return {"raw_text": sum(mine[k] != fp32[k] for k in fp32), "words": sum(a != b for a, b in words.values()),
            "word_edits": sum(text.edits(b, a) for a, b in words.values())}


def checkout_commit(root: Path = rs_common.ROOT) -> str:
    """HEAD of the checkout that runs; Stop unless it is clean."""
    head = rs_common.git(root, "rev-parse", "HEAD").strip()
    if rs_common.git(root, "status", "--porcelain", "--untracked-files=normal").strip():
        raise Stop("the checkout is not clean")
    return head


def need_folders(**folders) -> None:
    for name, path in folders.items():
        if not Path(path).is_dir():
            raise Stop(f"missing input: the {name} folder")


def outside_checkout(out: str | Path) -> Path:
    out = Path(out).resolve()
    if out.is_relative_to(rs_common.ROOT.resolve()):
        raise Stop("transcripts are never written inside the checkout")
    return out


def write_private(path: Path, data: str) -> str:
    """A new file only this user can read; its sha256."""
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
        f.write(data)
    return hashlib.sha256(data.encode()).hexdigest()


def item_waves(corpus, reg: dict):
    for i in reg:
        yield i, gate_rs.load_audio(corpus, i, reg)


def recording_waves(corpus, files: dict, names: list[str]):
    """One full recording at a time (17 hours of audio do not fit in memory), each checked against its published hash."""
    for name in names:
        yield name, rs_select.read_wav(rs_select.read_listed(corpus, files, name), name).astype(np.float32) / 32768


def load_pipeline(release):
    """As the model card loads it, from the local release folder."""
    return transformers.pipeline("automatic-speech-recognition", model=str(release))


def transcribe(pipe, waves, total: int, what: str) -> tuple[dict[str, str], int]:
    """({key: transcript}, audio samples), by the model card's call. Prints counts only."""
    out, samples = {}, 0
    for n, (key, wave) in enumerate(waves, 1):
        samples += len(wave)
        out[key] = pipe(wave, chunk_length_s=chunking.CHUNK_S, stride_length_s=chunking.STRIDE_S)["text"]
        print(what, n, "of", total, flush=True)
    return out, samples


def lm_facts(release) -> dict:
    """What upstream's beam search with the 6-gram language model would need. It is not run."""
    return {"used": False, "lm_6.kenlm_in_release_folder": (Path(release) / "lm_6.kenlm").is_file(),
            **{m: importlib.util.find_spec(m) is not None for m in ("pyctcdecode", "kenlm")}}


def corpus_files(selection: dict) -> dict:
    return rs_select.read_files_list(rs_select.FILES_TSV, selection["corpus"]["files_tsv_sha256"])


def recording_names(reg: dict) -> list[str]:
    return sorted({e["file"] for e in reg.values()})


def run(release, corpus, out) -> None:
    need_folders(release=release, corpus=corpus)
    out = outside_checkout(out)
    if (out / "hyp").exists():
        raise Stop("the output folder holds a run")
    commit = checkout_commit()
    revision = rs_refs.check_weights(release)
    gate_rs.load_decoder(release)  # the tokenizer files the pipeline reads are the pinned ones
    selection = rs_score.check_selection(corpus)
    reg = gate_rs.registry()
    names = recording_names(reg)
    pipe = load_pipeline(release)
    (out / "hyp").mkdir(parents=True, mode=0o700)
    hashes, seconds = {}, {}
    for kind, waves, total in (("items", item_waves(corpus, reg), len(reg)),
                               ("recordings", recording_waves(corpus, corpus_files(selection), names), len(names))):
        transcripts, samples = transcribe(pipe, waves, total, kind)
        hashes[kind] = write_private(out / "hyp" / f"{kind}.json", json.dumps(transcripts, indent=1) + "\n")
        seconds[kind] = samples / RATE
    facts = {"commit": commit, "release_revision": revision, "hyp_sha256": hashes, "audio_seconds": seconds,
             "pipeline": {"type": pipe.type, "model": type(pipe.model).__name__, "dtype": str(pipe.model.dtype),
                          "tokenizer": type(pipe.tokenizer).__name__, "device": str(pipe.device),
                          "chunk_length_s": chunking.CHUNK_S, "stride_length_s": chunking.STRIDE_S},
             "audio": "float32 = int16/32768 from the checked WAV, passed as an array (no ffmpeg)",
             "language_model": lm_facts(release), "host": refmanifest.host_env(),
             "torch_threads": torch.get_num_threads(), "transformers": transformers.__version__, "numpy": np.__version__}
    write_private(out / "facts.json", json.dumps(facts, indent=1) + "\n")
    print("run done:", len(reg), "items,", len(names), "recordings", flush=True)


def check_recorded(runs: dict, device_raw: int, recorded: dict) -> None:
    """Our two runs must give the gate's recorded numbers: same reference words, same word error rate, same count of
    device transcripts that differ from fp32's. Otherwise this scorer is not the gate's and nothing compares."""
    for group in GROUPS:
        for name in ("fp32", "device"):
            got, want = runs[name][group], recorded["wer"][group]
            if got["reference_words"] != want["reference_words"] or abs(got["wer"] - want["wer"][name]) > 1e-12:
                raise Stop(f"{name} {group}: not the recorded word error rate")
    if device_raw != recorded["items_differing_from_fp32"]["device"]:
        raise Stop("the device transcripts are not the recorded ones")


def score(release, corpus, run_dir, out) -> None:
    need_folders(release=release, corpus=corpus, run=run_dir)
    out = outside_checkout(out)
    hyp_files = {kind: out / "hyp" / f"{kind}.json" for kind in ("items", "recordings")}
    for kind, path in hyp_files.items():
        if not path.is_file():
            raise Stop(f"missing input: the upstream {kind} transcripts")
    if (out / "rs_upstream.json").exists():
        raise Stop("an output of this step exists")
    if not (out / "facts.json").is_file():
        raise Stop("missing input: facts.json of the run step")
    commit = checkout_commit()
    facts = json.loads((out / "facts.json").read_text())
    hashes = {kind: refmanifest.file_sha256(path) for kind, path in hyp_files.items()}
    if hashes != facts["hyp_sha256"]:
        raise Stop("the transcripts are not the ones the run step wrote")
    selection = rs_score.check_selection(corpus)
    reg = gate_rs.registry()
    names = recording_names(reg)
    hyps = {kind: json.loads(path.read_text()) for kind, path in hyp_files.items()}
    if list(hyps["items"]) != list(reg) or list(hyps["recordings"]) != names:
        raise Stop("the upstream transcripts are not of the registered items and recordings")
    recorded = json.loads(RECORD.read_text())
    _, verdict_sha = rs_common.read_verdict(run_dir)
    if verdict_sha != recorded["rs_verdict_sha256"]:
        raise Stop("the run folder is not the gate run on record")
    ours = rs_wer.transcripts(release, Path(run_dir), reg)
    absent = [i for i in reg if i not in ours["fp32"]]
    if absent:
        raise Stop(f"the fp32 run has no transcript of {len(absent)} items")
    raw = {"upstream_items": hyps["items"], "upstream_recordings": hyps["recordings"], "fp32": ours["fp32"],
           "device": {i: ours["device"].get(i, "") for i in reg}}

    files = corpus_files(selection)
    item_refs = rs_select.reference_texts(corpus, selection)
    recording_refs = {name: " ".join(u[2] for u in rs_select.utterances(
        rs_select.read_transcript(corpus, files, Path(name).stem))) for name in names}
    item_channel = lambda i: rs_select.channel_of(reg[i]["file"])  # noqa: E731
    runs, notebook, jiwer_equal = {}, {}, {}
    for name, hyp in raw.items():
        whole = name == "upstream_recordings"
        refs, channel = (recording_refs, rs_select.channel_of) if whole else (item_refs, item_channel)
        words = {k: rs_wer.reference_words(refs[k]) for k in hyp}
        got = {k: rs_wer.hypothesis_words(v) for k, v in hyp.items()}
        runs[name] = pooled(words, got, channel)
        theirs = pooled({k: notebook_words(refs[k]) for k in hyp}, {k: notebook_words(v) for k, v in hyp.items()},
                        channel)
        notebook[name] = {g: {x: theirs[g][x] for x in ("reference_words", "errors", "wer")} for g in GROUPS}
        errors = jiwer_errors(words, got)
        jiwer_equal[name] = None if errors is None else errors == runs[name]["all"]["errors"]
        print(name, "scored", flush=True)
    differs = {name: differing(raw[name], raw["fp32"]) for name in ("upstream_items", "device")}
    check_recorded(runs, differs["device"]["raw_text"], recorded)
    result = {"label": "reported, not gated", "commit": commit, "run_commit": facts["commit"],
              "gate_commit": recorded["commit"], "rs_verdict_sha256": verdict_sha,
              "release_revision": facts["release_revision"], "pipeline": facts["pipeline"], "hyp_sha256": hashes,
              "normaliser": "dev/rs_wer.py: markup dropped, text.words, fillers removed; edits by text.edits",
              "units": {"upstream_recordings": "full recordings against the full channel transcript",
                        "upstream_items": "the 171 items", "fp32": "the 171 items", "device": "the 171 items"},
              "reproduces_the_recorded_wer": True, "runs": runs, "differs_from_fp32": differs,
              "upstream_notebook_normaliser": notebook, "jiwer_total_errors_equal": jiwer_equal}
    write_private(out / "rs_upstream.json", json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("runs", "differs_from_fp32", "upstream_notebook_normaliser",
                                             "jiwer_total_errors_equal")}, indent=1))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    for name in ("release", "corpus", "out"):
        r.add_argument(name)
    s = sub.add_parser("score")
    for name in ("release", "corpus", "run_dir", "out"):
        s.add_argument(name)
    args = parser.parse_args(argv)
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    if args.command == "run":
        run(args.release, args.corpus, args.out)
    else:
        score(args.release, args.corpus, args.run_dir, args.out)


if __name__ == "__main__":
    rs_common.run_cli(main)
