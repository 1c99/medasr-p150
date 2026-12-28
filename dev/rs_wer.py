"""The reported word error rate of docs/GATES_RS.md section 6 items 2 and 3, for all three runs. It starts only
after the gate verdict is written, and prints and writes numbers only, no transcript text. Run by dev/rs_wer.sh.

    python dev/rs_wer.py <release> <corpus> <run folder> <out folder> (--freeze F --at C | --recheck)
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

import rs_common
from rs_score import check_selection, write_new
from tt_medasr import gate_rs, rs_select, text
from tt_medasr._vendor.tt_med_common import refmanifest
from tt_medasr.gate_rs import Stop

RUNS = refmanifest.ROLES + ("device",)


def without_fillers(words: list[str]) -> list[str]:
    return [w for w in words if w not in gate_rs.FILLERS]


def hypothesis_words(transcript: str) -> list[str]:
    """{...} and [...] markup dropped, then text.words, then the fillers removed."""
    return without_fillers(text.words(re.sub(r"\{[^{}]*\}|\[[^\[\]]*\]", " ", transcript)))


def reference_words(reference: str) -> list[str]:
    """The reference text is already free of <...> markup (rs_select.reference_texts)."""
    return without_fillers(text.words(reference))


def consultation(file: str) -> str:
    return Path(file).stem.rsplit("_", 1)[0]


def bootstrap(clusters: list[str], dev_edits, fp32_edits, words) -> dict:
    """The device minus fp32 difference in pooled word error rate, with a 95 % percentile interval over resamples of
    the consultations."""
    names = sorted(set(clusters))
    index = {name: n for n, name in enumerate(names)}
    sums = np.zeros((3, len(names)))
    for c, *values in zip(clusters, dev_edits, fp32_edits, words):
        sums[:, index[c]] += values
    rng = np.random.default_rng(gate_rs.BOOTSTRAP["seed"])
    draws = rng.integers(0, len(names), size=(gate_rs.BOOTSTRAP["resamples"], len(names)))
    dev, fp32, total = (sums[k][draws].sum(axis=1) for k in range(3))
    low, high = np.percentile((dev - fp32) / total, [2.5, 97.5])
    point = (sums[0].sum() - sums[1].sum()) / sums[2].sum()
    return {"device_minus_fp32": float(point), "interval_95": [float(low), float(high)], "consultations": len(names),
            **gate_rs.BOOTSTRAP, "numpy": np.__version__}


def report(reg: dict, references: dict[str, str], hyps: dict[str, dict[str, str]]) -> dict:
    """WER of each run over all items, pooled and per channel. A device transcript that is missing counts as empty;
    a missing transcript of a reference run stops."""
    for run in refmanifest.ROLES:
        absent = [i for i in reg if i not in hyps[run]]
        if absent:
            raise Stop(f"the {run} run has no transcript of {', '.join(absent)}")
    empty = [i for i in reg if i not in hyps["device"]]
    hyps = {**hyps, "device": {i: hyps["device"].get(i, "") for i in reg}}
    ref = {i: reference_words(references[i]) for i in reg}
    errors = {run: {i: text.edits(ref[i], hypothesis_words(hyps[run][i])) for i in reg} for run in RUNS}
    wer = {}
    for name in ("all",) + tuple(rs_select.PER_FILE):
        mine = [i for i in reg if name in ("all", rs_select.channel_of(reg[i]["file"]))]
        words = sum(len(ref[i]) for i in mine)
        wer[name] = {"items": len(mine), "reference_words": words,
                     "wer": {run: sum(errors[run][i] for i in mine) / words if words else None for run in RUNS}}
    return {"items_without_a_device_transcript": empty, "wer": wer,
            "difference": bootstrap([consultation(reg[i]["file"]) for i in reg],
                                    [errors["device"][i] for i in reg], [errors["fp32"][i] for i in reg],
                                    [len(ref[i]) for i in reg]),
            "items_differing_from_fp32": {run: sum(hyps[run][i] != hyps["fp32"][i] for i in reg)
                                          for run in ("bf16", "device")}}


def transcripts(release, run_dir: Path, reg: dict) -> dict[str, dict[str, str]]:
    """{run: {item: transcript}} from the logits, kept in memory only."""
    decode = gate_rs.load_decoder(release)
    refs_dir = gate_rs.last_attempt(run_dir / "refs")
    refs = gate_rs.load_references(json.loads((rs_common.ROOT / gate_rs.MANIFEST_PATH).read_text()), refs_dir)
    device = gate_rs.load_device(rs_common.device_attempt(run_dir), reg)
    n_frames = gate_rs.frames(reg)
    out = {run: {} for run in RUNS}
    for i, e in reg.items():
        logits = {run: refs.get((run, i, "logits"), (None, None))[1] for run in refmanifest.ROLES}
        logits["device"] = device.get(i, {}).get("logits")
        for run, value in logits.items():
            if value is not None and tuple(value.shape) == (n_frames[i], gate_rs.WIDTH["logits"]):
                out[run][i] = gate_rs.transcript(value.float(), e["end"] - e["start"], decode)
    return out


def run(release, corpus, run_dir, out, facts: dict) -> None:
    run_dir = Path(run_dir)
    verdict, digest = rs_common.read_verdict(run_dir)
    selection = check_selection(corpus)
    reg = gate_rs.registry()
    hyps = transcripts(release, run_dir, reg)
    result = report(reg, rs_select.reference_texts(corpus, selection), hyps)
    write_new(Path(out) / "rs_wer.json", {"label": "reported, not gated", **facts, "rs_verdict_sha256": digest,
                                          "gate_verdict": verdict["verdict"], **result})
    print(json.dumps({"items_without_a_device_transcript": result["items_without_a_device_transcript"],
                      "wer": result["wer"], "difference": result["difference"],
                      "items_differing_from_fp32": result["items_differing_from_fp32"]}, indent=1))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    for name in ("release", "corpus", "run", "out"):
        parser.add_argument(name)
    rs_common.commit_args(parser)
    args = parser.parse_args(argv)
    run(args.release, args.corpus, args.run, args.out, rs_common.commit_check("wer", args))


if __name__ == "__main__":
    rs_common.run_cli(main)
