"""The two CPU references of docs/GATES_RS.md section 3 (upstream classes, fp32 and bfloat16), one file per item,
and their v2 manifest. Run in the canonical CPU environment, by dev/rs_refs.sh.

    python dev/rs_refs.py run <release> <corpus> <attempt folder> (--freeze F --at C | --recheck)
    python dev/rs_refs.py manifest <attempt folder>        only after the attempt ended RC=0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import transformers

import rs_common
import upstream
from tt_medasr import gate_rs
from tt_medasr._vendor.tt_med_common import refmanifest
from tt_medasr.config import check_release
from tt_medasr.gate_rs import Stop

ROLE_DTYPE = {"fp32": torch.float32, "bf16": torch.bfloat16}


def check_weights(release: str | Path) -> str:
    """The release revision, after the settings and the weights file are checked against upstream.lock.json."""
    bad = check_release(release)
    if bad:
        raise Stop("; ".join(bad))
    lock = json.loads(gate_rs.LOCK_FILE.read_text())["release"]
    if refmanifest.file_sha256(Path(release) / "model.safetensors") != lock["files"]["model.safetensors"]["sha256"]:
        raise Stop("model.safetensors is not the pinned release")
    return lock["revision"]


def run(release, corpus, out, facts: dict) -> None:
    revision = check_weights(release)
    host = refmanifest.host_env()
    if host["deviations"]:
        raise Stop(f"not the canonical environment: {host['deviations']}")
    reg = gate_rs.registry()
    gate_rs.frames(reg)
    with open(Path(out) / "facts.json", "x") as f:
        json.dump({**facts, "release_revision": revision, "host": host,
                   "transformers": transformers.__version__}, f, indent=1)
    for role, dtype in ROLE_DTYPE.items():
        fe, model = upstream.load(release, dtype)
        for item in reg:
            outputs = upstream.run_chunk(fe, model, gate_rs.load_audio(corpus, item, reg))[1]
            gate_rs.write_item(Path(out) / role, item, outputs)
            print(role, item, "done", flush=True)


def manifest(out) -> None:
    out = Path(out)
    if gate_rs.attempt_fault(out, "refs") is not None:
        raise Stop("the reference step did not end with exit 0")
    facts = json.loads((out / "facts.json").read_text())
    reg = gate_rs.registry()
    doc = gate_rs.build_manifest(out, list(reg), gate_rs.frames(reg), facts["commit"], facts["host"])
    gate_rs.write_manifest(out / gate_rs.MANIFEST_NAME, doc)
    print(len(doc["entries"]), "manifest entries")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    for name in ("release", "corpus", "out"):
        r.add_argument(name)
    rs_common.commit_args(r)
    sub.add_parser("manifest").add_argument("out")
    args = parser.parse_args(argv)
    if args.command == "manifest":
        manifest(args.out)
    else:
        run(args.release, args.corpus, args.out, rs_common.commit_check("refs", args))


if __name__ == "__main__":
    rs_common.run_cli(main)
