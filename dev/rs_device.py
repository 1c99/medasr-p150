"""The device run of docs/GATES_RS.md section 3: profile accurate, traced, every item. Each item's six outputs are
written as soon as it is finished and then listed with their sha256. Run by dev/rs_device.sh under the card's lock.

    python dev/rs_device.py <release> <corpus> <attempt folder> (--freeze F --at C | --recheck)
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import rs_common
from rs_refs import check_weights
from tt_medasr import gate_rs
from tt_medasr.reference import load_release
from tt_medasr.tt.model import TtMedAsr
from tt_medasr.tt.profiles import PROFILES
from tt_medasr.tt.trace import TRACE_REGION_SIZE, TracedMedAsr


def run_items(tr, corpus, reg: dict, out: Path) -> None:
    for item in reg:
        digest = gate_rs.write_item(out, item, tr.run(gate_rs.load_audio(corpus, item, reg)))
        gate_rs.append_listed(out, f"{item}.pt", digest)
        print(item, "done", flush=True)


def run(release, corpus, out, facts: dict) -> None:
    import transformers
    import ttnn

    out = Path(out)
    revision = check_weights(release)
    reg = gate_rs.registry()
    gate_rs.frames(reg)
    model = load_release(release)
    profile = gate_rs.PROFILE
    with open(out / "facts.json", "x") as f:
        json.dump({**facts, "release_revision": revision, "profile_name": profile,
                   "profile": dataclasses.asdict(PROFILES[profile]), "traced": True,
                   "transformers": transformers.__version__,
                   "host_steps": "log-mel features, padding, masks; argmax, chunk join, CTC decode"}, f, indent=1)
    device = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=TRACE_REGION_SIZE)
    try:
        tr = TracedMedAsr(TtMedAsr(device, model, profile), keep=gate_rs.KEEP)
        run_items(tr, corpus, reg, out)
        tr.release()
    finally:
        ttnn.close_device(device)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    for name in ("release", "corpus", "out"):
        parser.add_argument(name)
    rs_common.commit_args(parser)
    args = parser.parse_args(argv)
    run(args.release, args.corpus, args.out, rs_common.commit_check("device", args))


if __name__ == "__main__":
    rs_common.run_cli(main)
