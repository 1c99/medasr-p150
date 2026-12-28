"""The score of docs/GATES_RS.md: the 14 rows and the verdict first (rs_verdict.json and its sha256), then the
per-channel rows (section 6 item 1). It prints no transcript text. Run by dev/rs_score.sh.

    python dev/rs_score.py <release> <corpus> <run folder> <out folder> (--freeze F --at C | --recheck)

The out folder is the score attempt. The run folder holds refs/attempt-n and device/attempt-n.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
from pathlib import Path

import rs_common
from tt_medasr import gate_rs, rs_select
from tt_medasr.gate_rs import Stop


def write_new(path: Path, value) -> bytes:
    data = (json.dumps(value, indent=1) + "\n").encode()
    with open(path, "xb") as f:
        f.write(data)
    return data


def rows_record(results) -> list[dict]:
    return [dataclasses.asdict(r) for r in results]


def check_selection(corpus) -> dict:
    """The selection run again, after checking that it gives the recorded inputs byte for byte."""
    selection = rs_select.select(corpus)
    if rs_select.render_inputs(selection) != rs_select.INPUTS_FILE.read_text():
        raise Stop("the selection does not give the recorded inputs")
    return selection


def run(release, corpus, run_dir, out, facts: dict) -> None:
    run_dir, out = Path(run_dir), Path(out)
    if out.resolve().is_relative_to(rs_common.ROOT):
        raise Stop("the verdict is never written inside the checkout")
    device = rs_common.device_attempt(run_dir)
    refs = gate_rs.last_attempt(run_dir / "refs")
    state, traceback, host = gate_rs.run_state(device, "device")
    beside, unread = {"device": host, "refs": None}, {}
    if refs and (refs / "run.log").is_file():
        beside["refs"] = gate_rs.run_state(refs, "refs")[2]
    else:
        unread["refs"] = "no run.log to read"
    write_new(out / "rs_state.json", {"state": state, "traceback_in_log": traceback,
                                      "host_record_of_complete_attempts": beside, "host_record_not_read": unread,
                                      "device_attempt": device.name})
    print("run", state, "(a Traceback is in the log of this complete run)" if traceback else "", flush=True)
    for step, found in beside.items():
        if found:
            print(f"the host's record of the complete {step} attempt shows: {', '.join(found)}", flush=True)
    check_selection(corpus)
    reg = gate_rs.registry()
    if refs is None:
        raise Stop("there is no reference attempt")
    manifest_bytes = (rs_common.ROOT / gate_rs.MANIFEST_PATH).read_bytes()
    manifest = json.loads(manifest_bytes)
    stopped = state != "complete"
    results, items = gate_rs.score(refs, manifest, device, release, reg, stopped=stopped)
    verdict = gate_rs.verdict(results, state)
    data = write_new(out / "rs_verdict.json", {
        "verdict": verdict, **facts, "device_attempt": device.name, "traceback_in_log": traceback,
        "host_record_of_complete_attempts": beside, "host_record_not_read": unread,
        "items_pooled": len(items), "items_registered": len(reg),
        "label": f"over the {len(items)} items with a listed device file and references" if stopped else "all items",
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(), "rows": rows_record(results)})
    with open(out / "rs_verdict.json.sha256", "x") as f:
        f.write(hashlib.sha256(data).hexdigest() + "\n")
    for r in results:
        print(f"{r.key:18s} {r.verdict:12s} d_dev {r.d_device} e_ref {r.e_ref} bound {r.bound}")
    print("VERDICT", verdict, f"({len(items)} of {len(reg)} items)", flush=True)

    channels = {}
    for channel in rs_select.PER_FILE:
        only = {i for i, e in reg.items() if rs_select.channel_of(e["file"]) == channel}
        results, items = gate_rs.score(refs, manifest, device, release, reg, stopped=stopped, only=only)
        channels[channel] = {"items_pooled": len(items), "rows": rows_record(results)}
    write_new(out / "rs_channels.json", {"label": "per channel, reported, not the gate", "channels": channels})


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    for name in ("release", "corpus", "run", "out"):
        parser.add_argument(name)
    rs_common.commit_args(parser)
    args = parser.parse_args(argv)
    run(args.release, args.corpus, args.run, args.out, rs_common.commit_check("score", args))


if __name__ == "__main__":
    rs_common.run_cli(main)
