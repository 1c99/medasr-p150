"""Speed of docs/GATES_RS.md section 6 item 5, device side only, on item rs001: features + encoder + CTC head +
argmax readback through the trace, the host step and the device time apart; 3 rounds of 200 timed runs after 10
warm-ups. It runs after the score. Run by dev/rs_speed.sh under the card's lock.

    python dev/rs_speed.py <release> <corpus> <run folder> <out folder> (--freeze F --at C | --recheck)
"""

from __future__ import annotations

import argparse
import fcntl
import os
import time
from pathlib import Path

import rs_common
from rs_refs import check_weights
from rs_score import write_new
from tt_medasr import features, gate_rs
from tt_medasr._vendor.tt_med_common.bench import summarize
from tt_medasr.reference import load_release
from tt_medasr.tt.model import FRAMES, TtMedAsr, chunk_inputs
from tt_medasr.tt.trace import TRACE_REGION_SIZE, TracedMedAsr

ITEM = "rs001"
ROUNDS, RUNS, WARMUP = 3, 200, 10
QUIET_LOAD = 1.5
RAM_LOCK = Path.home() / ".ram.lock"


def ram_lock_held(path: Path) -> bool:
    if not path.exists():
        return False
    with open(path, "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return True
        fcntl.flock(f, fcntl.LOCK_UN)
    return False


def load_label(load1: float, held: bool) -> str:
    return "quiet" if load1 < QUIET_LOAD and not held else "not quiet"


def one_round(ttnn, device, tr, wave) -> dict:
    load, held = os.getloadavg()[0], ram_lock_held(RAM_LOCK)
    parts: dict[str, list[float]] = {k: [] for k in ("total", "features_host", "upload", "device", "readback")}
    for i in range(RUNS + WARMUP):
        t0 = time.perf_counter()
        inp, n = chunk_inputs(wave)
        t1 = time.perf_counter()
        tr.load(inp)
        ttnn.synchronize_device(device)
        t2 = time.perf_counter()
        tr.replay()
        t3 = time.perf_counter()
        ttnn.to_torch(tr.out["ids"]).reshape(FRAMES)[:n]
        t4 = time.perf_counter()
        if i >= WARMUP:
            for k, a, b in (("total", t0, t4), ("features_host", t0, t1), ("upload", t1, t2), ("device", t2, t3),
                            ("readback", t3, t4)):
                parts[k].append((b - a) * 1e3)
    return {"label": load_label(load, held), "load1_at_start": load, "ram_lock_held_at_start": held,
            "ms": {k: {**summarize(v), "p99_ms": round(sorted(v)[int(0.99 * len(v)) - 1], 3)}
                   for k, v in parts.items()}}


def run(release, corpus, run_dir, out, facts: dict) -> None:
    import ttnn

    rs_common.read_verdict(run_dir, gate_only=False)  # a separate step after the score
    check_weights(release)
    reg = gate_rs.registry()
    wave = gate_rs.load_audio(corpus, ITEM, reg)
    model = load_release(release)
    device = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=TRACE_REGION_SIZE)
    try:
        tr = TracedMedAsr(TtMedAsr(device, model, gate_rs.PROFILE), argmax=True)
        rounds = [one_round(ttnn, device, tr, wave) for _ in range(ROUNDS)]
        tr.release()
    finally:
        ttnn.close_device(device)
    write_new(Path(out) / "rs_speed.json", {
        **facts, "item": ITEM, "item_seconds": len(wave) / features.RATE,
        "boundary": "features + encoder + CTC head + argmax readback, batch 1; features_host is the pipeline's own "
                    "host step",
        "warmup_runs": WARMUP, "timed_runs": RUNS, "rounds": rounds})
    for r in rounds:
        print(r["label"], "median total ms", r["ms"]["total"])


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    for name in ("release", "corpus", "run", "out"):
        parser.add_argument(name)
    rs_common.commit_args(parser)
    args = parser.parse_args(argv)
    run(args.release, args.corpus, args.run, args.out, rs_common.commit_check("speed", args))


if __name__ == "__main__":
    rs_common.run_cli(main)
