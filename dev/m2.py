"""M2 on the card, development items only: per-output and per-block PCC / NRMSE of a profile against the fp32
references of dev/dev_refs.py, next to bfloat16's, and the 14 gate metrics pooled over the development chunks.

    python dev/m2.py <release> <devref.pt> <out.json> --profiles accurate [--set name:attention=sdpa ...]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time

import torch

from tt_medasr import chunking, gate
from tt_medasr._vendor.tt_med_common import gates_v2, metrics
from tt_medasr.reference import load_release
from tt_medasr.tt.model import TtMedAsr, chunk_inputs
from tt_medasr.tt.profiles import PROFILES
from tt_medasr.tt.trace import TRACE_REGION_SIZE, TracedMedAsr

BLOCKS = tuple(range(1, 18))
NAMES = ("sub",) + tuple(f"h{i}" for i in BLOCKS) + ("enc", "logits")


def rows_of(run: dict, fp32: dict, bf16: dict, samples: dict, decode) -> list[dict]:
    """Every output pooled over the chunks: metric, bf16's metric, and distance / bound of the v2 rule."""
    keys = sorted(fp32)
    out = []

    def add(name, kind, dv, ev):
        dist = lambda v: 1 - v if kind != "relative_error" else v  # noqa: E731
        bound = gate.K * max(0.0, dist(ev)) + gates_v2.FLOORS[kind]
        out.append({"row": name, "device": dv, "bf16": ev, "used": max(0.0, dist(dv)) / bound})

    for o in NAMES:
        if o not in run[keys[0]]:
            continue
        r, x, b = (torch.cat([d[k][o] for k in keys]) for d in (fp32, run, bf16))
        add(f"{o}_pcc", "similarity", float(metrics.pcc(r, x)), float(metrics.pcc(r, b)))
        add(f"{o}_nrmse", "relative_error", float(metrics.nrmse(r, x)), float(metrics.nrmse(r, b)))
    r, x, b = (torch.cat([d[k]["logits"] for k in keys]) for d in (fp32, run, bf16))
    add("frames_agreement", "agreement", gate.frames_agreement(r, x), gate.frames_agreement(r, b))
    texts = {}
    for label, d in (("fp32", fp32), ("run", run), ("bf16", bf16)):
        texts[label] = []
        for item in sorted({k[0] for k in keys}):
            ks = [k for k in keys if k[0] == item]
            spans = chunking.chunks(samples[item])[: len(ks)]
            texts[label].append(decode(chunking.join([d[k]["logits"].argmax(-1).tolist() for k in ks], spans)))
    add("words_agreement", "agreement", gate.words_agreement(texts["fp32"], texts["run"]),
        gate.words_agreement(texts["fp32"], texts["bf16"]))
    return out


def gated(rows: list[dict]) -> list[dict]:
    """The 14 gate rows among `rows_of`."""
    return [r for r in rows if r["row"] in gate.ROWS]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("release"), p.add_argument("refs"), p.add_argument("out")
    p.add_argument("--profiles", default="accurate")
    p.add_argument("--set", action="append", default=[], help="name:field=value[,field=value] extra candidate")
    p.add_argument("--chunks", type=int, default=0, help="first N chunks only (bring-up)")
    args = p.parse_args()
    import ttnn

    ref = torch.load(args.refs, weights_only=True)
    keys = sorted(ref["audio"])
    if args.chunks:
        keys = keys[: args.chunks]
    decode = gate.load_decoder(args.release)
    candidates = {n: PROFILES[n] for n in args.profiles.split(",") if n}
    for spec in args.set:
        name, fields = spec.split(":", 1)
        candidates[name] = dataclasses.replace(PROFILES["accurate"], **dict(f.split("=") for f in fields.split(",")))
    model = load_release(args.release)
    device = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=TRACE_REGION_SIZE)
    result = {}
    try:
        for name, prof in candidates.items():
            t0 = time.time()
            tt = TtMedAsr(device, model, prof)
            entry = {"profile": dataclasses.asdict(prof)}
            eager = {k: tt.encode(ref["audio"][k], keep=BLOCKS) for k in keys}
            tr = TracedMedAsr(tt, keep=BLOCKS)
            run = {k: tr.run(ref["audio"][k]) for k in keys}
            tr.release()
            entry["trace_differs_from_eager"] = [f"{k[0]}/{k[1]}:{o}" for k in keys for o in NAMES
                                                 if not torch.equal(run[k][o], eager[k][o])]
            fp32 = {k: ref["float32"][k] for k in keys}
            bf16 = {k: ref["bfloat16"][k] for k in keys}
            entry["rows"] = rows_of(run, fp32, bf16, ref["samples"], decode)
            inp, _ = chunk_inputs(ref["audio"][keys[0]])
            tr = TracedMedAsr(tt, argmax=True)
            tr.load(inp)
            times = []
            for _ in range(25):
                s = time.perf_counter()
                tr.replay()
                times.append((time.perf_counter() - s) * 1e3)
            tr.release()
            entry["replay_ms_p50"] = sorted(times[5:])[10]
            entry["seconds"] = round(time.time() - t0, 1)
            result[name] = entry
            rows = gated(entry["rows"])
            worst = max(rows, key=lambda r: r["used"])
            print(f"{name}: replay {entry['replay_ms_p50']:.2f} ms, worst gate row {worst['row']} used "
                  f"{worst['used']:.3f} of bound, trace!=eager {len(entry['trace_differs_from_eager'])}", flush=True)
            for r in rows:
                print(f"    {r['row']:18s} device {r['device']:.6f} bf16 {r['bf16']:.6f} used {r['used']:.3f}")
            with open(args.out, "w") as f:
                json.dump(result, f, indent=1)
    finally:
        ttnn.close_device(device)


if __name__ == "__main__":
    main()
