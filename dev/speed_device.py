"""Speed of docs/GATES.md 6.4, device side, on development audio: one 20 s chunk, features + encoder + CTC head +
argmax readback through the trace, host and device time apart; then whole recordings.

    python dev/speed_device.py <release> <dev audio folder> <out.json>
"""

from __future__ import annotations

import json
import os
import sys
import time

from audio import dev_audio
from tt_medasr import chunking
from tt_medasr._vendor.tt_med_common.bench import summarize
from tt_medasr.reference import load_release
from tt_medasr.tt.model import FRAMES, TtMedAsr, chunk_inputs
from tt_medasr.tt.trace import TRACE_REGION_SIZE, TracedMedAsr

RUNS, WARMUP = 200, 10


def main(release, folder, out_path) -> None:
    import ttnn

    audio = dev_audio(folder, release)
    wave = audio["d06"][:320000]  # a full 20 s window
    model = load_release(release)
    load = [os.getloadavg()]
    device = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=TRACE_REGION_SIZE)
    try:
        tr = TracedMedAsr(TtMedAsr(device, model), argmax=True)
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
        seconds, t0 = 0.0, None
        for i in range(2):  # the first pass is warm-up
            t0 = time.perf_counter()
            seconds = 0.0
            for x in audio.values():
                for start, end, _, _ in chunking.chunks(len(x)):
                    tr.run(x[start:end])
                seconds += len(x) / 16000
            wall = time.perf_counter() - t0
        tr.release()
    finally:
        ttnn.close_device(device)
    load.append(os.getloadavg())
    out = {"chunk_audio_s": 20.0, "boundary": "features + encoder + CTC head + argmax readback, batch 1",
           "ms": {k: {**summarize(v), "p99_ms": round(sorted(v)[int(0.99 * len(v)) - 1], 3)} for k, v in parts.items()},
           "whole_recordings": {"audio_s": round(seconds, 2), "wall_s": round(wall, 4),
                                "audio_s_per_wall_s": round(seconds / wall, 1)},
           "loadavg_before_after": load, "cpus": os.cpu_count()}
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
