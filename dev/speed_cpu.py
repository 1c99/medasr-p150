"""Speed of docs/GATES.md 6.4, CPU side, on the same audio and boundary as dev/speed_device.py: upstream feature
extractor + LasrForCTC + argmax, fp32 and bfloat16. Source dev/canonical.sh first; --threads overrides the 8.

    python dev/speed_cpu.py <release> <dev audio folder> <out.json> <threads>
"""

from __future__ import annotations

import json
import os
import sys
import time

import torch

import upstream
from audio import dev_audio
from tt_medasr import chunking
from tt_medasr._vendor.tt_med_common.bench import summarize

RUNS, WARMUP = 20, 2


def main(release, folder, out_path, threads) -> None:
    torch.set_num_threads(int(threads))
    audio = dev_audio(folder, release)
    wave = audio["d06"][:320000]
    out = {"threads": int(threads), "cpus": os.cpu_count(), "loadavg_before": os.getloadavg(), "dtypes": {}}
    for name, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        fe, model = upstream.load(release, dtype)

        @torch.no_grad()
        def step(w):
            batch = fe(w, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
            logits = model(input_features=batch["input_features"].to(dtype),
                           attention_mask=batch["attention_mask"]).logits
            return logits.argmax(-1)

        ms = []
        for i in range(RUNS + WARMUP):
            t0 = time.perf_counter()
            step(wave)
            if i >= WARMUP:
                ms.append((time.perf_counter() - t0) * 1e3)
        t0 = time.perf_counter()
        seconds = 0.0
        for x in audio.values():
            for start, end, _, _ in chunking.chunks(len(x)):
                step(x[start:end])
            seconds += len(x) / 16000
        wall = time.perf_counter() - t0
        out["dtypes"][name] = {"chunk_ms": summarize(ms), "audio_s": round(seconds, 2), "wall_s": round(wall, 4),
                               "audio_s_per_wall_s": round(seconds / wall, 1)}
        print(name, out["dtypes"][name], flush=True)
    out["loadavg_after"] = os.getloadavg()
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
