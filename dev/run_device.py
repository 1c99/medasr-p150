"""M3, step 2: the one device run of docs/GATES.md section 3. The default profile, traced, every gate chunk; the
outputs of the real frames go to <out.pt> with the run's facts. Refuses to overwrite a run.

    python dev/run_device.py <release> <gate audio folder> <out.pt> <port commit>
"""

from __future__ import annotations

import dataclasses
import sys
import time
from pathlib import Path

import torch

from tt_medasr import chunking, gate
from tt_medasr.reference import load_release
from tt_medasr.tt.model import TtMedAsr
from tt_medasr.tt.profiles import DEFAULT_PROFILE, PROFILES
from tt_medasr.tt.trace import TRACE_REGION_SIZE, TracedMedAsr


def main(release, audio_dir, out_path, commit) -> None:
    import ttnn

    if Path(out_path).exists():
        sys.exit("this run exists: the first complete run is the result (docs/GATES.md)")
    gate.verify_inputs(audio_dir)
    model = load_release(release)
    started = time.strftime("%Y-%m-%d %H:%M:%S %z")
    device = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=TRACE_REGION_SIZE)
    try:
        tr = TracedMedAsr(TtMedAsr(device, model, DEFAULT_PROFILE), keep=gate.KEEP)
        outputs = {}
        for item in gate.items():
            wave = gate.load_audio(audio_dir, item)
            for k, (start, end, _, _) in enumerate(chunking.chunks(len(wave))):
                outputs[(item, k)] = tr.run(wave[start:end])
        tr.release()
    finally:
        ttnn.close_device(device)
    facts = {"port_commit": commit, "started": started, "profile_name": DEFAULT_PROFILE,
             "profile": dataclasses.asdict(PROFILES[DEFAULT_PROFILE]), "chunks": len(outputs),
             "traced": True, "host_steps": "log-mel features, padding, masks; argmax, chunk join, CTC decode"}
    torch.save({"facts": facts, "outputs": outputs}, out_path)
    print(len(outputs), "chunks written")


if __name__ == "__main__":
    main(*sys.argv[1:])
