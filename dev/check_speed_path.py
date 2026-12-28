"""The speed path (device argmax, no taps) against the gate path (logits read back, argmax on the host), on every
development chunk: the timed graph has to produce the ids the checked graph produces.

    python dev/check_speed_path.py <release> <dev audio folder> <out.json>
"""

from __future__ import annotations

import json
import sys

from audio import dev_audio
from tt_medasr import chunking
from tt_medasr.reference import load_release
from tt_medasr.tt.model import TtMedAsr
from tt_medasr.tt.trace import TRACE_REGION_SIZE, TracedMedAsr


def main(release, folder, out_path) -> int:
    import ttnn

    chunks = [w[s:e] for w in dev_audio(folder, release).values() for s, e, _, _ in chunking.chunks(len(w))]
    device = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=TRACE_REGION_SIZE)
    try:
        model = TtMedAsr(device, load_release(release))
        ids = []
        tr = TracedMedAsr(model, argmax=True)
        ids.append([tr.run(c)["ids"] for c in chunks])
        tr.release()
        tr = TracedMedAsr(model)
        ids.append([tr.run(c)["logits"].argmax(-1) for c in chunks])
        tr.release()
    finally:
        ttnn.close_device(device)
    frames = sum(len(x) for x in ids[1])
    differ = sum(int((a != b).sum()) for a, b in zip(*ids, strict=True))
    out = {"chunks": len(chunks), "frames": frames, "frames_that_differ": differ}
    print(out)
    with open(out_path, "w") as f:
        json.dump(out, f)
    return int(differ > 0)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
