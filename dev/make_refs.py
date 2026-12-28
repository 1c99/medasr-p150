"""M3, step 1: the two CPU references of docs/GATES.md section 3 (upstream classes, fp32 and bfloat16), written with
their v2 manifest. Run once, in the canonical CPU environment (dev/canonical.sh).

    python dev/make_refs.py <release> <gate audio folder> <refs folder> <port commit>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

import upstream
from tt_medasr import gate
from tt_medasr._vendor.tt_med_common import refmanifest
from tt_medasr.config import check_release


def main(release, audio_dir, refs, commit) -> None:
    bad = check_release(release)
    if bad:
        sys.exit("; ".join(bad))
    host = refmanifest.host_env()
    if host["deviations"]:
        sys.exit(f"not the canonical environment: {host['deviations']}")
    root = Path(refs)
    root.mkdir(parents=True)  # a second run must not overwrite the references of the first
    audio = {item: gate.load_audio(audio_dir, item) for item in gate.items()}
    entries = []
    for role, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        fe, model = upstream.load(release, dtype)
        entries += gate.write_reference(root, upstream.run_items(fe, model, audio), audio_dir, role)
        print(role, "done", flush=True)
    doc = refmanifest.build("medasr-p150", commit, entries, host)
    (root / "reference_manifest.v2.json").write_text(json.dumps(doc, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
