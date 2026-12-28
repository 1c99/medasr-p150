"""Development references for M2: the mirror (equal to upstream bit for bit, docs/M1.md) in fp32 and bfloat16 on the
development chunks, keeping every block. Never reads a gate recording. Run in the canonical CPU environment.

    python dev/dev_refs.py <release> <dev audio folder> <out.pt>
"""

from __future__ import annotations

import sys

import torch

from audio import dev_audio
from tt_medasr import chunking, features
from tt_medasr.reference import load_release

BLOCKS = range(1, 18)


def main(release, folder, out_path) -> None:
    audio = dev_audio(folder, release)
    out = {"samples": {item: len(w) for item, w in audio.items()}, "audio": {}, "float32": {}, "bfloat16": {}}
    for dtype in (torch.float32, torch.bfloat16):
        model = load_release(release).to(dtype)
        for item, wave in audio.items():
            for k, (start, end, _, _) in enumerate(chunking.chunks(len(wave))):
                feats = features.log_mel(wave[start:end])
                got = model.encode(feats[None].to(dtype), keep=BLOCKS)
                out[str(dtype).removeprefix("torch.")][(item, k)] = {n: v[0].float().clone() for n, v in got.items()}
                out["audio"][(item, k)] = torch.from_numpy(wave[start:end].copy())
    torch.save(out, out_path)
    print(len(out["audio"]), "chunks")


if __name__ == "__main__":
    main(*sys.argv[1:])
