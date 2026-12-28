"""M1: the torch mirror against upstream LasrForCTC with the release's weights, bit for bit, fp32 and bfloat16, on
development audio only. Run in the canonical CPU environment (dev/canonical.sh).

    python dev/m1_check.py <release> <dev audio folder> <out.json>
"""

from __future__ import annotations

import json
import sys

import torch

import upstream
from audio import dev_audio
from tt_medasr import chunking, features, gate, text
from tt_medasr._vendor.tt_med_common import refmanifest
from tt_medasr.config import check_release
from tt_medasr.reference import load_release


def main(release, folder, out_path) -> int:
    assert check_release(release) == []
    audio = dev_audio(folder, release)
    decode = gate.load_decoder(release)
    result = {"check_release": [], "host": refmanifest.host_env(), "dtypes": {}}
    for dtype in (torch.float32, torch.bfloat16):
        fe, model = upstream.load(release, dtype)
        mirror = load_release(release).to(dtype)
        differ, chunks, transcripts = [], 0, {}
        for item, wave in audio.items():
            per_chunk, spans = [], chunking.chunks(len(wave))
            for k, (start, end, _, _) in enumerate(spans):
                feats, want = upstream.run_chunk(fe, model, wave[start:end])
                mine = features.log_mel(wave[start:end])
                if not torch.equal(mine[None], feats):
                    differ.append(f"{item}/{k}: features")
                got = mirror.encode(mine[None].to(dtype), keep=gate.KEEP)
                for o in gate.OUTPUTS:
                    if not torch.equal(got[o][0], want[o]):
                        differ.append(f"{item}/{k}: {o}")
                per_chunk.append(want["logits"].argmax(-1).tolist())
                chunks += 1
            transcripts[item] = decode(chunking.join(per_chunk, spans))
        name = str(dtype).removeprefix("torch.")
        result["dtypes"][name] = {"chunks": chunks, "outputs_per_chunk": len(gate.OUTPUTS), "differences": differ,
                                  "transcripts": transcripts}
        print(name, "chunks", chunks, "differences", len(differ), differ[:5])
    from transformers import pipeline

    pipe = pipeline("automatic-speech-recognition", model=release)
    same = {}
    for item, wave in audio.items():
        got = pipe(wave.copy(), chunk_length_s=20, stride_length_s=2, decoder_kwargs={"skip_special_tokens": False})
        mine = result["dtypes"]["float32"]["transcripts"][item]
        same[item] = text.words(got["text"]) == text.words(mine)
    result["words_equal_to_pipeline_fp32"] = same
    print("pipeline words equal:", same)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=1)
    bad = any(v["differences"] for v in result["dtypes"].values()) or not all(same.values())
    return int(bad)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
