"""The upstream classes of transformers 5.12.1 run on one chunk, with the six compared outputs of
docs/GATES_RS.md section 4 taken by forward hooks. dev/rs_refs.py makes the gate's CPU references with it."""

from __future__ import annotations

import numpy as np
import torch

from tt_medasr import chunking
from tt_medasr.gate_rs import KEEP, OUTPUTS


def load(release, dtype):
    """(feature extractor, LasrForCTC in `dtype`, eval)."""
    from transformers import AutoFeatureExtractor, AutoModelForCTC

    fe = AutoFeatureExtractor.from_pretrained(str(release))
    model = AutoModelForCTC.from_pretrained(str(release), dtype=torch.float32).to(dtype).eval()
    if type(model).__name__ != "LasrForCTC":
        raise ValueError(type(model).__name__)
    return fe, model


@torch.no_grad()
def run_chunk(fe, model, wave: np.ndarray) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """(features, {output: (frames, width)}) of one chunk at batch 1, as the pipeline calls the model."""
    dtype = next(model.parameters()).dtype
    batch = fe(wave, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
    features = batch["input_features"]
    taps = {"sub": model.encoder.subsampler, "enc": model.encoder.out_norm}
    taps.update({f"h{i}": model.encoder.layers[i - 1] for i in KEEP})
    got, hooks = {}, []
    for name, module in taps.items():
        hooks.append(module.register_forward_hook(
            lambda _m, _a, out, name=name: got.__setitem__(name, out[0] if isinstance(out, tuple) else out)))
    try:
        logits = model(input_features=features.to(dtype), attention_mask=batch["attention_mask"]).logits
    finally:
        for h in hooks:
            h.remove()
    got["logits"] = logits
    return features, {o: got[o][0] for o in OUTPUTS}


def run_items(fe, model, audio: dict[str, np.ndarray]) -> dict:
    """{(item, chunk): {output: tensor}} of whole recordings, chunked as the public quick start does."""
    out = {}
    for item, wave in audio.items():
        for k, (start, end, _, _) in enumerate(chunking.chunks(len(wave))):
            out[(item, k)] = run_chunk(fe, model, wave[start:end])[1]
    return out
