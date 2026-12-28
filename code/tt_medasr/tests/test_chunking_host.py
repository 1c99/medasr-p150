"""Chunking, stride cuts and the CTC collapse against transformers' speech recognition pipeline, with a tiny random
model and a built-in LasrTokenizer (no release file)."""

import numpy as np
import pytest
import torch

transformers = pytest.importorskip("transformers")

from tt_medasr import chunking, features

SECONDS = [1.0, 19.9, 20.0, 20.01, 36.0, 36.01, 52.0, 61.3]


def _wave(seconds, seed):
    rng = np.random.default_rng(seed)
    return (0.1 * rng.standard_normal(int(round(seconds * 16000)))).astype(np.float32)


@pytest.mark.parametrize("seconds", SECONDS)
def test_chunks_equal_transformers(seconds):
    from transformers.pipelines.automatic_speech_recognition import chunk_iter, rescale_stride

    wave = _wave(seconds, 0)
    fe = transformers.LasrFeatureExtractor()
    size, stride = 320000, 32000  # what preprocess() computes for 20 s and 2 s with 640 samples per frame
    theirs = list(chunk_iter(wave, fe, size, stride, stride))
    mine = chunking.chunks(len(wave))
    assert [(e - s, left, r) for s, e, left, r in mine] == [t["stride"] for t in theirs]
    for (s, e, left, r), t in zip(mine, theirs):
        assert torch.equal(features.log_mel(wave[s:e]), t["input_features"][0])
        total, lo, hi = rescale_stride([t["stride"]], 1 / chunking.ALIGN)[0]
        assert chunking.kept_frames(s, e, left, r) == slice(lo, total - hi)


@pytest.mark.parametrize("seconds", [7.0, 45.0])
def test_text_equals_pipeline(seconds):
    torch.manual_seed(0)
    tok = transformers.LasrTokenizer()  # built-in vocabulary: pad, </s>, <unk>, the space mark, extra ids
    enc = transformers.LasrEncoderConfig(num_hidden_layers=1, hidden_size=64, num_attention_heads=2,
                                         intermediate_size=128, subsampling_conv_channels=32)
    model = transformers.LasrForCTC(
        transformers.LasrCTCConfig(encoder_config=enc, vocab_size=len(tok), pad_token_id=tok.pad_token_id)).eval()
    fe = transformers.LasrFeatureExtractor()
    pipe = transformers.pipeline("automatic-speech-recognition", model=model, tokenizer=tok, feature_extractor=fe,
                                 device="cpu")
    wave = _wave(seconds, 1)
    want = pipe({"raw": wave.copy(), "sampling_rate": 16000}, chunk_length_s=20, stride_length_s=2)["text"]
    spans = chunking.chunks(len(wave))
    with torch.no_grad():
        ids = [model(input_features=features.log_mel(wave[s:e])[None]).logits[0].argmax(-1) for s, e, _, _ in spans]
    joined = chunking.join(ids, spans)
    got = tok.decode(joined, skip_special_tokens=False)
    assert want and got == want
    collapsed = chunking.ctc_collapse(joined, blank=tok.pad_token_id)
    assert tok.decode(collapsed, skip_special_tokens=False, group_tokens=False) == want


def test_one_chunk_up_to_20_s():
    assert chunking.chunks(320000) == [(0, 320000, 0, 0)]
    assert len(chunking.chunks(320001)) == 2
    assert chunking.kept_frames(0, 320000, 0, 32000) == slice(0, 450)
