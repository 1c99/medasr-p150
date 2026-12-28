"""The port's featurizer against transformers' LasrFeatureExtractor, bit for bit."""

import pytest
import torch

transformers = pytest.importorskip("transformers")

from tt_medasr import features


def _wave(n, seed):
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(n, dtype=torch.float32) / features.RATE
    return (0.2 * torch.sin(2 * torch.pi * 440 * t) + 0.05 * torch.randn(n, generator=g)).clamp(-1, 1)


@pytest.mark.parametrize("n", [400, 401, 559, 560, 16000, 123457, 320000])
def test_equal_to_transformers(n):
    fe = transformers.LasrFeatureExtractor()
    wave = _wave(n, n)
    want = fe(wave.numpy(), sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
    got = features.log_mel(wave)
    assert got.dtype == torch.float32 and torch.equal(got, want.input_features[0])
    assert got.shape == (features.mel_frames(n), 128)
    assert want.attention_mask.shape[1] == got.shape[0] and bool(want.attention_mask.all())


def test_silence_is_the_floor():
    got = features.log_mel(torch.zeros(16000))
    assert torch.equal(got, torch.full_like(got, float(torch.log(torch.tensor(1e-5, dtype=torch.float64)))))


def test_frame_counts():
    assert features.mel_frames(320000) == 1998  # one 20 s chunk
    assert features.encoder_frames(1998) == 497
    with pytest.raises(ValueError):
        features.log_mel(torch.zeros(399))
    with pytest.raises(ValueError):
        features.log_mel(torch.zeros(2, 16000))
