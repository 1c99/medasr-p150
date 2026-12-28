"""Log-mel features, the host step before the encoder: the same arithmetic as transformers 5.12.1
`LasrFeatureExtractor` (Apache-2.0; symmetric Hann window, power spectrum, Kaldi mel scale, log of at least 1e-5),
all in float64, returned as float32. No normalisation. tests/test_features_host.py compares the two bit for bit.

This file is a modified re-implementation of transformers code (models/lasr/feature_extraction_lasr.py, Apache-2.0,
Copyright 2025 The HuggingFace Inc. team and Google LLC). See NOTICE."""

from __future__ import annotations

import numpy as np
import torch

from .config import FEATURES, MEL_HIGH_HZ, MEL_LOW_HZ

RATE = FEATURES["sampling_rate"]
HOP = FEATURES["hop_length"]
WIN = FEATURES["win_length"]
N_FFT = FEATURES["n_fft"]
N_MEL = FEATURES["feature_size"]


def _mel(hz):
    return 1127.0 * np.log(1.0 + (np.asarray(hz, dtype=np.float64) / 700.0))


def mel_matrix() -> torch.Tensor:
    """(N_FFT // 2 + 1, N_MEL) float64 triangles; the DC bin is left out (all zeros)."""
    bins = N_FFT // 2 + 1
    linear = np.linspace(0.0, RATE / 2.0, bins, dtype=np.float64)[1:]
    spec = _mel(linear)[:, np.newaxis]
    edges = np.linspace(_mel(MEL_LOW_HZ), _mel(MEL_HIGH_HZ), N_MEL + 2, dtype=np.float64)
    low, center, up = (edges[:-2][np.newaxis], edges[1:-1][np.newaxis], edges[2:][np.newaxis])
    weights = np.maximum(0.0, np.minimum((spec - low) / (center - low), (up - spec) / (up - center)))
    return torch.from_numpy(np.pad(weights, [[1, 0], [0, 0]]).astype(np.float64))


MEL = mel_matrix()


def mel_frames(n_samples: int) -> int:
    """Number of log-mel frames of n_samples of audio (no padding, no centring)."""
    if n_samples < WIN:
        raise ValueError(f"need at least {WIN} samples, got {n_samples}")
    return (n_samples - WIN) // HOP + 1


def encoder_frames(n_mel: int) -> int:
    """Frames left after the two stride-2, kernel-5 convolutions without padding."""
    n = (n_mel - 5) // 2 + 1
    return (n - 5) // 2 + 1


def padded_mel_frames(t: int) -> int:
    """The smallest number of mel frames that gives t encoder frames: the length the device port will pad to."""
    return 4 * t + 9


def log_mel(wave: torch.Tensor | np.ndarray) -> torch.Tensor:
    """wave: 1-D audio in [-1, 1] at 16 kHz -> (mel_frames, 128) float32."""
    wave = torch.as_tensor(wave)
    if wave.ndim != 1:
        raise ValueError(f"expected mono audio, got shape {tuple(wave.shape)}")
    mel_frames(wave.shape[0])
    window = torch.hann_window(WIN, periodic=False, dtype=torch.float64)
    frames = wave.to(torch.float32).to(torch.float64).unfold(-1, WIN, HOP)
    power = torch.abs(torch.fft.rfft(window * frames, n=N_FFT)) ** 2
    return torch.log(torch.clamp(power @ MEL, min=1e-5)).to(torch.float32)
