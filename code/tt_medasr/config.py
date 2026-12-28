"""The model and feature settings this port is built for, and the check of a release folder against them.

Source: the defaults of `LasrCTCConfig` and `LasrFeatureExtractor` in transformers 5.12.1 (Apache-2.0). The shapes
they give hold 105,282,816 float32 values, the number the Hugging Face API reports for google/medasr's
safetensors. The release's own config.json and preprocessor_config.json are gated and were NOT read when this was
written: run `check_release` on them before any weight is used.
"""

from __future__ import annotations

import json
from pathlib import Path

ENCODER = {
    "hidden_size": 512,
    "num_hidden_layers": 17,
    "num_attention_heads": 8,
    "intermediate_size": 2048,
    "hidden_act": "silu",
    "attention_bias": False,
    "convolution_bias": False,
    "conv_kernel_size": 32,
    "subsampling_conv_channels": 256,
    "subsampling_conv_kernel_size": 5,
    "subsampling_conv_stride": 2,
    "num_mel_bins": 128,
    "layer_norm_eps": 1e-6,
    "feed_forward_residual_weights": [1.5, 0.5],
    "conv_residual_weights": [2.0, 1.0],
}
ROPE_THETA = 10000.0
VOCAB_SIZE = 512
BLANK_ID = 0  # the pad token "<epsilon>" is the CTC blank
PARAMETERS_PUBLIC = 105_282_816

FEATURES = {
    "feature_size": 128,
    "sampling_rate": 16000,
    "hop_length": 160,
    "n_fft": 512,
    "win_length": 400,
}
MEL_LOW_HZ, MEL_HIGH_HZ = 125.0, 7500.0  # constants of LasrFeatureExtractor, not settings of the release


def _differences(want: dict, got: dict, where: str) -> list[str]:
    out = []
    for key, value in want.items():
        if key in got:
            have = list(got[key]) if isinstance(got[key], (list, tuple)) else got[key]
            if have != value:
                out.append(f"{where}.{key}: {have!r}, this port is built for {value!r}")
    return out


def check_release(path: str | Path) -> list[str]:
    """Differences between the release folder `path` and the settings above; [] when they agree. A key the release
    leaves out takes the transformers default, which is the value here."""
    path = Path(path)
    cfg = json.loads((path / "config.json").read_text())
    enc = cfg.get("encoder_config", {})
    bad = _differences(ENCODER, enc, "encoder_config")
    if cfg.get("model_type") != "lasr_ctc":
        bad.append(f"model_type: {cfg.get('model_type')!r}")
    if cfg.get("vocab_size", VOCAB_SIZE) != VOCAB_SIZE:
        bad.append(f"vocab_size: {cfg['vocab_size']}")
    if cfg.get("pad_token_id", BLANK_ID) != BLANK_ID:
        bad.append(f"pad_token_id: {cfg['pad_token_id']}")
    rope = enc.get("rope_parameters") or {}
    theta = rope.get("rope_theta", enc.get("rope_theta", ROPE_THETA))
    if theta != ROPE_THETA or rope.get("rope_type", "default") != "default":
        bad.append(f"rope: theta {theta}, type {rope.get('rope_type')!r}")
    pre = json.loads((path / "preprocessor_config.json").read_text())
    bad += _differences(FEATURES, pre, "preprocessor_config")
    return bad
