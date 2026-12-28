"""Development audio only (d01-d06 and the release's test_audio.wav). Gate recordings are read only through
tt_medasr.gate.load_audio, by dev/make_refs.py and dev/run_device.py."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from tt_medasr import samples


def read_wav(path) -> np.ndarray:
    with wave.open(str(path)) as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (16000, 1, 2):
            raise ValueError(f"{Path(path).name}: not 16 kHz mono int16")
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768


def dev_audio(folder, release=None) -> dict[str, np.ndarray]:
    out = {i.id: read_wav(Path(folder) / f"{i.id}.wav") for i in samples.DEV_ITEMS}
    if release is not None:
        out["test_audio"] = read_wav(Path(release) / "test_audio.wav")
    return out
