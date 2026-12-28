"""Speak the dictations of tt_medasr.samples with macOS `say` into eval/cache/<split>_audio/<id>.wav (16 kHz mono
int16, git-ignored) and write docs/GATES_INPUTS.md with their sha256. macOS only. It refuses to overwrite existing
audio: the gate runs on the files whose hashes are committed, not on a new rendering.

    PYTHONPATH=code .venv/bin/python dev/make_audio.py
"""

from __future__ import annotations

import hashlib
import platform
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

from tt_medasr import chunking, samples

ROOT = Path(__file__).resolve().parents[1]
RATE = 16000


def speak(item, tmp: Path) -> np.ndarray:
    out = tmp / f"{item.id}.wav"
    subprocess.run(["say", "-v", item.voice, "-o", str(out), "--file-format=WAVE", f"--data-format=LEI16@{RATE}",
                    item.text], check=True)
    with wave.open(str(out)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (RATE, 1, 2)
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64)


def add_noise(speech: np.ndarray, snr_db: float, seed: int) -> np.ndarray:
    noise = np.random.default_rng(seed).standard_normal(speech.shape[0])
    target = np.sqrt(np.mean(speech**2)) / 10 ** (snr_db / 20)
    return speech + noise * target / np.sqrt(np.mean(noise**2))


def main() -> None:
    splits = {"dev": samples.DEV_ITEMS, "gate": samples.GATE_ITEMS}
    rows = []
    for split, items in splits.items():
        folder = ROOT / "eval/cache" / f"{split}_audio"
        if folder.exists() and any(folder.iterdir()):
            sys.exit(f"{folder.relative_to(ROOT)} already holds audio: not overwritten")
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            for index, item in enumerate(items):
                audio = speak(item, Path(tmp))
                if item.noisy:
                    audio = add_noise(audio, samples.SNR_DB, seed=1000 * (split == "gate") + index)
                pcm = np.clip(np.round(audio), -32768, 32767).astype("<i2")
                path = folder / f"{item.id}.wav"
                with wave.open(str(path), "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(RATE)
                    w.writeframes(pcm.tobytes())
                rows.append((split, item, len(pcm), len(chunking.chunks(len(pcm))),
                             hashlib.sha256(path.read_bytes()).hexdigest()))
    lines = ["# Gate and development audio (docs/GATES.md 2.3)", "",
             f"Made once by dev/make_audio.py with macOS {platform.mac_ver()[0]} `say`, numpy {np.__version__}, "
             "before any device code existed and before the model had been run on any of these files.",
             "The WAV files are git-ignored and are not published.", "",
             "| split | item | voice | noise | samples | seconds | chunks | sha256 |", "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {s} | {i.id} | {i.voice} | {f'{samples.SNR_DB:g} dB' if i.noisy else 'none'} | {n} | {n / RATE:.2f} "
              f"| {k} | {h} |" for s, i, n, k, h in rows]
    (ROOT / "docs/GATES_INPUTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[6:]))


if __name__ == "__main__":
    main()
