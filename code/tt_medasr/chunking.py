"""Long audio, as the public quick start runs it: `pipeline(..., chunk_length_s=20, stride_length_s=2)` of
transformers 5.12.1 (Apache-2.0). 20 s chunks overlap by 2 s on each side (a step of 16 s); the frames of the
overlap are dropped, the greedy ids are concatenated and the CTC collapse runs once over the joined sequence.
This is not the Hann-weighted posterior fusion of the paper (arXiv 2605.16555 section 2.3).
tests/test_chunking_host.py compares these with transformers.

This file is a modified re-implementation of transformers code (pipelines/automatic_speech_recognition.py, Copyright 2021
The HuggingFace Team, and the CTC decoding of models/lasr/tokenization_lasr.py, Copyright 2025 The HuggingFace Inc. team and Google LLC;
both Apache-2.0). See NOTICE."""

from __future__ import annotations

from itertools import groupby

from .config import BLANK_ID
from .features import HOP, RATE

ALIGN = 4 * HOP  # samples per encoder frame: the two stride-2 convolutions on 10 ms frames
CHUNK_S, STRIDE_S = 20.0, 2.0


def chunks(n_samples: int, chunk_s: float = CHUNK_S, stride_s: float = STRIDE_S) -> list[tuple[int, int, int, int]]:
    """(start, end, left stride, right stride) in samples for each chunk of an n_samples recording."""
    size = int(round(chunk_s * RATE / ALIGN) * ALIGN)
    stride = int(round(stride_s * RATE / ALIGN) * ALIGN)
    out = []
    for start in range(0, n_samples, size - 2 * stride):
        end = min(start + size, n_samples)
        left = 0 if start == 0 else stride
        last = start + size >= n_samples
        if end - start > left:
            out.append((start, end, left, 0 if last else stride))
        if last:
            break
    return out


def kept_frames(start: int, end: int, left: int, right: int) -> slice:
    """The encoder frames of a chunk that reach the transcript."""
    total = int(round((end - start) / ALIGN))
    lo = int(round(left / (end - start) * total))
    hi = total - int(round(right / (end - start) * total))
    return slice(lo, hi)


def join(ids_per_chunk, spans) -> list[int]:
    """Greedy ids of every chunk (one id per encoder frame), cut to the kept frames and concatenated."""
    out: list[int] = []
    for ids, span in zip(ids_per_chunk, spans, strict=True):
        out += [int(i) for i in ids][kept_frames(*span)]
    return out


def ctc_collapse(ids, blank: int = BLANK_ID) -> list[int]:
    """Merge repeats, then drop blanks: what `LasrTokenizer` does before the pieces are joined."""
    return [k for k, _ in groupby(int(i) for i in ids) if k != blank]
