"""Precision profiles and op choices of the device encoder: one table, read by model.py."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    weights: str = "bfloat16"  # matmul and depthwise weights
    act: str = "bfloat16"  # matmul inputs; the residual stream and LayerNorm are fp32 in every profile
    fidelity: str = "HiFi4"  # every op, fp32 destination accumulation
    attention: str = "matmul"  # "matmul" (QK^T, fp32 softmax, V) or "sdpa"
    depthwise: str = "conv1d"  # "conv1d" (groups=512) or "shift" (32 shifted copies, scaled and summed)


# accurate: SDPA attention, chosen over matmul attention for its shorter replay.
PROFILES: dict[str, Profile] = {"accurate": Profile(attention="sdpa")}
DEFAULT_PROFILE = "accurate"
