"""`TtMedAsr.encode_device` as one metal trace on command queue 0 (one shape for every chunk).

    tr = TracedMedAsr(model, keep=(4, 8, 12))   # device opened with a trace region
    out = tr.run(wave)                          # one chunk of audio -> host outputs of its real frames
    tr.release()
"""

from __future__ import annotations

import torch

from .model import FRAMES, MEL_FRAMES, TtMedAsr, chunk_inputs

CQ = 0
TRACE_REGION_SIZE = 128 << 20


class TracedMedAsr:
    def __init__(self, model: TtMedAsr, keep: tuple[int, ...] = (), argmax: bool = False):
        tt = model.ttnn
        self.model, self.ttnn, self.device = model, tt, model.device
        blank, _ = chunk_inputs(torch.zeros((MEL_FRAMES - 1) * 160 + 400))
        self.inputs = model.upload(blank)
        model.encode_device(self.inputs, keep, argmax)  # compile every program and prepare the conv weights, eagerly
        tt.synchronize_device(self.device)
        self.trace_id = tt.begin_trace_capture(self.device, cq_id=CQ)
        try:
            self.out = model.encode_device(self.inputs, keep, argmax)
        finally:
            tt.end_trace_capture(self.device, self.trace_id, cq_id=CQ)
        tt.synchronize_device(self.device)

    def load(self, inp: dict) -> None:
        for k, v in inp.items():
            self.ttnn.copy_host_to_device_tensor(self.model.host_input(k, v), self.inputs[k], cq_id=CQ)

    def replay(self, blocking: bool = True) -> None:
        self.ttnn.execute_trace(self.device, self.trace_id, cq_id=CQ, blocking=blocking)

    def run(self, wave) -> dict:
        inp, n = chunk_inputs(wave)
        self.load(inp)
        self.replay()
        if "ids" in self.out:
            return {"ids": self.ttnn.to_torch(self.out["ids"]).reshape(FRAMES)[:n].long()}
        return {k: self.model.read(v, n) for k, v in self.out.items()}

    def release(self) -> None:
        if self.trace_id is not None:
            self.ttnn.release_trace(self.device, self.trace_id)
            self.trace_id = None
