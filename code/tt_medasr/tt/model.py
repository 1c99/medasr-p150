"""The MedASR encoder and CTC head in TTNN on one Blackhole p150a, for one 20 s chunk at batch 1, padded to 512
encoder frames (16 tiles; one shape, one trace).

  host    log-mel features (`features.log_mel`), zero-padded to 2057 frames; the two frame masks.
  device  subsampler (each stride-2 convolution is 5 strided row slices, concatenated, then one matmul: exact), 17
          Conformer blocks, final LayerNorm, CTC head. BatchNorm is folded into the depthwise weights and bias.
  host    crop to the real frames; argmax, chunk join and CTC decode as on the CPU.

The op sequence follows `reference.MedAsrCtc`, which equals upstream bit for bit. Frames beyond the
real ones are masked as attention keys and zeroed before the depthwise convolution, so the real frames compute what
the unpadded CPU run computes.
"""

from __future__ import annotations

import importlib

import torch

from .. import features
from .profiles import DEFAULT_PROFILE, PROFILES, Profile

FRAMES = 512
MEL_FRAMES = features.padded_mel_frames(FRAMES)  # 2057
DIM, HEADS, HEAD_DIM, KERNEL = 512, 8, 64, 32
PAD_LEFT, PAD_RIGHT = 15, 16  # torch padding="same" for an even kernel
SUB_K, SUB_STRIDE = 5, 2


def host_tensors(model) -> dict:
    """fp32 host tensors of `reference.MedAsrCtc` in the device layout ([in, out] matmul weights). Scales that are
    powers of two or halves (residual weights) are folded in exactly."""
    e = model.encoder
    t = lambda m: m.weight.detach().float().T.contiguous()  # noqa: E731  nn.Linear
    row = lambda v: v.detach().float().reshape(1, 1, -1)  # noqa: E731
    conv_k = lambda w: w.detach().float().permute(2, 1, 0).reshape(-1, w.shape[0])  # noqa: E731  [k*in, out]
    s = e.subsampler
    out = {"dense0_w": t(s.dense_0), "dense0_b": row(s.dense_0.bias), "conv0_w": conv_k(s.conv_0.weight),
           "conv0_b": row(s.conv_0.bias), "conv1_w": conv_k(s.conv_1.weight), "conv1_b": row(s.conv_1.bias),
           "dense1_w": t(s.dense_1), "dense1_b": row(s.dense_1.bias), "out_norm": row(e.out_norm.weight),
           "head_w": model.ctc_head.weight.detach().float()[:, :, 0].T.contiguous(), "head_b": row(model.ctc_head.bias),
           "blocks": []}
    for b in e.layers:
        ff, cw = b.ff_w, b.conv_w
        a, c = b.self_attn, b.conv
        n = c.norm
        scale = (n.weight / torch.sqrt(n.running_var + n.eps)).detach().double()
        bias = (n.bias.detach().double() - n.running_mean.double() * scale)
        depth = (c.depthwise_conv.weight.detach().double() * scale[:, None, None]).float()  # [D, 1, K]
        out["blocks"].append({
            "ln_ff1": row(b.norm_feed_forward1.weight), "ff1_w1": t(b.feed_forward1.linear1),
            "ff1_w2": ff[1] * t(b.feed_forward1.linear2),
            "ln_att": row(b.norm_self_att.weight),
            "qkv_w": torch.cat([a.q_proj.weight, a.k_proj.weight, a.v_proj.weight]).detach().float().T.contiguous(),
            "o_w": t(a.o_proj),
            "ln_conv": row(b.norm_conv.weight), "pw1_w": c.pointwise_conv1.weight.detach().float()[:, :, 0].T.contiguous(),
            "dw_w": depth, "dw_b": bias.float(),
            "pw2_w": cw[1] * c.pointwise_conv2.weight.detach().float()[:, :, 0].T.contiguous(),
            "ln_ff2": row(b.norm_feed_forward2.weight), "ff2_w1": t(b.feed_forward2.linear1),
            "ff2_w2": ff[1] * t(b.feed_forward2.linear2),
            "ln_out": row(b.norm_out.weight),
            "keep": float(ff[0]), "conv_keep": float(cw[0]),
        })
    return out


def rope_tables(model) -> tuple[torch.Tensor, torch.Tensor]:
    """(cos, sin) [1, 1, FRAMES, HEAD_DIM] in fp32, by the reference module."""
    cos, sin = model.encoder.rotary_emb(torch.zeros(1, FRAMES, 1))
    return cos.float().unsqueeze(1), sin.float().unsqueeze(1)


def chunk_inputs(wave) -> tuple[dict, int]:
    """(host tensors {"mel", "valid", "key"} of one chunk of audio, number of real encoder frames)."""
    mel = features.log_mel(wave)
    n = features.encoder_frames(mel.shape[0])
    if mel.shape[0] > MEL_FRAMES:
        raise ValueError(f"chunk of {mel.shape[0]} mel frames: the device encoder holds {MEL_FRAMES}")
    if n < 1:
        raise ValueError(f"chunk of {mel.shape[0]} mel frames: too short for one encoder frame")
    padded = torch.zeros(1, MEL_FRAMES, mel.shape[1])
    padded[0, : mel.shape[0]] = mel
    valid = (torch.arange(FRAMES) < n).float()
    key = torch.where(valid > 0, 0.0, -1e9).reshape(1, 1, 1, FRAMES)
    return {"mel": padded, "valid": valid.reshape(1, FRAMES, 1), "key": key}, n


class TtMedAsr:
    """Device-resident weights for one profile. `chunk_inputs` (host) -> `upload` -> `encode_device` (the traced
    graph) -> `read`."""

    def __init__(self, device, model, profile: str | Profile = DEFAULT_PROFILE, ttnn_mod=None):
        self.ttnn = tt = ttnn_mod or importlib.import_module("ttnn")
        self.device = device
        self.profile = p = PROFILES[profile] if isinstance(profile, str) else profile
        self.wdtype, self.adtype = getattr(tt, p.weights), getattr(tt, p.act)
        self.cc = tt.init_device_compute_kernel_config(
            device.arch(), math_fidelity=getattr(tt.MathFidelity, p.fidelity), math_approx_mode=False,
            fp32_dest_acc_en=True, packer_l1_acc=True)
        # ttnn.conv1d takes row-major host weights, which bfloat8_b cannot be: the depthwise weights stay bf16 then
        self.dwdtype = tt.bfloat16 if p.weights == "bfloat8_b" else self.wdtype
        host = host_tensors(model.float())
        self.blocks = []
        for b in host.pop("blocks"):
            d = {k: self._up(b[k], self.wdtype) for k in ("ff1_w1", "ff1_w2", "qkv_w", "o_w", "pw1_w", "pw2_w",
                                                          "ff2_w1", "ff2_w2")}
            d.update({k: self._up(b[k], tt.float32) for k in ("ln_ff1", "ln_att", "ln_conv", "ln_ff2", "ln_out")})
            d["keep"], d["conv_keep"] = b["keep"], b["conv_keep"]
            if p.depthwise == "shift":
                d["dw"] = [self._up(b["dw_w"][:, 0, k].reshape(1, 1, -1), self.wdtype) for k in range(KERNEL)]
                d["dw_b"] = self._up(b["dw_b"].reshape(1, 1, -1), tt.float32)
            else:
                d["dw_host"] = (tt.from_torch(b["dw_w"].contiguous(), dtype=self.dwdtype),
                                tt.from_torch(b["dw_b"].reshape(1, 1, 1, -1).contiguous(), dtype=tt.float32))
                d["dw_prepared"] = None
            self.blocks.append(d)
        self.w = {k: self._up(v, self.wdtype if k.endswith("_w") else tt.float32) for k, v in host.items()}
        cos, sin = rope_tables(model)
        self.cos, self.sin = self._up(cos, self.adtype), self._up(sin, self.adtype)

    def _up(self, t: torch.Tensor, dtype):
        tt = self.ttnn
        return tt.from_torch(t.contiguous(), dtype=dtype, layout=tt.TILE_LAYOUT, device=self.device,
                             memory_config=tt.DRAM_MEMORY_CONFIG)

    # ---- host side -------------------------------------------------------------------------------------------------
    def host_input(self, name: str, t: torch.Tensor):
        tt = self.ttnn
        dtype = tt.float32 if name in ("mel", "key") else self.adtype
        return tt.from_torch(t.contiguous(), dtype=dtype, layout=tt.TILE_LAYOUT)

    def upload(self, inp: dict) -> dict:
        tt = self.ttnn
        dtype = {"mel": tt.float32, "key": tt.float32, "valid": self.adtype}
        return {k: self._up(v, dtype[k]) for k, v in inp.items()}

    def read(self, t, n: int) -> torch.Tensor:
        """The n real frames of a (1, FRAMES, width) device tensor, fp32 on the host."""
        return self.ttnn.to_torch(t).float().reshape(FRAMES, -1)[:n].clone()

    # ---- device ops ------------------------------------------------------------------------------------------------
    def _cast(self, x, dtype):
        return x if x.dtype == dtype else self.ttnn.typecast(x, dtype)

    def _linear(self, x, w, bias=None, activation=None, dtype=None):
        tt = self.ttnn
        return tt.linear(x, w, bias=bias, activation=activation, compute_kernel_config=self.cc,
                         memory_config=tt.DRAM_MEMORY_CONFIG, dtype=dtype or self.adtype)

    def _ln(self, x, w):
        tt = self.ttnn
        return self._cast(tt.layer_norm(x, weight=w, epsilon=1e-6, compute_kernel_config=self.cc,
                                        memory_config=tt.DRAM_MEMORY_CONFIG), self.adtype)

    def _strided_conv(self, x, w, b, out_len: int):
        """Conv1d(kernel 5, stride 2, no padding) of x (1, L, C) as one matmul over the 5 strided row slices."""
        tt = self.ttnn
        c = x.shape[-1]
        r = tt.to_layout(x, tt.ROW_MAJOR_LAYOUT)
        parts = [tt.slice(r, [0, k, 0], [1, k + SUB_STRIDE * (out_len - 1) + 1, c], [1, SUB_STRIDE, 1])
                 for k in range(SUB_K)]
        cat = tt.to_layout(tt.concat(parts, dim=-1), tt.TILE_LAYOUT)
        return self._linear(cat, w, b, activation="relu")

    def _subsample(self, mel):
        w = self.w
        n0 = (MEL_FRAMES - SUB_K) // SUB_STRIDE + 1
        x = self._linear(self._cast(mel, self.adtype), w["dense0_w"], w["dense0_b"], activation="relu")
        x = self._strided_conv(x, w["conv0_w"], w["conv0_b"], n0)
        x = self._strided_conv(x, w["conv1_w"], w["conv1_b"], FRAMES)
        return self._linear(x, w["dense1_w"], w["dense1_b"], dtype=self.ttnn.float32)

    def _ffn(self, x, w1, w2):
        return self._linear(self._linear(x, w1, activation="silu"), w2)

    def _rotate(self, x):
        """RoPE on (1, heads, FRAMES, 64): x cos + rotate_half(x) sin."""
        tt = self.ttnn
        half = HEAD_DIM // 2
        a = tt.slice(x, [0, 0, 0, 0], [1, HEADS, FRAMES, half])
        b = tt.slice(x, [0, 0, 0, half], [1, HEADS, FRAMES, HEAD_DIM])
        rot = tt.concat([tt.neg(b), a], dim=-1)
        y = tt.add(tt.multiply(x, self.cos, dtype=tt.float32), tt.multiply(rot, self.sin, dtype=tt.float32))
        return self._cast(y, self.adtype)

    def _attention(self, x, blk, key):
        tt = self.ttnn
        qkv = self._linear(x, blk["qkv_w"])
        heads = []
        for i in range(3):
            part = tt.slice(qkv, [0, 0, i * DIM], [1, FRAMES, (i + 1) * DIM])
            heads.append(tt.permute(tt.reshape(part, (1, FRAMES, HEADS, HEAD_DIM)), (0, 2, 1, 3)))
        q, k, v = heads
        q, k = self._rotate(q), self._rotate(k)
        scale = HEAD_DIM ** -0.5
        if self.profile.attention == "sdpa":
            ctx = tt.transformer.scaled_dot_product_attention(
                q, k, v, attn_mask=tt.repeat(self._cast(key, tt.bfloat16), (1, 1, FRAMES, 1)), is_causal=False, scale=scale,
                compute_kernel_config=self.cc)
        else:
            qs = self._cast(tt.multiply(q, scale, dtype=tt.float32), self.adtype)
            s = tt.matmul(qs, tt.permute(k, (0, 1, 3, 2)), compute_kernel_config=self.cc, dtype=tt.float32)
            s = tt.softmax(tt.add(s, key), dim=-1, numeric_stable=True, compute_kernel_config=self.cc)
            ctx = tt.matmul(self._cast(s, self.adtype), v, compute_kernel_config=self.cc, dtype=self.adtype)
        ctx = tt.reshape(tt.permute(ctx, (0, 2, 1, 3)), (1, FRAMES, DIM))
        return self._linear(self._cast(ctx, self.adtype), blk["o_w"])

    def _depthwise(self, g, blk):
        tt = self.ttnn
        if self.profile.depthwise == "shift":
            r = tt.to_layout(g, tt.ROW_MAJOR_LAYOUT)
            padded = tt.pad(r, [(0, 0), (PAD_LEFT, PAD_RIGHT), (0, 0)], value=0.0)
            acc = blk["dw_b"]
            for k in range(KERNEL):
                s = tt.to_layout(tt.slice(padded, [0, k, 0], [1, k + FRAMES, DIM]), tt.TILE_LAYOUT)
                acc = tt.add(acc, tt.multiply(s, blk["dw"][k], dtype=tt.float32), dtype=tt.float32)
            return self._cast(acc, self.adtype)
        x = tt.reshape(g, (1, 1, FRAMES, DIM))
        w, b = blk["dw_prepared"] or blk["dw_host"]
        out, _, (w, b) = tt.conv1d(
            input_tensor=x, weight_tensor=w, bias_tensor=b, device=self.device, in_channels=DIM, out_channels=DIM,
            batch_size=1, input_length=FRAMES, kernel_size=KERNEL, stride=1, padding=(PAD_LEFT, PAD_RIGHT),
            groups=DIM, conv_config=tt.Conv1dConfig(weights_dtype=self.dwdtype), compute_config=self.cc, dtype=self.adtype,
            return_output_dim=True, return_weights_and_bias=True, memory_config=tt.DRAM_MEMORY_CONFIG)
        blk["dw_prepared"] = (w, b)  # device-resident after the first (eager) call: no host write inside a trace
        out = tt.to_layout(out, tt.TILE_LAYOUT) if out.layout != tt.TILE_LAYOUT else out
        return tt.reshape(out, (1, FRAMES, DIM))

    def _conv_module(self, x, blk, valid):
        tt = self.ttnn
        g = self._linear(x, blk["pw1_w"])
        a = tt.slice(g, [0, 0, 0], [1, FRAMES, DIM])
        b = tt.slice(g, [0, 0, DIM], [1, FRAMES, 2 * DIM])
        g = tt.multiply(tt.multiply(a, tt.sigmoid(b)), valid, dtype=self.adtype)
        d = tt.silu(self._depthwise(g, blk))
        return self._linear(self._cast(d, self.adtype), blk["pw2_w"])

    def _block(self, x, blk, valid, key):
        tt = self.ttnn
        add = lambda keep, x, y: tt.add(tt.multiply(x, keep), y, dtype=tt.float32)  # noqa: E731
        x = add(blk["keep"], x, self._ffn(self._ln(x, blk["ln_ff1"]), blk["ff1_w1"], blk["ff1_w2"]))
        x = tt.add(x, self._attention(self._ln(x, blk["ln_att"]), blk, key), dtype=tt.float32)
        x = add(blk["conv_keep"], x, self._conv_module(self._ln(x, blk["ln_conv"]), blk, valid))
        x = add(blk["keep"], x, self._ffn(self._ln(x, blk["ln_ff2"]), blk["ff2_w1"], blk["ff2_w2"]))
        return tt.layer_norm(x, weight=blk["ln_out"], epsilon=1e-6, compute_kernel_config=self.cc,
                             memory_config=tt.DRAM_MEMORY_CONFIG)

    def encode_device(self, inp: dict, keep: tuple[int, ...] = (), argmax: bool = False) -> dict:
        """Device inputs -> {"sub", "h<i>" for i in keep (1-based), "enc", "logits"} on the device, or {"ids"} alone
        with `argmax` (the speed path). The traced graph."""
        tt = self.ttnn
        x = self._subsample(inp["mel"])
        out = {"sub": x}
        for i, blk in enumerate(self.blocks, start=1):
            x = self._block(x, blk, inp["valid"], inp["key"])
            if i in keep:
                out[f"h{i}"] = x
        x = tt.layer_norm(x, weight=self.w["out_norm"], epsilon=1e-6, compute_kernel_config=self.cc,
                          memory_config=tt.DRAM_MEMORY_CONFIG)
        out["enc"] = x
        out["logits"] = self._linear(self._cast(x, self.adtype), self.w["head_w"], self.w["head_b"], dtype=tt.float32)
        if argmax:
            return {"ids": tt.argmax(tt.to_layout(out["logits"], tt.ROW_MAJOR_LAYOUT), dim=-1)}
        return out

    def encode(self, wave, keep: tuple[int, ...] = ()) -> dict:
        """Eager forward of one chunk of audio -> {output: (real frames, width)} fp32."""
        inp, n = chunk_inputs(wave)
        dev = self.encode_device(self.upload(inp), keep)
        return {k: self.read(v, n) for k, v in dev.items()}
