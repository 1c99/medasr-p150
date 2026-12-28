"""A plain torch mirror of the inference path of transformers 5.12.1 `LasrForCTC` (Apache-2.0), with the same
parameter names, so the release's safetensors load with `strict=True`. It is the module the device port is written
against: every step is visible and the intermediate outputs can be kept. tests/test_reference_host.py compares it
with transformers bit for bit (fp32 and bfloat16, random weights). The gate's CPU references come from the upstream
classes, not from this file (docs/GATES_RS.md section 3).

This file is a modified re-implementation of transformers code (models/lasr/modeling_lasr.py, Apache-2.0,
Copyright 2025 The HuggingFace Inc. team and Google LLC). See NOTICE."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .config import ENCODER, ROPE_THETA, VOCAB_SIZE


class Subsampling(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, k, s = c["hidden_size"], c["subsampling_conv_kernel_size"], c["subsampling_conv_stride"]
        self.dense_0 = nn.Linear(c["num_mel_bins"], d)
        self.conv_0 = nn.Conv1d(d, d, k, s)
        self.conv_1 = nn.Conv1d(d, c["subsampling_conv_channels"], k, s)
        self.dense_1 = nn.Linear(c["subsampling_conv_channels"], d)

    def forward(self, x):  # (B, mel frames, 128) -> (B, T, 512)
        x = F.relu(self.dense_0(x)).transpose(1, 2)
        x = F.relu(self.conv_0(x))
        x = F.relu(self.conv_1(x))
        return self.dense_1(x.transpose(1, 2))


class Rotary(nn.Module):
    def __init__(self, c):
        super().__init__()
        dim = c["hidden_size"] // c["num_attention_heads"]
        inv = 1.0 / (ROPE_THETA ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))
        self.register_buffer("inv_freq", inv, persistent=False)

    def forward(self, x):  # cos, sin of (1, T, head_dim) in x's dtype, computed in float32
        pos = torch.arange(x.shape[1], device=x.device)[None, None, :].float()
        freqs = (self.inv_freq[None, :, None].float() @ pos).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


def rotate_half(x):
    a, b = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-b, a), dim=-1)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c["hidden_size"]
        self.head_dim = d // c["num_attention_heads"]
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x, cos, sin, mask):
        shape = (*x.shape[:-1], -1, self.head_dim)
        q = self.q_proj(x).view(shape).transpose(1, 2)
        k = self.k_proj(x).view(shape).transpose(1, 2)
        v = self.v_proj(x).view(shape).transpose(1, 2)
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.head_dim**-0.5)
        return self.o_proj(out.transpose(1, 2).reshape(x.shape))


class Convolution(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c["hidden_size"]
        self.pointwise_conv1 = nn.Conv1d(d, 2 * d, 1, bias=False)
        self.depthwise_conv = nn.Conv1d(d, d, c["conv_kernel_size"], padding="same", groups=d, bias=False)
        self.norm = nn.BatchNorm1d(d)
        self.pointwise_conv2 = nn.Conv1d(d, d, 1, bias=False)

    def forward(self, x, valid):  # valid: (B, T) bool or None
        x = F.glu(self.pointwise_conv1(x.transpose(1, 2)), dim=1)
        if valid is not None:
            x = x.masked_fill(~valid[:, None, :], 0.0)
        x = F.silu(self.norm(self.depthwise_conv(x)))
        return self.pointwise_conv2(x).transpose(1, 2)


class FeedForward(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.linear1 = nn.Linear(c["hidden_size"], c["intermediate_size"], bias=False)
        self.linear2 = nn.Linear(c["intermediate_size"], c["hidden_size"], bias=False)

    def forward(self, x):
        return self.linear2(F.silu(self.linear1(x)))


class Block(nn.Module):
    """FFN, self-attention, convolution, FFN, LayerNorm; the residual weights are the release's (1.5 and 0.5
    around the FFNs, 2.0 and 1.0 around the convolution), not the 1 and 0.5 of the Conformer paper."""

    def __init__(self, c):
        super().__init__()
        d, eps = c["hidden_size"], c["layer_norm_eps"]
        self.feed_forward1 = FeedForward(c)
        self.self_attn = Attention(c)
        self.conv = Convolution(c)
        self.feed_forward2 = FeedForward(c)
        for name in ("norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2", "norm_out"):
            setattr(self, name, nn.LayerNorm(d, eps, bias=False))
        self.ff_w = c["feed_forward_residual_weights"]
        self.conv_w = c["conv_residual_weights"]

    def forward(self, x, cos, sin, mask, valid):
        x = self.ff_w[0] * x + self.ff_w[1] * self.feed_forward1(self.norm_feed_forward1(x))
        x = x + self.self_attn(self.norm_self_att(x), cos, sin, mask)
        x = self.conv_w[0] * x + self.conv_w[1] * self.conv(self.norm_conv(x), valid)
        x = self.ff_w[0] * x + self.ff_w[1] * self.feed_forward2(self.norm_feed_forward2(x))
        return self.norm_out(x)


class Encoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.subsampler = Subsampling(c)
        self.rotary_emb = Rotary(c)
        self.layers = nn.ModuleList([Block(c) for _ in range(c["num_hidden_layers"])])
        self.out_norm = nn.LayerNorm(c["hidden_size"], c["layer_norm_eps"], bias=False)


class MedAsrCtc(nn.Module):
    def __init__(self, config: dict = ENCODER, vocab_size: int = VOCAB_SIZE):
        super().__init__()
        self.encoder = Encoder(config)
        self.ctc_head = nn.Conv1d(config["hidden_size"], vocab_size, 1)
        self.eval()

    @torch.no_grad()
    def encode(self, features: torch.Tensor, frame_mask: torch.Tensor | None = None, keep=()) -> dict:
        """features (B, mel frames, 128) in the module's dtype; frame_mask (B, mel frames) bool, True for real
        frames. Returns {"sub", "h<i>" for i in keep (1-based block number), "enc", "logits"} and, with a mask,
        "valid" (B, T) bool. Frames of a padded batch beyond "valid" are not defined."""
        e = self.encoder
        x = e.subsampler(features)
        cos, sin = e.rotary_emb(x)
        out = {"sub": x}
        mask = valid = None
        if frame_mask is not None:
            n = frame_mask.sum(-1)
            for _ in range(2):  # the two stride-2, kernel-5 convolutions
                n = (n - 5) // 2 + 1
            valid = torch.arange(x.shape[1], device=x.device) < n[:, None]
            out["valid"] = valid
            if valid.all():
                valid = None  # as transformers with no padding: no attention mask, no fill
            else:
                mask = valid[:, None, None, :].expand(-1, 1, x.shape[1], -1)
        for i, layer in enumerate(e.layers, start=1):
            x = layer(x, cos, sin, mask, valid)
            if i in keep:
                out[f"h{i}"] = x
        x = e.out_norm(x)
        out["enc"] = x
        out["logits"] = self.ctc_head(x.transpose(1, 2)).transpose(1, 2)
        return out


def load_release(path) -> MedAsrCtc:
    """The mirror with the weights of a release folder (gated: the user accepts Google's terms and downloads it)."""
    from pathlib import Path

    from safetensors.torch import load_file

    from .config import check_release

    bad = check_release(path)
    if bad:
        raise ValueError("release settings differ from this port's: " + "; ".join(bad))
    model = MedAsrCtc()
    model.load_state_dict(load_file(str(Path(path) / "model.safetensors")), strict=True)
    return model.eval()
