"""The host side of the device port, without ttnn: the folded tensors compute what the reference modules compute."""

import pytest
import torch
import torch.nn.functional as F

from tt_medasr import features
from tt_medasr.reference import MedAsrCtc
from tt_medasr.tt import model as tm


def _model():
    torch.manual_seed(0)
    m = MedAsrCtc()
    for n, b in m.named_buffers():
        if n.endswith("running_var"):
            b.uniform_(0.5, 2.0)
        elif n.endswith("running_mean"):
            b.normal_()
    return m


def test_strided_conv_as_one_matmul_and_folded_batchnorm():
    m = _model()
    host = tm.host_tensors(m)
    s = m.encoder.subsampler
    x = torch.randn(1, 41, 512)
    out_len = (41 - tm.SUB_K) // tm.SUB_STRIDE + 1
    cat = torch.cat([x[:, k: k + tm.SUB_STRIDE * (out_len - 1) + 1: tm.SUB_STRIDE] for k in range(tm.SUB_K)], dim=-1)
    want = s.conv_0(x.transpose(1, 2)).transpose(1, 2)
    torch.testing.assert_close(cat @ host["conv0_w"] + host["conv0_b"], want)

    conv = m.encoder.layers[0].conv
    g = torch.randn(1, 512, 512)
    with torch.no_grad():
        want = conv.norm(conv.depthwise_conv(g.transpose(1, 2)))
    b = host["blocks"][0]
    got = F.conv1d(F.pad(g.transpose(1, 2), (tm.PAD_LEFT, tm.PAD_RIGHT)), b["dw_w"], b["dw_b"].reshape(-1),
                   groups=tm.DIM)
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)


def test_chunk_inputs_pad_to_one_shape():
    inp, n = tm.chunk_inputs(torch.zeros(320000))
    assert n == 497 and inp["mel"].shape == (1, tm.MEL_FRAMES, 128)
    assert int(inp["valid"].sum()) == n and int((inp["key"] == 0).sum()) == n
    assert features.encoder_frames(tm.MEL_FRAMES) == tm.FRAMES


def test_chunk_too_short_for_one_encoder_frame_is_refused():
    for samples in (400, 400 + 160 * 7):
        with pytest.raises(ValueError, match="too short"):
            tm.chunk_inputs(torch.zeros(samples))
    assert tm.chunk_inputs(torch.zeros(400 + 160 * 12))[1] == 1
