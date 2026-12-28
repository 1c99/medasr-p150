"""The mirror (tt_medasr.reference) against transformers' LasrForCTC with random weights: same parameter names and
count, bit-equal outputs in fp32 and bfloat16, and padding with a frame mask leaves the real frames unchanged."""

import pytest
import torch

transformers = pytest.importorskip("transformers")

from tt_medasr import config, features, reference

KEEP = (4, 8, 12)


def _pair(layers=17, seed=0, dtype=torch.float32):
    torch.manual_seed(seed)
    enc = transformers.LasrEncoderConfig(num_hidden_layers=layers)
    up = transformers.LasrForCTC(transformers.LasrCTCConfig(encoder_config=enc)).eval()
    # post_init leaves BatchNorm's running statistics at 0 and 1: move them so the test sees them used
    g = torch.Generator().manual_seed(seed + 1)
    for name, buf in up.named_buffers():
        if name.endswith("running_mean"):
            buf.copy_(0.1 * torch.randn(buf.shape, generator=g))
        elif name.endswith("running_var"):
            buf.copy_(0.5 + torch.rand(buf.shape, generator=g))
    mine = reference.MedAsrCtc({**config.ENCODER, "num_hidden_layers": layers})
    mine.load_state_dict(up.state_dict(), strict=True)
    return up.to(dtype), mine.to(dtype)


def _upstream(up, feats, mask=None):
    taps = {}

    def keep(name):
        def hook(_m, _i, out):
            taps[name] = out[0] if isinstance(out, tuple) else out
        return hook

    hooks = [up.encoder.subsampler.register_forward_hook(keep("sub")),
             up.encoder.out_norm.register_forward_hook(keep("enc"))]
    hooks += [up.encoder.layers[i - 1].register_forward_hook(keep(f"h{i}")) for i in KEEP if i <= len(up.encoder.layers)]
    with torch.no_grad():
        taps["logits"] = up(input_features=feats, attention_mask=mask).logits
    for h in hooks:
        h.remove()
    return taps


def _feats(frames, seed, batch=1):
    g = torch.Generator().manual_seed(seed)
    return 2 * torch.randn(batch, frames, 128, generator=g) - 4


def test_parameter_names_and_public_count():
    up = transformers.LasrForCTC(transformers.LasrCTCConfig())
    with torch.device("meta"):
        mine = reference.MedAsrCtc()
    a = {k: tuple(v.shape) for k, v in up.state_dict().items()}
    b = {k: tuple(v.shape) for k, v in mine.state_dict().items()}
    assert a == b
    n = sum(v.numel() for v in mine.state_dict().values() if v.is_floating_point())
    assert n == config.PARAMETERS_PUBLIC


@pytest.mark.parametrize("key", sorted(config.ENCODER))
def test_config_equals_transformers_defaults(key):
    got = getattr(transformers.LasrEncoderConfig(), key)
    assert (list(got) if isinstance(got, (list, tuple)) else got) == config.ENCODER[key]


def test_other_defaults():
    c = transformers.LasrCTCConfig()
    assert (c.vocab_size, c.pad_token_id) == (config.VOCAB_SIZE, config.BLANK_ID)
    with torch.device("meta"):
        m = transformers.LasrForCTC(c)
    assert m.config.encoder_config.rope_parameters["rope_theta"] == config.ROPE_THETA


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_bit_equal_all_17_blocks(dtype):
    up, mine = _pair(dtype=dtype)
    feats = _feats(498, 3).to(dtype)  # 5 s of audio
    want = _upstream(up, feats)
    got = mine.encode(feats, keep=KEEP)
    assert got["enc"].shape == (1, features.encoder_frames(498), 512)
    for name, w in want.items():
        assert got[name].dtype == dtype and torch.equal(got[name], w), name


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_bit_equal_padded_batch(dtype):
    up, mine = _pair(layers=2, dtype=dtype)
    feats = _feats(498, 5, batch=2).to(dtype)
    mask = torch.ones(2, 498, dtype=torch.bool)
    mask[1, 301:] = False
    want = _upstream(up, feats, mask)
    got = mine.encode(feats, mask, keep=KEEP)
    assert got["valid"].sum(-1).tolist() == [features.encoder_frames(498), features.encoder_frames(301)]
    for name, w in want.items():
        assert torch.equal(got[name], w), name


def test_padding_keeps_the_real_frames():
    """The device port will pad every chunk to one length and mask: real frames must not depend on the padding."""
    _, mine = _pair(layers=3)
    short = _feats(701, 7)
    full = features.padded_mel_frames(512)
    assert features.encoder_frames(full) == 512 and features.encoder_frames(full - 1) == 511
    padded = torch.cat([short, torch.zeros(1, full - 701, 128)], dim=1)
    mask = torch.zeros(1, full, dtype=torch.bool)
    mask[:, :701] = True
    a = mine.encode(short, keep=(3,))
    b = mine.encode(padded, mask, keep=(3,))
    n = features.encoder_frames(701)
    assert b["enc"].shape[1] == 512 and int(b["valid"].sum()) == n
    for name in ("sub", "h3", "enc", "logits"):
        x, y = a[name][0], b[name][0, :n]
        assert float((x - y).abs().max()) <= 1e-4 * float(x.abs().max()), name
