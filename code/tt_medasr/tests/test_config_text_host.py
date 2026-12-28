"""The release check on written config files, and the transcript helpers."""

import json

import pytest

from tt_medasr import config, text


def _release(tmp_path, encoder=None, pre=None, **top):
    cfg = {"model_type": "lasr_ctc", "vocab_size": 512, "pad_token_id": 0,
           "encoder_config": {**config.ENCODER, **(encoder or {})}, **top}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    (tmp_path / "preprocessor_config.json").write_text(json.dumps({**config.FEATURES, **(pre or {})}))
    return tmp_path


def test_release_check_accepts_the_built_settings(tmp_path):
    assert config.check_release(_release(tmp_path)) == []


@pytest.mark.parametrize("kw", [{"encoder": {"num_attention_heads": 4}},
                                {"encoder": {"conv_residual_weights": [1.0, 1.0]}},
                                {"encoder": {"rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"}}},
                                {"pre": {"hop_length": 320}}, {"vocab_size": 600}])
def test_release_check_reports_a_difference(tmp_path, kw):
    assert len(config.check_release(_release(tmp_path, **kw))) == 1


def test_wer_rule():
    assert text.words("[FINDINGS] No free air {period}</s>") == ["findings", "no", "free", "air", "period"]
    assert text.edits("a b c".split(), "a x c d".split()) == 2
    assert text.wer(["a b c d", "e f"], ["a b c d", "e"]) == pytest.approx(1 / 6)
    with pytest.raises(ValueError):
        text.wer([""], ["a"])


def test_clean_markup():
    assert text.clean("[IMPRESSION] {colon} Acute PE {period}</s>") == "IMPRESSION: Acute PE."
