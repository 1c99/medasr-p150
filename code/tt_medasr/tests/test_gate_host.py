"""The gate constants equal the pre-registration (docs/GATES.md section 8 and docs/GATES_INPUTS.md); the row logic
on synthetic outputs."""

import hashlib
import json
import re
import wave
from pathlib import Path

import pytest
import torch

from tt_medasr import chunking, features, gate, samples
from tt_medasr._vendor.tt_med_common import gates_v2, refmanifest

ROOT = Path(__file__).resolve().parents[3]


def _consts():
    block = re.search(r"## 8\..*?```json\n(.*?)```", (ROOT / "docs/GATES.md").read_text(), re.S).group(1)
    return json.loads(block)


def _inputs():
    out = {}
    for line in (ROOT / "docs/GATES_INPUTS.md").read_text().splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells[0] in ("dev", "gate"):
            out[cells[1]] = dict(split=cells[0], voice=cells[2], noise=cells[3], samples=int(cells[4]),
                                 chunks=int(cells[6]), sha256=cells[7])
    return out


def test_constants_match_gates_md():
    c = _consts()
    assert c["K"] == gate.K == 1.5
    assert c["floors"] == {k: gates_v2.FLOORS[k] for k in ("similarity", "relative_error", "agreement")}
    assert c["rows"] == list(gate.ROWS) and c["keep_blocks"] == list(gate.KEEP)
    assert c["gate_items"] == gate.items() and c["dev_items"] == [i.id for i in samples.DEV_ITEMS]
    assert c["noisy_gate_items"] == [i.id for i in samples.GATE_ITEMS if i.noisy] and c["snr_db"] == samples.SNR_DB
    assert (c["chunk_s"], c["stride_s"]) == (chunking.CHUNK_S, chunking.STRIDE_S)
    assert [gates_v2.metric_type(r) for r in gate.ROWS] == ["similarity", "relative_error"] * 6 + ["agreement"] * 2
    texts = "\n".join(f"{i.id}|{i.voice}|{int(i.noisy)}|{i.text}" for i in samples.DEV_ITEMS + samples.GATE_ITEMS)
    assert c["texts_sha256"] == hashlib.sha256(texts.encode()).hexdigest()


def test_inputs_file_matches_the_items():
    inputs = _inputs()
    assert sorted(inputs) == sorted(i.id for i in samples.DEV_ITEMS + samples.GATE_ITEMS)
    for split, group in (("dev", samples.DEV_ITEMS), ("gate", samples.GATE_ITEMS)):
        for i in group:
            row = inputs[i.id]
            assert (row["split"], row["voice"], row["noise"] != "none") == (split, i.voice, i.noisy)
            assert row["chunks"] == len(chunking.chunks(row["samples"])) and len(row["sha256"]) == 64
    assert not {i.text for i in samples.DEV_ITEMS} & {i.text for i in samples.GATE_ITEMS}
    assert len(gate.expected({i: inputs[i]["samples"] for i in gate.items()})) == _consts()["gate_chunks"]


def test_audio_files_match_their_hashes():
    folder = ROOT / "eval/cache"
    if not (folder / "gate_audio").is_dir():
        pytest.skip("the generated audio is not on this machine")
    for name, row in _inputs().items():
        path = folder / f"{row['split']}_audio" / f"{name}.wav"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"], name


def test_registry_is_the_committed_file():
    got = gate.registered_inputs()
    assert sorted(got) == gate.items() and all(len(h) == 64 for _, h in got.values())


N = 160000  # stand-in recordings of 10 s: one chunk, 247 frames
CANONICAL = {"label": "wavefive-r7-9700x", "torch": "2.11.0+cpu", "aten_cpu_capability": "AVX2", "torch_threads": 8,
             "env": dict(refmanifest.CANONICAL_ENV)}


@pytest.fixture
def audio(tmp_path, monkeypatch):
    """Silent stand-in recordings and a registry for them (the real registry is checked above)."""
    folder = tmp_path / "audio"
    folder.mkdir()
    rows = []
    for item in gate.items():
        with wave.open(str(folder / f"{item}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(bytes(2 * N))
        digest = refmanifest.file_sha256(folder / f"{item}.wav")
        rows.append(f"| gate | {item} | v | none | {N} | 10.00 | 1 | {digest} |")
    (tmp_path / "GATES_INPUTS.md").write_text("\n".join(rows) + "\n")
    monkeypatch.setattr(gate, "INPUTS_FILE", tmp_path / "GATES_INPUTS.md")
    monkeypatch.setattr(gate, "load_decoder", lambda _: _decode)  # the real one is tested below
    return folder


def _lengths():
    return {i: N for i in gate.items()}


def _run(noise, seed):
    base, g = torch.Generator().manual_seed(0), torch.Generator().manual_seed(seed)
    return {key: {o: torch.randn(t, gate.WIDTH[o], generator=base)
                  + noise * torch.randn(t, gate.WIDTH[o], generator=g) for o in gate.OUTPUTS}
            for key, t in gate.expected(_lengths()).items()}


def _manifest(root, fp32, bf16, host=CANONICAL):
    root.mkdir(exist_ok=True)
    audio = root.parent / "audio"
    entries = gate.write_reference(root, fp32, audio, "fp32") + gate.write_reference(root, bf16, audio, "bf16")
    return refmanifest.build("medasr-p150", "test", entries, host=host)


def _decode(ids):
    return "heard " + " ".join(str(i) for i in ids)


def _verdicts(results):
    return {r.key: r.verdict for r in results}


def test_rows_pass_and_fail(tmp_path, audio):
    assert features.encoder_frames(features.mel_frames(N)) == 247
    doc = _manifest(tmp_path / "refs", _run(0.0, 1), _run(0.01, 2))
    good = gate.score(tmp_path / "refs", doc, _run(0.008, 3), audio, "release")
    assert [r.key for r in good] == list(gate.ROWS) and gate.verdict(good) == gates_v2.PASS
    bad = gate.score(tmp_path / "refs", doc, _run(0.05, 4), audio, "release")
    assert gate.verdict(bad) == gates_v2.FAIL and set(_verdicts(bad).values()) == {gates_v2.FAIL}


def test_transcripts_come_from_the_logits(tmp_path, audio):
    """A device whose logits differ cannot pass the words row: there is no text to hand in."""
    fp32 = _run(0.0, 1)
    doc = _manifest(tmp_path / "refs", fp32, _run(0.0001, 2))
    dev = _run(0.0001, 3)
    row = dev[("g01", 0)]["logits"]
    best = fp32[("g01", 0)]["logits"].argmax(-1)
    for t in range(5, 105, 2):  # 50 frames say another id: more than one word in a thousand
        row[t] = 0.0
        row[t, (int(best[t]) + 7) % gate.WIDTH["logits"]] = 50.0
    got = _verdicts(gate.score(tmp_path / "refs", doc, dev, audio, "release"))
    assert got["words_agreement"] == gates_v2.FAIL


def test_missing_device_output_fails_and_bad_input_raises(tmp_path, audio):
    fp32, low = _run(0.0, 1), _run(0.01, 2)
    doc = _manifest(tmp_path / "refs", fp32, low)
    dev = _run(0.0, 3)
    del dev[("g05", 0)]["logits"]
    got = gate.score(tmp_path / "refs", doc, dev, audio, "release")
    assert {k for k, v in _verdicts(got).items() if v == gates_v2.FAIL} == {
        "logits_pcc", "logits_nrmse", "frames_agreement", "words_agreement"}
    with pytest.raises(ValueError):
        gate.verdict(got[:-1])
    del low[("g16", 0)]
    with pytest.raises(ValueError):
        gate.write_reference(tmp_path / "refs", low, audio, "bf16")
    with pytest.raises(ValueError):
        gate.expected({"g01": N})
    (audio / "g02.wav").write_bytes((audio / "g02.wav").read_bytes() + b"x")
    with pytest.raises(ValueError):
        gate.score(tmp_path / "refs", doc, dev, audio, "release")


def test_untrusted_references_are_inconclusive(tmp_path, audio):
    fp32, low, dev = _run(0.0, 1), _run(0.01, 2), _run(0.008, 3)
    off = _manifest(tmp_path / "off", fp32, low, host={**CANONICAL, "aten_cpu_capability": "AVX512"})
    got = gate.score(tmp_path / "off", off, dev, audio, "release")
    assert set(_verdicts(got).values()) == {gates_v2.INCONCLUSIVE} and gate.verdict(got) == gates_v2.INCONCLUSIVE

    doc = _manifest(tmp_path / "refs", fp32, low)
    torch.save(torch.zeros(3), tmp_path / "refs" / "ref_bf16_enc.pt")  # changed after the manifest
    got = _verdicts(gate.score(tmp_path / "refs", doc, dev, audio, "release"))
    assert {k for k, v in got.items() if v == gates_v2.INCONCLUSIVE} == {"enc_pcc", "enc_nrmse"}
    del dev[("g01", 0)]["enc"]  # and a missing device output is still FAIL
    got = _verdicts(gate.score(tmp_path / "refs", doc, dev, audio, "release"))
    assert got["enc_pcc"] == got["enc_nrmse"] == gates_v2.FAIL


def test_equal_bf16_and_fp32_is_no_data(tmp_path, audio):
    doc = _manifest(tmp_path / "refs", _run(0.0, 1), _run(0.0, 1))
    got = gate.score(tmp_path / "refs", doc, _run(0.0, 1), audio, "release")
    assert set(_verdicts(got).values()) == {gates_v2.NO_DATA}


def test_load_audio_checks_the_file(audio):
    got = gate.load_audio(audio, "g03")
    assert got.dtype.name == "float32" and got.shape == (N,) and not got.any()
    (audio / "g03.wav").write_bytes(b"RIFF")
    with pytest.raises(ValueError):
        gate.load_audio(audio, "g03")


def test_decoder_refuses_other_tokenizer_files(tmp_path):
    with pytest.raises(ValueError):
        gate.load_decoder(tmp_path)  # nothing there
    lock = json.loads((ROOT / "upstream.lock.json").read_text())["release"]["files"]
    for name in gate.TOKENIZER_FILES:  # right sizes, wrong bytes
        (tmp_path / name).write_bytes(b" " * lock[name]["bytes"])
    with pytest.raises(ValueError):
        gate.load_decoder(tmp_path)


def test_no_reference_words_is_inconclusive(tmp_path, audio, monkeypatch):
    monkeypatch.setattr(gate, "load_decoder", lambda _: lambda ids: "")
    doc = _manifest(tmp_path / "refs", _run(0.0, 1), _run(0.01, 2))
    got = _verdicts(gate.score(tmp_path / "refs", doc, _run(0.008, 3), audio, "release"))
    assert got["words_agreement"] == gates_v2.INCONCLUSIVE and got["frames_agreement"] != gates_v2.INCONCLUSIVE


def test_reference_is_read_from_the_manifest_path(tmp_path, audio):
    fp32, low = _run(0.0, 1), _run(0.01, 2)
    doc = _manifest(tmp_path / "refs", fp32, low)
    for e in doc["entries"]:
        (tmp_path / "refs" / e["path"]).rename(tmp_path / "refs" / f"moved_{e['path']}")
        e["path"] = f"moved_{e['path']}"
    assert gate.verdict(gate.score(tmp_path / "refs", doc, _run(0.008, 3), audio, "release")) == gates_v2.PASS


def test_decoder_loads_a_checked_release_folder(tmp_path, monkeypatch):
    """The success path, on a saved built-in LasrTokenizer and a lock written for its files."""
    transformers = pytest.importorskip("transformers")
    tok = transformers.LasrTokenizer()
    folder = tmp_path / "release"
    tok.save_pretrained(folder)
    for name, stand_in in (("added_tokens.json", "{}"), ("spiece.model", "")):
        if not (folder / name).is_file():
            (folder / name).write_text(stand_in)
    files = {n: {"bytes": (folder / n).stat().st_size,
                 "sha256": hashlib.sha256((folder / n).read_bytes()).hexdigest()} for n in gate.TOKENIZER_FILES}
    (tmp_path / "lock.json").write_text(json.dumps({"release": {"files": files}}))
    monkeypatch.setattr(gate, "LOCK_FILE", tmp_path / "lock.json")
    ids = [3, 3, tok.pad_token_id, 3, 4, 4, tok.eos_token_id]
    assert gate.load_decoder(folder)(ids) == tok.decode(ids, skip_special_tokens=False) != ""
