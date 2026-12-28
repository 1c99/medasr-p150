"""The real-speech gate on made-up files: the constants of docs/GATES_RS.md section 10, the loader, the per-item
files, the manifest, the rows and their order of precedence (section 5), the stop and fault rules (section 9), and
the score and word error steps (section 6)."""

import json
import re
from decimal import Decimal
from pathlib import Path

import pytest
import torch

from tt_medasr import chunking, gate_rs, rs_select
from tt_medasr._vendor.tt_med_common import gates_v2, refmanifest
from tt_medasr.rs_select import Stop
from tt_medasr.tt.profiles import DEFAULT_PROFILE

from .rs_fixtures import (
    CANONICAL,
    ROOT,
    attempt,
    made_outputs,
    record_inputs,
    small_corpus,
    word_decoder,
    write_references,
    write_run,
)

import rs_common  # noqa: I001  (dev/, on the path through rs_fixtures)
import rs_score
import rs_wer


def test_constants_match_section_10():
    body = (ROOT / "docs/GATES_RS.md").read_text()
    c = json.loads(re.search(r"## 10\..*?```json\n(.*?)```", body, re.S).group(1))
    assert c["K"] == gate_rs.K == 1.5
    assert c["floors"] == {k: gates_v2.FLOORS[k] for k in ("similarity", "relative_error", "agreement")}
    assert c["rows"] == list(gate_rs.ROWS) and c["keep_blocks"] == list(gate_rs.KEEP)
    assert c["split"] == gate_rs.SPLIT
    assert c["corpus"] == rs_select.CORPUS
    assert c["seed"] == rs_select.SEED and c["per_file"] == rs_select.PER_FILE and c["items"] == rs_select.ITEMS
    assert c["items"] == sum(c["per_file"].values()) * rs_select.CONSULTATIONS
    assert c["rate"] == rs_select.RATE and c["rate"] * c["chunk_s"] == rs_select.MAX_SAMPLES
    assert [Decimal(c[k]) for k in ("max_span_s", "pad_s", "min_utterance_s")] == [
        rs_select.MAX_SPAN_S, rs_select.PAD_S, rs_select.MIN_UTTERANCE_S]
    assert (c["chunk_s"], c["stride_s"]) == (chunking.CHUNK_S, chunking.STRIDE_S)
    assert c["fillers"] == list(gate_rs.FILLERS) and c["bootstrap"] == gate_rs.BOOTSTRAP
    assert c["profile"] == gate_rs.PROFILE == DEFAULT_PROFILE
    assert [gates_v2.metric_type(r) for r in gate_rs.ROWS] == ["similarity", "relative_error"] * 6 + ["agreement"] * 2


def test_the_file_list_is_the_registered_one():
    files = rs_select.read_files_list(ROOT / "docs/primock57_files.tsv", rs_select.CORPUS["files_tsv_sha256"])
    for suffix in (".wav", ".TextGrid"):
        assert sum(n.endswith(suffix) for n in files) == 114


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    return small_corpus(tmp_path, monkeypatch)


@pytest.fixture
def reg(corpus):
    return record_inputs(corpus)


@pytest.fixture
def decoder(monkeypatch):
    monkeypatch.setattr(gate_rs, "load_decoder", lambda release: word_decoder)


class Run:
    """fp32, a bf16 run 0.1 % away and a device run `noise` away, with references, manifest and device files."""

    def __init__(self, base: Path, reg: dict, noise: float = 0.0005):
        self.reg = reg
        self.folder = base / "run"
        self.refs, self.device = self.folder / "refs/attempt-1", self.folder / "device/attempt-1"
        self.fp32 = made_outputs(reg, 0.0, 1)
        self.bf16 = made_outputs(reg, 0.001, 2)
        self.dev = made_outputs(reg, noise, 3)
        self.manifest = write_references(self.refs, reg, self.fp32, self.bf16)
        attempt(self.device)
        attempt(self.refs)

    def write(self):
        write_run(self.device, self.dev)
        return self

    def score(self, **kwargs):
        rows, items = gate_rs.score(self.refs, self.manifest, self.device, "release", self.reg, **kwargs)
        return {r.key: r for r in rows}, items


@pytest.fixture
def run(tmp_path, reg, decoder):
    return Run(tmp_path, reg)


def verdicts(rows):
    return {k: r.verdict for k, r in rows.items()}


NEEDS_LOGITS = ("logits_pcc", "logits_nrmse", "frames_agreement", "words_agreement")


def test_audio_is_read_only_after_both_hashes(corpus, reg):
    e = reg["rs001"]
    got = gate_rs.load_audio(corpus.folder, "rs001", reg)
    assert got.dtype.name == "float32" and len(got) == e["end"] - e["start"] and abs(got).max() < 0.1
    with pytest.raises(Stop, match="segment"):
        gate_rs.load_audio(corpus.folder, "rs001", {"rs001": {**e, "start": e["start"] + 1, "end": e["end"] + 1}})
    with pytest.raises(Stop, match="source file"):
        gate_rs.load_audio(corpus.folder, "rs001", {"rs001": {**e, "file_sha256": "0" * 64}})
    (corpus.folder / e["file"]).unlink()
    with pytest.raises(Stop, match="source file"):
        gate_rs.load_audio(corpus.folder, "rs001", reg)


def test_every_item_is_one_chunk(reg):
    assert set(gate_rs.frames(reg)) == set(reg)
    with pytest.raises(Stop, match="not one chunk"):
        gate_rs.frames({"rs001": {"start": 0, "end": 320001}})


def test_the_registry_needs_every_item(corpus, reg):
    text = rs_select.INPUTS_FILE.read_text().splitlines()
    rs_select.INPUTS_FILE.write_text("\n".join(line for line in text if "| rs003 |" not in line))
    with pytest.raises(Stop, match="registered items"):
        gate_rs.registry()


def test_one_file_per_item_is_renamed_into_place(tmp_path, reg, monkeypatch):
    outputs = made_outputs(reg, 0.0, 1)["rs001"]
    real = torch.save

    def half(value, path):
        Path(path).write_bytes(b"half")
        raise KeyboardInterrupt

    monkeypatch.setattr(torch, "save", half)
    with pytest.raises(KeyboardInterrupt):
        gate_rs.write_item(tmp_path, "rs001", outputs)
    assert not (tmp_path / "rs001.pt").exists()
    monkeypatch.setattr(torch, "save", real)
    digest = gate_rs.write_item(tmp_path, "rs001", outputs)
    assert digest == refmanifest.file_sha256(tmp_path / "rs001.pt")
    with pytest.raises(Stop, match="already written"):
        gate_rs.write_item(tmp_path, "rs001", outputs)
    with pytest.raises(Stop, match="six outputs"):
        gate_rs.write_item(tmp_path, "rs002", {"logits": outputs["logits"]})


def test_the_device_list_ignores_a_line_cut_short(tmp_path):
    gate_rs.append_listed(tmp_path, "rs001.pt", "a" * 64)
    with open(tmp_path / gate_rs.LISTED_NAME, "a") as f:
        f.write("b" * 20)
    assert gate_rs.read_listed(tmp_path) == {"rs001": "a" * 64}


def test_the_manifest_keys_are_item_dot_output(run):
    entries = run.manifest["entries"]
    assert len(entries) == 2 * len(run.reg) * 6 and {e["split"] for e in entries} == {"rs"}
    assert {e["sample"] for e in entries} == {f"{i}.{o}" for i in run.reg for o in gate_rs.OUTPUTS}
    assert {e["path"] for e in entries if e["sample"].startswith("rs002.")} == {"fp32/rs002.pt", "bf16/rs002.pt"}
    refs = gate_rs.load_references(run.manifest, run.refs)
    assert set(refs) == {(r, i, o) for r in ("fp32", "bf16") for i in run.reg for o in gate_rs.OUTPUTS}
    assert all(ref.status == "ok" for ref, _ in refs.values())


def test_the_scorer_splits_a_key_at_the_first_dot(run):
    e = dict(run.manifest["entries"][0], sample="rs001.sub.x")
    refs = gate_rs.load_references({**run.manifest, "entries": [e]}, run.refs)
    assert list(refs) == [("fp32", "rs001", "sub.x")]


def test_a_duplicate_key_is_refused_before_anything_is_written(run, tmp_path):
    n_frames = gate_rs.frames(run.reg)
    with pytest.raises(ValueError, match="duplicate"):
        gate_rs.build_manifest(run.refs, ["rs001", "rs001"], n_frames, "c" * 40, CANONICAL)
    path = tmp_path / "m.json"
    gate_rs.write_manifest(path, run.manifest)
    with pytest.raises(FileExistsError):
        gate_rs.write_manifest(path, run.manifest)


def test_the_manifest_needs_every_item_and_shape(run):
    n_frames = gate_rs.frames(run.reg)
    with pytest.raises(Stop, match="mis-shaped"):
        gate_rs.build_manifest(run.refs, list(run.reg), {**n_frames, "rs002": 3}, "c" * 40, CANONICAL)
    (run.refs / "bf16/rs002.pt").unlink()
    with pytest.raises(Stop, match="not written"):
        gate_rs.build_manifest(run.refs, list(run.reg), n_frames, "c" * 40, CANONICAL)


def test_a_close_device_run_passes_all_14_rows_in_order(run):
    rows, items = run.write().score()
    assert list(rows) == list(gate_rs.ROWS) and items == list(run.reg)
    assert set(verdicts(rows).values()) == {"PASS"}
    assert gate_rs.verdict(list(rows.values()), "complete") == "PASS"


def test_a_device_run_far_from_fp32_fails(tmp_path, reg, decoder):
    rows, _ = Run(tmp_path, reg, noise=1.0).write().score()
    assert set(verdicts(rows).values()) == {"FAIL"}


def test_pooling_concatenates_every_value_of_every_item(run):
    run.dev["rs003"]["sub"] = run.dev["rs003"]["sub"] + 1.0
    rows, items = run.write().score()
    fp32 = torch.cat([run.fp32[i]["sub"] for i in items])
    dev = torch.cat([run.dev[i]["sub"] for i in items])
    want = float(((dev - fp32) ** 2).mean().sqrt() / fp32.std(correction=0))
    assert rows["sub_nrmse"].d_device == pytest.approx(want, rel=1e-3)


@pytest.mark.parametrize("damage", ["item missing", "output missing", "wrong shape", "not listed", "other bytes",
                                    "unreadable"])
def test_a_complete_run_with_a_missing_device_output_fails_the_rows(run, damage):
    if damage == "item missing":
        del run.dev["rs002"]
    elif damage == "output missing":
        del run.dev["rs002"]["logits"]
        o = run.dev.pop("rs002")
        torch.save(o, run.device / "rs002.pt")
        gate_rs.append_listed(run.device, "rs002.pt", refmanifest.file_sha256(run.device / "rs002.pt"))
    elif damage == "wrong shape":
        run.dev["rs002"]["logits"] = run.dev["rs002"]["logits"][:-1]
    run.write()
    if damage == "not listed":
        path = run.device / gate_rs.LISTED_NAME
        path.write_text("".join(x for x in path.read_text().splitlines(True) if "rs002" not in x))
    elif damage == "other bytes":
        with open(run.device / "rs002.pt", "ab") as f:
            f.write(b"x")
    elif damage == "unreadable":
        (run.device / "rs002.pt").write_bytes(b"junk")
        path = run.device / gate_rs.LISTED_NAME
        path.write_text(path.read_text() + f"{refmanifest.file_sha256(run.device / 'rs002.pt')}  rs002.pt\n")
    rows, _ = run.score()
    failed = {k for k, v in verdicts(rows).items() if v == "FAIL"}
    assert failed == (set(NEEDS_LOGITS) if damage in ("output missing", "wrong shape") else set(gate_rs.ROWS))
    assert all(rows[k].reason == "device output missing or mis-shaped" for k in failed)
    assert gate_rs.verdict(list(rows.values()), "complete") == "FAIL"


def not_computable(run, role="bf16", output="logits"):
    run.manifest["entries"] = [e for e in run.manifest["entries"]
                               if (e["role"], e["sample"]) != (role, f"rs001.{output}")]
    run.manifest["entries"].append(refmanifest.not_computable(role=role, sample=f"rs001.{output}", split="rs",
                                                             reason="made up"))


def test_a_missing_device_output_fails_whatever_the_references_say(run):
    not_computable(run)
    (run.refs / "fp32/rs002.pt").unlink()
    del run.dev["rs001"]
    rows, _ = run.write().score()
    assert set(verdicts(rows).values()) == {"FAIL"}


def test_no_data_for_a_reference_that_is_not_computable(run):
    not_computable(run)
    (run.refs / "fp32/rs002.pt").unlink()  # NO-DATA comes before INCONCLUSIVE
    rows, _ = run.write().score()
    assert all(rows[k].verdict == "NO-DATA" for k in NEEDS_LOGITS)
    assert rows["sub_pcc"].verdict == "INCONCLUSIVE"


def test_no_data_when_bf16_and_fp32_are_the_same_computation(tmp_path, reg, decoder):
    run = Run(tmp_path, reg)
    run.bf16 = run.fp32
    for p in (run.refs / "fp32").glob("*.pt"):
        p.unlink()
    for p in (run.refs / "bf16").glob("*.pt"):
        p.unlink()
    run.manifest = write_references(run.refs, reg, run.fp32, run.fp32)
    rows, _ = run.write().score()
    assert set(verdicts(rows).values()) == {"NO-DATA"}
    assert gate_rs.verdict(list(rows.values()), "complete") == "NO-DATA"
    run.manifest["host"]["deviations"] = ["torch=other"]  # still NO-DATA: it comes before INCONCLUSIVE
    rows, _ = run.score()
    assert set(verdicts(rows).values()) == {"NO-DATA"}


def test_not_computable_wins_over_an_earlier_missing_item(run):
    run.manifest["entries"] = [e for e in run.manifest["entries"]
                               if (e["role"], e["sample"]) != ("bf16", "rs003.logits")]
    run.manifest["entries"].append(refmanifest.not_computable(role="bf16", sample="rs003.logits", split="rs",
                                                             reason="made up"))
    (run.refs / "bf16/rs001.pt").unlink()
    rows, _ = run.write().score()
    assert all(rows[k].verdict == "NO-DATA" for k in NEEDS_LOGITS)


@pytest.mark.parametrize("damage", ["file missing", "file changed", "off canonical", "tensor changed", "no entry"])
def test_inconclusive_references(run, damage):
    if damage == "file missing":
        (run.refs / "bf16/rs002.pt").unlink()
    elif damage == "file changed":
        with open(run.refs / "bf16/rs002.pt", "ab") as f:
            f.write(b"x")
    elif damage == "off canonical":
        run.manifest["host"]["deviations"] = ["torch=other"]
    elif damage == "tensor changed":
        for e in run.manifest["entries"]:
            e["tensor_sha256"] = "0" * 64
    else:
        run.manifest["entries"] = [e for e in run.manifest["entries"] if e["role"] != "bf16"]
    rows, _ = run.write().score()
    assert set(verdicts(rows).values()) == {"INCONCLUSIVE"}
    assert gate_rs.verdict(list(rows.values()), "complete") == "INCONCLUSIVE"


def test_another_manifest_schema_stops(run):
    with pytest.raises(Stop, match="schema"):
        gate_rs.load_references({**run.manifest, "schema": "x"}, run.refs)


def test_words_agreement_is_inconclusive_without_a_word(run, monkeypatch):
    monkeypatch.setattr(gate_rs, "load_decoder", lambda release: lambda ids: "</s> <epsilon>")
    rows, _ = run.write().score()
    assert rows["words_agreement"].verdict == "INCONCLUSIVE" and rows["frames_agreement"].verdict == "PASS"


def test_a_stopped_run_pools_listed_items_with_references(run):
    del run.dev["rs005"], run.dev["rs006"]
    run.write()
    (run.refs / "fp32/rs004.pt").unlink()
    rows, items = run.score(stopped=True)
    assert items == ["rs001", "rs002", "rs003"] and set(verdicts(rows).values()) == {"PASS"}
    assert gate_rs.verdict(list(rows.values()), "stopped") == "stopped, incomplete"


def test_a_stopped_run_with_nothing_measured_gives_no_row(run):
    assert run.score(stopped=True) == ({}, [])
    assert gate_rs.verdict([], "stopped") == "stopped, incomplete"


def test_the_verdict_takes_exactly_the_14_rows(run):
    rows, _ = run.write().score()
    with pytest.raises(ValueError, match="14"):
        gate_rs.verdict(list(rows.values())[:13], "complete")
    bad = list(rows.values())
    bad[3] = gates_v2.Result(bad[3].key, "FAIL", bad[3].type, 1.0, 0.0, 0.0, "made up")
    assert gate_rs.verdict(bad, "complete") == "FAIL"


def test_the_tokenizer_files_are_checked(tmp_path):
    for name in gate_rs.TOKENIZER_FILES:
        (tmp_path / name).write_text("{}")
    with pytest.raises(Stop, match="pinned release file"):
        gate_rs.load_decoder(tmp_path)


# ---- section 9 ------------------------------------------------------------------------------------------------
OOM = "made-up.scope: A process of this unit has been killed by the OOM killer."


@pytest.mark.parametrize("log, host, want", [
    ("ok\nRC=0\n", "", None),
    ("ok\nRC=124\n", "", "infrastructure"),
    ("ok\nRC=137\n", "", "infrastructure"),
    ("NOC0 is hung\nRC=0\n", "", "infrastructure"),
    ("NOC0 is hung\nRC=1\n", "", "infrastructure"),
    ("ok\nRC=0\n", OOM, None),
    ("ok\nRC=1\n", OOM, "infrastructure"),
    ("ok\nRC=143\n", OOM, "infrastructure"),
    ("ok\nRC=143\n", "", "code"),
    ("ok\nRC=143\n", "oom 0\noom_kill 0\n", "code"),
    ("ok\nRC=75\n", OOM, "infrastructure"),
    ("ok\nRC=1\n", "NOC0 is hung", "code"),
    ("ok\n", "NOC0 is hung", "infrastructure"),
    ("ok\nRC=0\n", "NOC0 is hung", None),
    ("NOC0 is hung\nRC=0\n", OOM, "infrastructure"),
    ("ok\n", OOM, "infrastructure"),
    ("ok\nRC=1\n", "made-up.scope: Failed with result 'oom-kill'.", "infrastructure"),
    ("ok\nRC=1\n", "oom 2\noom_kill 1\n", "infrastructure"),
    ("ok\nRC=1\n", "low 0\nmax 7\noom 0\noom_kill 0\noom_group_kill 0\n", "code"),
    ("ok\n", "", "code"),
    ("ok\nRC=0\nmore\n", "", "code"),
    ("ok\nRC=0 \n", "", "code"),
    ("", "", "code"),
    ("Traceback (most recent call last):\nValueError\nRC=1\n", "", "code"),
    ("STOP: no\nRC=3\n", "", "code"),
    ("RC=75\n", "", "busy"),
])
def test_the_kind_of_stop(log, host, want):
    assert gate_rs.fault("device", log, host) == want


@pytest.mark.parametrize("step", ["select", "refs", "score", "wer"])
def test_rc_0_with_a_hang_in_the_log_is_complete_outside_the_card_steps(tmp_path, step):
    folder = attempt(tmp_path / "a", "NOC0 is hung\nRC=0\n")
    assert gate_rs.run_state(folder, step) == ("complete", False, [])


@pytest.mark.parametrize("step", ["device", "speed"])
def test_rc_0_with_a_hang_in_the_log_of_a_card_step_is_stopped(tmp_path, step):
    folder = attempt(tmp_path / "a", "NOC0 is hung\nRC=0\n")
    assert gate_rs.run_state(folder, step) == ("stopped", False, [])
    assert gate_rs.fault(step, "NOC0 is hung\nRC=0\n") == "infrastructure"


def test_a_traceback_in_a_complete_log_is_reported_not_scored(tmp_path):
    def state(folder):
        return gate_rs.run_state(folder, "device")

    assert state(attempt(tmp_path / "a", "Traceback (most recent call last):\nRC=0\n")) == ("complete", True, [])
    assert state(attempt(tmp_path / "b", "Traceback\nRC=1\n")) == ("stopped", False, [])
    assert state(attempt(tmp_path / "c", "NOC0 is hung\nRC=0\n")) == ("stopped", False, [])
    assert state(attempt(tmp_path / "d", "ok\n")) == ("stopped", False, [])


@pytest.mark.parametrize("host, found", [(OOM, ["memory kill"]), ("oom_kill 1\n", ["memory kill"]),
                                         ("NOC0 is hung\n", ["card hang"]), ("oom_kill 0\n", [])])
def test_rc_0_is_complete_and_the_hosts_record_is_a_note(tmp_path, host, found):
    assert gate_rs.run_state(attempt(tmp_path / "a", "ok\nRC=0\n", host), "device") == ("complete", False, found)


def test_a_stopped_run_carries_no_note(tmp_path):
    assert gate_rs.run_state(attempt(tmp_path / "a", "ok\nRC=143\n", OOM), "device") == ("stopped", False, [])


def test_the_last_attempt_is_the_highest_number(tmp_path):
    for n in (1, 2, 10):
        (tmp_path / f"attempt-{n}").mkdir()
    assert gate_rs.last_attempt(tmp_path).name == "attempt-10"
    assert gate_rs.last_attempt(tmp_path / "none") is None


# ---- section 6: the score and word error steps ----------------------------------------------------------------
@pytest.fixture
def stepped(run, corpus, tmp_path, monkeypatch):
    """A run folder, a manifest at its place in a stand-in checkout and an out folder for the score."""
    root = tmp_path / "checkout"
    (root / gate_rs.MANIFEST_PATH).parent.mkdir(parents=True)
    gate_rs.write_manifest(root / gate_rs.MANIFEST_PATH, run.manifest)
    monkeypatch.setattr(rs_common, "ROOT", root)
    run.corpus = corpus
    run.facts = {"kind": "registered", "commit": "d" * 40, "freeze": "f" * 40}
    return run


def score_step(run, out="score/device-1/attempt-1"):
    out = run.folder / out
    out.mkdir(parents=True)
    rs_score.run("release", run.corpus.folder, run.folder, out, run.facts)
    return out, json.loads((out / "rs_verdict.json").read_text())


def test_the_score_writes_the_verdict_and_its_sha256_and_then_the_channels(stepped, capsys):
    stepped.write()
    out, doc = score_step(stepped)
    assert doc["verdict"] == "PASS" and [r["key"] for r in doc["rows"]] == list(gate_rs.ROWS)
    assert doc["device_attempt"] == "attempt-1" and doc["items_pooled"] == 6 and doc["traceback_in_log"] is False
    assert (out / "rs_verdict.json.sha256").read_text().strip() == refmanifest.file_sha256(out / "rs_verdict.json")
    channels = json.loads((out / "rs_channels.json").read_text())
    assert "not the gate" in channels["label"]
    assert {c: v["items_pooled"] for c, v in channels["channels"].items()} == {"doctor": 4, "patient": 2}
    printed = capsys.readouterr().out
    assert "VERDICT PASS" in printed and not re.search(r"\bw\d+\b", printed)
    assert not re.search(r"\bw\d+ w\d+\b", (out / "rs_verdict.json").read_text() + (out / "rs_channels.json").read_text())


@pytest.mark.parametrize("step", ["device", "refs"])
def test_a_memory_kill_in_a_complete_attempt_is_written_beside_the_verdict(stepped, step, capsys):
    stepped.write()
    attempt(getattr(stepped, step), "work\nRC=0\n", OOM)
    out, doc = score_step(stepped)
    want = {"device": [], "refs": [], step: ["memory kill"]}
    assert doc["verdict"] == "PASS" and doc["host_record_of_complete_attempts"] == want
    assert json.loads((out / "rs_state.json").read_text())["host_record_of_complete_attempts"] == want
    assert f"the complete {step} attempt shows: memory kill" in capsys.readouterr().out


def test_a_reference_folder_without_a_log_is_not_written_as_a_clean_attempt(stepped):
    stepped.write()
    (stepped.refs / "run.log").unlink()
    out, doc = score_step(stepped)
    state = json.loads((out / "rs_state.json").read_text())
    for record in (doc, state):
        assert record["host_record_of_complete_attempts"] == {"device": [], "refs": None}
        assert record["host_record_not_read"] == {"refs": "no run.log to read"}


def test_the_note_of_a_complete_reference_attempt_is_kept_when_its_log_holds_a_hang(stepped):
    stepped.write()
    attempt(stepped.refs, "NOC0 is hung\nRC=0\n", OOM)
    _, doc = score_step(stepped)
    assert doc["host_record_of_complete_attempts"] == {"device": [], "refs": ["memory kill"]}


def test_the_channels_come_after_the_verdict(stepped, monkeypatch):
    stepped.write()
    real = gate_rs.score
    seen = []

    def spy(*args, **kwargs):
        seen.append((kwargs.get("only") is not None,
                     (stepped.folder / "score/device-1/attempt-1/rs_verdict.json.sha256").exists()))
        return real(*args, **kwargs)

    monkeypatch.setattr(gate_rs, "score", spy)
    score_step(stepped)
    assert seen == [(False, False), (True, True), (True, True)]


@pytest.mark.parametrize("log, state, verdict, traceback", [
    ("NOC0 is hung\nRC=0\n", "stopped", "stopped, incomplete", False),
    ("Traceback (most recent call last):\nRC=0\n", "complete", "PASS", True),
    ("work\nRC=124\n", "stopped", "stopped, incomplete", False),
    ("work\n", "stopped", "stopped, incomplete", False),
])
def test_the_state_is_written_before_any_output_is_opened(stepped, monkeypatch, log, state, verdict, traceback):
    stepped.write()
    attempt(stepped.device, log)
    out = stepped.folder / "score/device-1/attempt-1"
    real = torch.load
    opened = []

    def load(*args, **kwargs):
        opened.append((out / "rs_state.json").exists())
        return real(*args, **kwargs)

    monkeypatch.setattr(torch, "load", load)
    _, doc = score_step(stepped)
    assert opened and all(opened)
    assert json.loads((out / "rs_state.json").read_text()) == {
        "state": state, "traceback_in_log": traceback, "device_attempt": "attempt-1",
        "host_record_of_complete_attempts": {"device": [], "refs": []}, "host_record_not_read": {}}
    assert (doc["verdict"], doc["traceback_in_log"]) == (verdict, traceback)


def test_the_score_refuses_a_changed_selection(stepped):
    stepped.write()
    rs_select.INPUTS_FILE.write_text(rs_select.INPUTS_FILE.read_text().replace("sha256: `", "sha256: `0"))
    with pytest.raises(Stop, match="recorded inputs"):
        score_step(stepped)


def test_the_verdict_is_never_written_in_the_checkout(stepped):
    stepped.write()
    out = rs_common.ROOT / "out"
    out.mkdir()
    with pytest.raises(Stop, match="inside the checkout"):
        rs_score.run("release", stepped.corpus.folder, stepped.folder, out, stepped.facts)
    assert list(out.iterdir()) == []


def test_a_score_output_that_exists_is_never_overwritten(tmp_path):
    (tmp_path / "rs_verdict.json").write_text("kept")
    with pytest.raises(FileExistsError):
        rs_score.write_new(tmp_path / "rs_verdict.json", {})
    assert (tmp_path / "rs_verdict.json").read_text() == "kept"


def wer_step(run, out="wer"):
    out = run.folder / out
    out.mkdir(parents=True)
    rs_wer.run("release", run.corpus.folder, run.folder, out, run.facts)
    return json.loads((out / "rs_wer.json").read_text())


def test_wer_refuses_without_the_verdict_file(stepped):
    stepped.write()
    with pytest.raises(Stop, match="no written verdict"):
        wer_step(stepped)


@pytest.mark.parametrize("damage, why", [("wrong sha", "recorded sha256"), ("no sha file", "no written verdict"),
                                         ("edited", "recorded sha256"), ("new device attempt", "no written verdict")])
def test_wer_refuses_a_verdict_it_cannot_trust(stepped, damage, why):
    stepped.write()
    out, _ = score_step(stepped)
    if damage == "wrong sha":
        (out / "rs_verdict.json.sha256").write_text("0" * 64 + "\n")
    elif damage == "no sha file":
        (out / "rs_verdict.json.sha256").unlink()
    elif damage == "edited":
        path = out / "rs_verdict.json"
        path.write_text(path.read_text().replace("PASS", "FAIL", 1))
    else:
        attempt(stepped.folder / "device/attempt-2")
    with pytest.raises(Stop, match=why):
        wer_step(stepped)


def test_wer_refuses_a_verdict_of_another_device_attempt(stepped):
    stepped.write()
    out, _ = score_step(stepped)
    attempt(stepped.folder / "device/attempt-2")
    out.parent.rename(out.parent.parent / "device-2")
    with pytest.raises(Stop, match="another device attempt"):
        wer_step(stepped)


def test_wer_refuses_a_stopped_run(stepped):
    stepped.write()
    attempt(stepped.device, "work\nRC=124\n")
    score_step(stepped)
    with pytest.raises(Stop, match="no gate verdict"):
        wer_step(stepped)


@pytest.mark.parametrize("verdict", ["PASS", "FAIL", "INCONCLUSIVE", "NO-DATA"])
def test_wer_runs_after_any_gate_verdict_and_writes_its_sha256(stepped, verdict, capsys):
    stepped.write()
    out, doc = score_step(stepped)
    data = json.dumps({**doc, "verdict": verdict}).encode()
    (out / "rs_verdict.json").write_bytes(data)
    (out / "rs_verdict.json.sha256").write_text(refmanifest.file_sha256(out / "rs_verdict.json") + "\n")
    capsys.readouterr()
    got = wer_step(stepped)
    assert got["rs_verdict_sha256"] == refmanifest.file_sha256(out / "rs_verdict.json")
    assert got["gate_verdict"] == verdict and got["items_without_a_device_transcript"] == []
    assert got["wer"]["all"]["items"] == 6 and got["wer"]["doctor"]["items"] == 4
    assert set(got["wer"]["all"]["wer"]) == {"fp32", "bf16", "device"}
    printed = capsys.readouterr().out + json.dumps(got)
    assert not re.search(r"\bw\d+\b|alpha|gamma|epsilon|theta", printed)


def test_wer_clean_up():
    assert rs_wer.hypothesis_words("{period} [FINDINGS] Um, the THE hmm knee </s>") == ["the", "the", "knee"]
    assert rs_wer.reference_words("Uh the knee, mhm 5 five er") == ["the", "knee", "5", "five"]
    assert rs_wer.consultation("audio/day1_consultation02_patient.wav") == "day1_consultation02"


def test_wer_report():
    reg = {f"rs{n:03d}": {"file": f"audio/day1_consultation{c:02d}_{who}.wav"}
           for n, (c, who) in enumerate([(1, "doctor"), (1, "patient"), (2, "doctor"), (2, "patient")], 1)}
    refs = {i: "one two three four um" for i in reg}
    same = {i: "one two three four" for i in reg}
    dev = {**same, "rs002": "one two three"}
    bf16 = {**same, "rs003": "one two three four."}
    got = rs_wer.report(reg, refs, {"fp32": same, "bf16": bf16, "device": dev})
    assert got["wer"]["all"]["reference_words"] == 16
    assert got["wer"]["all"]["wer"] == {"fp32": 0.0, "bf16": 0.0, "device": 1 / 16}
    assert got["wer"]["patient"]["wer"]["device"] == 1 / 8 and got["wer"]["doctor"]["wer"]["device"] == 0.0
    assert got["items_differing_from_fp32"] == {"bf16": 1, "device": 1}
    d = got["difference"]
    assert d["device_minus_fp32"] == 1 / 16 and d["consultations"] == 2 and d["resamples"] == 10000
    assert d["interval_95"] == [0.0, 1 / 8] and d["seed"] == 20261228 and d["numpy"]
    del dev["rs004"]
    got = rs_wer.report(reg, refs, {"fp32": same, "bf16": bf16, "device": dev})
    assert got["items_without_a_device_transcript"] == ["rs004"]
    assert got["wer"]["all"]["items"] == 4 and got["wer"]["all"]["reference_words"] == 16
    assert got["wer"]["all"]["wer"] == {"fp32": 0.0, "bf16": 0.0, "device": 5 / 16}
    assert got["wer"]["patient"]["wer"] == {"fp32": 0.0, "bf16": 0.0, "device": 5 / 8}
    assert got["difference"]["device_minus_fp32"] == 5 / 16
    assert got["difference"]["interval_95"] == [1 / 8, 1 / 2]
    assert got["items_differing_from_fp32"] == {"bf16": 1, "device": 2}


@pytest.mark.parametrize("role", ["fp32", "bf16"])
def test_a_missing_transcript_of_a_reference_run_stops_the_word_error_step(role):
    reg = {f"rs{n:03d}": {"file": "audio/day1_consultation01_doctor.wav"} for n in (1, 2)}
    hyps = {run: {i: "one" for i in reg} for run in rs_wer.RUNS}
    del hyps[role]["rs002"]
    with pytest.raises(Stop, match=f"the {role} run has no transcript of rs002"):
        rs_wer.report(reg, {i: "one" for i in reg}, hyps)


@pytest.mark.parametrize("damage", ["not listed", "unreadable", "wrong shape"])
def test_a_device_item_without_a_transcript_counts_as_deletions_and_is_named(stepped, damage, capsys):
    if damage == "wrong shape":
        stepped.dev["rs002"]["logits"] = stepped.dev["rs002"]["logits"][:-1]
    elif damage == "not listed":
        del stepped.dev["rs002"]
    stepped.write()
    if damage == "unreadable":
        (stepped.device / "rs002.pt").write_bytes(b"junk")
    score_step(stepped)
    capsys.readouterr()
    got = wer_step(stepped)
    assert got["gate_verdict"] == "FAIL" and got["items_without_a_device_transcript"] == ["rs002"]
    assert got["wer"]["all"]["items"] == 6 and got["wer"]["doctor"]["items"] == 4
    assert "rs002" in capsys.readouterr().out


def test_the_word_error_step_does_not_run_without_a_reference_transcript(stepped):
    stepped.write()
    (stepped.refs / "bf16/rs002.pt").unlink()
    score_step(stepped)
    with pytest.raises(Stop, match="the bf16 run has no transcript of rs002"):
        wer_step(stepped)
    assert not (stepped.folder / "wer/rs_wer.json").exists()


def test_the_bootstrap_resamples_consultations():
    clusters = ["a", "a", "b", "c"]
    got = rs_wer.bootstrap(clusters, [2, 2, 0, 0], [0, 0, 0, 0], [10, 10, 10, 10])
    import numpy as np

    draws = np.random.default_rng(20261228).integers(0, 3, size=(10000, 3))
    edits, words = np.array([4, 0, 0])[draws].sum(1), np.array([20, 10, 10])[draws].sum(1)
    assert got["interval_95"] == [float(x) for x in np.percentile(edits / words, [2.5, 97.5])]
    assert got["device_minus_fp32"] == 0.1
