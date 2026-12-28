"""The upstream-pipeline comparison (dev/rs_upstream.py, dev/rs_read20.py, dev/rs_upstream.sh; docs/RS_UPSTREAM.md) on
made-up strings and a made-up corpus, with a tiny random model. Nothing needs a card, weights or a corpus. The reading
sheet tests run only where dev/rs_read20.py is present."""

import json
import os
import random
import re
import subprocess
import sys

import pytest

from tt_medasr import gate_rs, rs_select, text
from tt_medasr.rs_select import Stop

from .rs_fixtures import ROOT, record_inputs, small_corpus

import rs_upstream  # noqa: I001  (dev/, on the path through rs_fixtures)
import rs_wer

HAS_SHEET = (ROOT / "dev/rs_read20.py").is_file()  # the public tree does not ship the reading-sheet script
if HAS_SHEET:
    import rs_read20
needs_sheet = pytest.mark.skipif(not HAS_SHEET, reason="dev/rs_read20.py is not in this tree")


def words(line: str) -> list[str]:
    return line.split()


# ---- the alignment and the pooled numbers -----------------------------------------------------------------------
@pytest.mark.parametrize("ref, hyp, counts", [
    ("a b c", "a x c", (1, 0, 0)),
    ("a b c", "a c", (0, 1, 0)),
    ("a c", "a b c", (0, 0, 1)),
    ("a b c d", "b c d e", (0, 1, 1)),
    ("", "a b", (0, 0, 2)),
    ("a b", "", (0, 2, 0)),
    ("", "", (0, 0, 0)),
])
def test_split_of_toy_strings(ref, hyp, counts):
    assert rs_upstream.split(words(ref), words(hyp)) == counts


def test_alignment_agrees_with_the_scorer_and_rebuilds_both_sides():
    rng = random.Random(0)
    for _ in range(400):
        ref, hyp = ([rng.choice("abc") for _ in range(rng.randrange(9))] for _ in range(2))
        ops = rs_upstream.align(ref, hyp)
        assert [ref[i] for _, i, _ in ops if i is not None] == ref
        assert [hyp[j] for _, _, j in ops if j is not None] == hyp
        assert all((op == "=") == (ref[i] == hyp[j]) for op, i, j in ops if op in ("=", "S"))
        assert sum(op != "=" for op, _, _ in ops) == text.edits(ref, hyp)


def test_pooled_counts_per_channel():
    refs = {"one": words("a b c d"), "two": words("e f")}
    hyps = {"one": words("a x c d z"), "two": words("e")}
    got = rs_upstream.pooled(refs, hyps, lambda k: {"one": "doctor", "two": "patient"}[k])
    assert got["doctor"] == {"units": 1, "reference_words": 4, "substitutions": 1, "deletions": 0, "insertions": 1,
                             "errors": 2, "wer": 0.5}
    assert got["patient"]["deletions"] == 1 and got["patient"]["wer"] == 0.5
    assert got["all"] == {"units": 2, "reference_words": 6, "substitutions": 1, "deletions": 1, "insertions": 1,
                          "errors": 3, "wer": 0.5}


def test_the_two_normalisers_differ_only_in_markup_and_fillers():
    transcript = "Um, the pain{period} [FINDINGS] It's 5</s>"
    assert rs_wer.hypothesis_words(transcript) == words("the pain it's 5")
    assert rs_upstream.notebook_words(transcript) == words("um the pain period findings it's 5")


def test_jiwer_gives_the_same_total_when_installed():
    refs, hyps = {"k": words("a b c"), "empty": []}, {"k": words("a x"), "empty": words("z z")}
    got = rs_upstream.jiwer_errors(refs, hyps)
    assert got is None or got == 4


def test_the_recorded_numbers_must_be_reproduced():
    group = {"reference_words": 10, "wer": {"fp32": 0.5, "device": 0.4}}
    recorded = {"wer": {g: group for g in rs_upstream.GROUPS}, "items_differing_from_fp32": {"device": 3}}
    runs = {n: {g: {"reference_words": 10, "wer": group["wer"][n]} for g in rs_upstream.GROUPS}
            for n in ("fp32", "device")}
    rs_upstream.check_recorded(runs, 3, recorded)
    with pytest.raises(Stop, match="recorded ones"):
        rs_upstream.check_recorded(runs, 4, recorded)
    runs["device"]["patient"]["wer"] = 0.41
    with pytest.raises(Stop, match="device patient"):
        rs_upstream.check_recorded(runs, 3, recorded)


# ---- the seeded pick --------------------------------------------------------------------------------------------
PICKED = ["rs014", "rs019", "rs027", "rs028", "rs037", "rs039", "rs043", "rs045", "rs054", "rs060", "rs062", "rs079",
          "rs093", "rs094", "rs095", "rs099", "rs114", "rs115", "rs130", "rs163"]


@needs_sheet
def test_the_pick_is_the_recorded_one_whatever_the_order():
    ids = [f"rs{n:03d}" for n in range(1, 172)]
    assert rs_read20.pick(ids) == PICKED
    assert rs_read20.pick(random.Random(1).sample(ids, len(ids))) == PICKED
    assert rs_read20.SEED in (ROOT / "docs/RS_UPSTREAM.md").read_text()
    assert " ".join(PICKED) in (ROOT / "docs/RS_UPSTREAM.md").read_text()


# ---- the refusals -----------------------------------------------------------------------------------------------
@pytest.fixture
def folders(tmp_path):
    for name in ("release", "corpus", "run"):
        (tmp_path / name).mkdir()
    return tmp_path


@pytest.mark.parametrize("missing", ["release", "corpus"])
def test_run_refuses_a_missing_input(folders, missing):
    paths = {n: folders / n for n in ("release", "corpus")}
    paths[missing] = folders / "nothing"
    with pytest.raises(Stop, match=f"missing input: the {missing} folder"):
        rs_upstream.run(paths["release"], paths["corpus"], folders / "out")
    assert not (folders / "out").exists()


def test_run_refuses_an_output_that_exists_or_lies_in_the_checkout(folders):
    (folders / "out/hyp").mkdir(parents=True)
    with pytest.raises(Stop, match="holds a run"):
        rs_upstream.run(folders / "release", folders / "corpus", folders / "out")
    with pytest.raises(Stop, match="inside the checkout"):
        rs_upstream.run(folders / "release", folders / "corpus", ROOT / "made-up-out")
    assert not (ROOT / "made-up-out").exists()


def test_score_and_sheet_refuse_without_the_upstream_transcripts_or_twice(folders):
    args = folders / "release", folders / "corpus", folders / "run", folders / "out"
    steps = [rs_upstream.score, *([rs_read20.sheet] if HAS_SHEET else [])]
    for step in steps:
        with pytest.raises(Stop, match="missing input: the upstream items transcripts"):
            step(*args)
    (folders / "out/hyp").mkdir(parents=True)
    for name in ("items.json", "recordings.json"):
        (folders / "out/hyp" / name).write_text("{}")
    (folders / "out/rs_upstream.json").write_text("{}")
    (folders / "out/read20").mkdir()
    for step in steps:
        with pytest.raises(Stop, match="an output of this step exists"):
            step(*args)


def test_a_dirty_checkout_is_refused(tmp_path):
    git = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t", "-c", "commit.gpgsign=false"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "c"], check=True)
    assert re.fullmatch(r"[0-9a-f]{40}", rs_upstream.checkout_commit(tmp_path))
    (tmp_path / "new").write_text("x")
    with pytest.raises(Stop, match="not clean"):
        rs_upstream.checkout_commit(tmp_path)


def filled(folder, row: str, errors: int = 3):
    folder.mkdir(exist_ok=True)
    (folder / "summary.json").write_text(json.dumps({"seed": "s", "commit": "c", "sheet_sha256": "h",
                                                     "device_errors": {"rs001": errors},
                                                     "device_vs_upstream_edits": {"rs001": 0}}))
    (folder / "counts.tsv").write_text("\t".join(rs_read20.HEADER) + "\n" + row + "\n")


@needs_sheet
@pytest.mark.parametrize("row, message", [
    ("rs001\t3\t\t\t\t\t", "not a whole number"),
    ("rs001\t3\t1\t1\t0\t0\t0", "do not add up"),
    ("rs001\t4\t1\t1\t1\t1\t0", "do not add up"),
    ("rs001\t3\t1\t1\t1\t0\tsecretword", "not a whole number"),
    ("rs001\t3\t1\t1\t1\t0\t0\tsecretword", "columns"),
    ("rs002\t3\t1\t1\t1\t0\t0", "rows of the sheet"),
])
def test_count_refuses_a_table_that_is_not_filled_right_and_repeats_no_cell(tmp_path, row, message):
    filled(tmp_path / "read20", row)
    with pytest.raises(Stop, match=message) as stop:
        rs_read20.count(tmp_path / "read20", tmp_path / "counts.json")
    assert "secretword" not in str(stop.value) and not (tmp_path / "counts.json").exists()


@needs_sheet
def test_count_refuses_missing_inputs_and_an_existing_output(tmp_path):
    (tmp_path / "read20").mkdir()
    with pytest.raises(Stop, match="missing input: summary.json"):
        rs_read20.count(tmp_path / "read20", tmp_path / "counts.json")
    (tmp_path / "counts.json").write_text("")
    with pytest.raises(Stop, match="an output of this step exists"):
        rs_read20.count(tmp_path / "read20", tmp_path / "counts.json")


# ---- the whole path on a made-up corpus, with a tiny random model -----------------------------------------------
def tiny_pipeline():
    import torch
    import transformers

    torch.manual_seed(0)
    tok = transformers.LasrTokenizer()  # built-in vocabulary
    enc = transformers.LasrEncoderConfig(num_hidden_layers=1, hidden_size=64, num_attention_heads=2,
                                         intermediate_size=128, subsampling_conv_channels=32)
    model = transformers.LasrForCTC(
        transformers.LasrCTCConfig(encoder_config=enc, vocab_size=len(tok), pad_token_id=tok.pad_token_id)).eval()
    return transformers.pipeline("automatic-speech-recognition", model=model, tokenizer=tok,
                                 feature_extractor=transformers.LasrFeatureExtractor(), device="cpu")


def test_run_score_sheet_and_count(tmp_path, monkeypatch, capsys):
    pytest.importorskip("transformers")
    corpus = small_corpus(tmp_path, monkeypatch)
    reg = record_inputs(corpus)
    refs = rs_select.reference_texts(corpus.folder, rs_select.select(corpus.folder))
    made = {"fp32": {i: f"{refs[i]} {{period}} extraword" for i in reg}}
    made["bf16"] = made["fp32"]
    made["device"] = {i: made["fp32"][i] if n else "gamma" for n, i in enumerate(reg)}
    recorded = rs_wer.report(reg, refs, made)  # the gate's own scorer
    recorded.update(rs_verdict_sha256="v" * 64, commit="g" * 40)
    (tmp_path / "recorded.json").write_text(json.dumps(recorded))
    pipe = tiny_pipeline()
    for name, value in (("checkout_commit", lambda: "c" * 40), ("load_pipeline", lambda release: pipe),
                        ("RECORD", tmp_path / "recorded.json")):
        monkeypatch.setattr(rs_upstream, name, value)
    monkeypatch.setattr(rs_upstream.rs_refs, "check_weights", lambda release: "made-up revision")
    monkeypatch.setattr(gate_rs, "load_decoder", lambda release: None)
    monkeypatch.setattr(rs_wer, "transcripts", lambda release, run_dir, registry: made)
    monkeypatch.setattr(rs_upstream.rs_common, "read_verdict", lambda run_dir: ({}, "v" * 64))
    for name in ("release", "run"):
        (tmp_path / name).mkdir()
    release, run_dir, out = tmp_path / "release", tmp_path / "run", tmp_path / "out"
    capsys.readouterr()

    rs_upstream.run(release, corpus.folder, out)
    rs_upstream.score(release, corpus.folder, run_dir, out)
    if HAS_SHEET:
        rs_read20.sheet(release, corpus.folder, run_dir, out)
    printed = capsys.readouterr().out

    hyps = {kind: json.loads((out / "hyp" / f"{kind}.json").read_text()) for kind in ("items", "recordings")}
    assert list(hyps["items"]) == list(reg) and len(hyps["recordings"]) == 4
    want = pipe({"raw": gate_rs.load_audio(corpus.folder, "rs001", reg), "sampling_rate": 16000},
                chunk_length_s=20, stride_length_s=2)["text"]
    assert hyps["items"]["rs001"] == want
    sheets = [out / "read20/sheet.txt"] if HAS_SHEET else []
    for path in (out / "hyp/items.json", out / "rs_upstream.json", *sheets):
        assert path.stat().st_mode & 0o777 == 0o600
    result = json.loads((out / "rs_upstream.json").read_text())
    assert result["runs"]["fp32"]["all"]["wer"] == recorded["wer"]["all"]["wer"]["fp32"]
    assert result["runs"]["device"]["all"]["deletions"] > 0 and result["runs"]["upstream_recordings"]["all"]["units"] == 4
    assert result["differs_from_fp32"]["device"]["raw_text"] == 1

    reference_words = set(rs_wer.reference_words(" ".join(refs.values()))) | {"extraword"}
    assert not reference_words & set(re.findall(r"[a-z]+", printed + (out / "rs_upstream.json").read_text()))
    if not HAS_SHEET:
        return
    assert "extraword" in (out / "read20/sheet.txt").read_text()

    rows = [line.split("\t") for line in (out / "read20/counts.tsv").read_text().splitlines()]
    for row in rows[1:]:
        row[2:] = [row[1], "0", "0", "0", "0"]
    (out / "read20/counts.tsv").write_text("".join("\t".join(r) + "\n" for r in rows))
    rs_read20.count(out / "read20", out / "read20/rs_read20_counts.json")
    counts = json.loads((out / "read20/rs_read20_counts.json").read_text())
    assert counts["items"] == 6 and counts["totals"]["medical_term_wrong"] == counts["device_errors"] > 0
    assert not reference_words & set(re.findall(r"[a-z]+", json.dumps(counts) + capsys.readouterr().out))


def test_the_pipeline_loads_from_a_local_folder_with_no_network(tmp_path):
    tiny_pipeline().save_pretrained(tmp_path / "release")
    code = ("import sys, numpy as np, rs_upstream; pipe = rs_upstream.load_pipeline(sys.argv[1]); "
            "got, n = rs_upstream.transcribe(pipe, [('k', np.zeros(400000, np.float32))], 1, 'items'); "
            "print(pipe.type, str(pipe.model.dtype), type(got['k']).__name__, n)")
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "PYTHONPATH": f"{ROOT / 'code'}:{ROOT / 'dev'}", "PYTHONDONTWRITEBYTECODE": "1"}
    done = subprocess.run([sys.executable, "-c", code, str(tmp_path / "release")], capture_output=True, text=True,
                          env=env)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.splitlines() == ["items 1 of 1", "ctc torch.float32 str 400000"]


def test_score_refuses_transcripts_the_run_step_did_not_write(folders, monkeypatch):
    monkeypatch.setattr(rs_upstream, "checkout_commit", lambda: "c" * 40)
    (folders / "out/hyp").mkdir(parents=True)
    for name in ("items.json", "recordings.json"):
        (folders / "out/hyp" / name).write_text("{}")
    (folders / "out/facts.json").write_text(json.dumps({"hyp_sha256": {"items": "x", "recordings": "y"}}))
    with pytest.raises(Stop, match="not the ones the run step wrote"):
        rs_upstream.score(folders / "release", folders / "corpus", folders / "run", folders / "out")


# ---- the launch script ------------------------------------------------------------------------------------------
def launch(tmp_path, out, **env):
    bin_dir, home = tmp_path / "bin", tmp_path / "home"
    if not bin_dir.exists():
        bin_dir.mkdir()
        (home / "tt-metal/python_env/bin").mkdir(parents=True)
        (home / "tt-metal/python_env/bin/activate").write_text("")
        stubs = {"systemd-run": ('echo "threads $OMP_NUM_THREADS $MKL_NUM_THREADS :: $*" >> "$CALLS"\n'
                                 'for a; do case $a in */memory_events.txt) : > "$a";; esac; done\n'
                                 'exit "${WORK_RC:-0}"'),
                 "journalctl": "true", "python": f'exec "{sys.executable}" "$@"'}
        for name, body in stubs.items():
            (bin_dir / name).write_text(f"#!/bin/bash\n{body}\n")
            (bin_dir / name).chmod(0o755)
        for name in ("release", "corpus", "run"):
            (tmp_path / name).mkdir()
    got = subprocess.run(
        ["bash", str(ROOT / "dev/rs_upstream.sh"), *(str(tmp_path / n) for n in ("release", "corpus", "run")),
         str(out)], capture_output=True, text=True,
        env={"PATH": f"{bin_dir}:{os.environ['PATH']}", "HOME": str(home), "CALLS": str(tmp_path / "calls"),
             "RS_JOURNAL_WAIT": "0", **env})
    calls = (tmp_path / "calls").read_text() if (tmp_path / "calls").exists() else ""
    return got, calls


def test_the_script_runs_each_step_niced_with_four_threads_and_eight_gib(tmp_path):
    got, calls = launch(tmp_path, tmp_path / "data/out")
    assert got.returncode == 0, got.stderr
    lines = calls.splitlines()
    steps = [("rs_upstream.py", "run"), ("rs_upstream.py", "score")]
    steps += [("rs_read20.py", "sheet")] if HAS_SHEET else []
    assert len(lines) == len(steps) and all(line.startswith("threads 4 4 ::") for line in lines)
    assert all("MemoryMax=8G" in line and "--scope" in line and "nice -n 10" in line for line in lines)
    assert [re.search(r"(rs_\w+\.py) (\w+)", line).groups() for line in lines] == steps
    for _, name in steps:
        assert (tmp_path / "data/out" / f"log-{name}/run.log").read_text().endswith("RC=0\n")


def test_the_script_stops_at_the_first_failed_step_and_never_runs_twice(tmp_path):
    got, calls = launch(tmp_path, tmp_path / "out", WORK_RC="3")
    assert got.returncode == 3 and len(calls.splitlines()) == 1
    got, calls = launch(tmp_path, tmp_path / "out")
    assert got.returncode == 3 and "output folder exists" in got.stderr and len(calls.splitlines()) == 1


def test_the_script_refuses_a_missing_input(tmp_path):
    got = subprocess.run(["bash", str(ROOT / "dev/rs_upstream.sh"), str(tmp_path / "no"), str(tmp_path),
                          str(tmp_path), str(tmp_path / "out")], capture_output=True, text=True)
    assert got.returncode == 3 and "missing input" in got.stderr and not (tmp_path / "out").exists()
