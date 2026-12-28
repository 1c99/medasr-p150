"""The steps of the real-speech gate: the commit check (docs/GATES_RS.md, "The order of commits"), the attempt
folders and the step scripts (section 9), the reference, device and speed steps. The scripts run with stand-ins for
flock, systemd-run, journalctl and tt-smi; nothing needs a card, weights or a corpus."""

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tt_medasr import gate_rs
from tt_medasr.rs_select import Stop

from .rs_fixtures import ROOT, attempt, made_outputs, record_inputs, small_corpus

import rs_common  # noqa: I001  (dev/, on the path through rs_fixtures)
import rs_device
import rs_refs
import rs_speed

INPUTS, MANIFEST, AMENDMENT = rs_common.INPUTS, gate_rs.MANIFEST_PATH, rs_common.AMENDMENT
PARSER, PARSER_TEST = rs_common.PARSER_FILES


class Repo:
    def __init__(self, path: Path):
        self.path = path
        path.mkdir()
        self.git("init", "-q")
        self.freeze = self.commit({"docs/GATES_RS.md": "gate", PARSER: "p", PARSER_TEST: "t", "code.py": "c",
                                   "docs/OLD.md": "old"})

    def git(self, *args) -> str:
        return subprocess.run(["git", "-C", str(self.path), "-c", "user.name=t", "-c", "user.email=t",
                               "-c", "commit.gpgsign=false", *args], check=True, capture_output=True,
                              text=True).stdout.strip()

    def commit(self, files: dict) -> str:
        for name, body in files.items():
            (self.path / name).parent.mkdir(parents=True, exist_ok=True)
            (self.path / name).write_text(body)
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "c")
        return self.git("rev-parse", "HEAD")

    def inputs(self) -> str:
        return self.commit({INPUTS: "inputs"})

    def manifest(self, made_at: str) -> str:
        return self.commit({MANIFEST: json.dumps({"port_commit": made_at})})

    def check(self, step: str, at: str | None = None, freeze: str | None = None, recheck: bool = False):
        args = argparse.Namespace(freeze=freeze or self.freeze, at=at or self.git("rev-parse", "HEAD"),
                                  recheck=recheck)
        return rs_common.commit_check(step, args, self.path)


@pytest.fixture
def repo(tmp_path):
    return Repo(tmp_path / "repo")


def test_each_step_at_its_commit(repo):
    assert repo.check("select") == {"kind": "registered", "commit": repo.freeze, "freeze": repo.freeze}
    at = repo.inputs()
    assert repo.check("refs")["commit"] == at
    repo.manifest(at)
    for step in ("device", "score", "wer", "speed"):
        assert repo.check(step)["kind"] == "registered"


def test_a_step_is_refused_before_or_after_its_commit(repo):
    with pytest.raises(Stop, match="differs"):
        repo.check("refs")
    at = repo.inputs()
    for step in ("select", "device"):
        with pytest.raises(Stop, match="differs"):
            repo.check(step)
    repo.manifest(at)
    for step in ("select", "refs"):
        with pytest.raises(Stop, match="differs"):
            repo.check(step)


def test_the_checkout_must_be_at_the_given_commit_and_clean(repo):
    at = repo.inputs()
    with pytest.raises(Stop, match="the checkout is at"):
        repo.check("refs", at=repo.freeze)
    (repo.path / "stray.py").write_text("x")
    with pytest.raises(Stop, match="not clean"):
        repo.check("refs", at=at)
    (repo.path / "stray.py").unlink()
    (repo.path / "code.py").write_text("changed")
    with pytest.raises(Stop, match="not clean"):
        repo.check("refs", at=at)


def test_no_other_file_may_change_after_the_freeze(repo):
    repo.commit({INPUTS: "i", "code.py": "changed"})
    with pytest.raises(Stop, match="differs"):
        repo.check("refs")


def test_the_named_files_must_be_added_not_changed(repo):
    repo.freeze = repo.commit({INPUTS: "early"})
    repo.commit({INPUTS: "i"})
    with pytest.raises(Stop, match="differs"):
        repo.check("refs")


def test_the_freeze_commit_must_hold_the_gate_text_and_be_an_ancestor(repo):
    repo.inputs()
    orphan = repo.git("commit-tree", "-m", "x", repo.git("rev-parse", f"{repo.freeze}^{{tree}}"))
    with pytest.raises(Stop, match="merge-base"):
        repo.check("refs", freeze=orphan)
    repo.git("rm", "-q", "docs/GATES_RS.md")
    repo.git("commit", "-q", "-m", "rm")
    bare = repo.git("rev-parse", "HEAD")
    with pytest.raises(Stop, match="cat-file"):
        repo.check("select", freeze=bare)


def test_a_parser_fix_commit_allows_the_amendment_the_parser_and_its_test(repo):
    a = repo.commit({AMENDMENT: "a", PARSER: "fixed", PARSER_TEST: "tested"})
    assert repo.check("select")["commit"] == a
    at = repo.inputs()
    assert repo.check("refs")["commit"] == at
    repo.manifest(at)
    assert repo.check("device")["kind"] == "registered"


def test_a_parser_fix_is_allowed_once(repo):
    repo.commit({AMENDMENT: "a", PARSER: "fixed"})
    repo.commit({PARSER: "fixed again"})
    with pytest.raises(Stop, match="allowed once"):
        repo.check("select")


def test_the_parser_fix_comes_before_the_inputs_commit(repo):
    repo.inputs()
    at = repo.commit({AMENDMENT: "a", PARSER: "fixed"})
    with pytest.raises(Stop, match="does not come before the inputs commit"):
        repo.check("refs", at=at)


def test_a_parser_change_without_the_amendment_is_refused(repo):
    repo.commit({PARSER: "fixed"})
    with pytest.raises(Stop, match="differs"):
        repo.check("select")


def test_an_amendment_allows_no_other_file(repo):
    repo.commit({AMENDMENT: "a", "code.py": "changed"})
    with pytest.raises(Stop, match="differs"):
        repo.check("select")


def test_an_amendment_that_already_stood_at_the_freeze_cannot_be_edited(repo):
    repo.freeze = repo.commit({AMENDMENT: "a"})
    repo.commit({AMENDMENT: "b"})
    with pytest.raises(Stop, match="not an added file"):
        repo.check("select")


def test_the_references_must_be_of_the_inputs_commit(repo):
    repo.inputs()
    repo.manifest(repo.freeze)
    with pytest.raises(Stop, match="inputs commit"):
        repo.check("device")


def test_a_public_rerun_skips_the_check_and_records_the_copys_commit(repo, tmp_path):
    repo.commit({"code.py": "public copy"})
    (repo.path / "stray").write_text("x")
    got = repo.check("score", recheck=True)
    assert got == {"kind": "re-check", "commit": repo.git("rev-parse", "HEAD"), "freeze": None}
    plain = argparse.Namespace(freeze=None, at=None, recheck=True)
    assert rs_common.commit_check("score", plain, tmp_path)["commit"] == "unknown"
    with pytest.raises(Stop, match="give --freeze"):
        rs_common.commit_check("score", argparse.Namespace(freeze=None, at="x", recheck=False), repo.path)


# ---- attempts ---------------------------------------------------------------------------------------------------
def approval(tmp_path: Path, name: str, body: str = "approved") -> str:
    (tmp_path / name).write_text(body)
    return str(tmp_path / name)


def new(tmp_path, step="device", commit="a" * 40, ok=None):
    return rs_common.new_attempt(step, tmp_path / "data" / step, commit, ok)


def test_the_first_attempt_needs_nothing_and_a_complete_one_ends_it(tmp_path):
    first = new(tmp_path)
    assert first.name == "attempt-1" and (first / "commit.txt").read_text() == "a" * 40 + "\n"
    attempt(first)
    with pytest.raises(Stop, match="first complete run is the result"):
        new(tmp_path, ok=approval(tmp_path, "ok", "go"))


def test_a_further_attempt_needs_an_approval_recorded_before_it_starts(tmp_path):
    attempt(new(tmp_path, "score"), "RC=124\n")
    for bad in (None, str(tmp_path / "none"), approval(tmp_path, "empty", " \n")):
        with pytest.raises(Stop, match="approval recorded"):
            new(tmp_path, "score", ok=bad)
    second = new(tmp_path, "score", ok=approval(tmp_path, "one", "rerun once"))
    assert second.name == "attempt-2" and (second / "approval.txt").read_text() == "rerun once"
    attempt(second, "RC=137\n")
    with pytest.raises(Stop, match="used by an earlier attempt"):
        new(tmp_path, "score", ok=approval(tmp_path, "copy", "rerun once"))


@pytest.mark.parametrize("step", ["refs", "device"])
@pytest.mark.parametrize("log", ["RC=124\n", "RC=1\n", "work\n"])
def test_a_second_further_attempt_is_refused_even_with_an_approval(tmp_path, step, log):
    attempt(new(tmp_path, step), log)
    attempt(new(tmp_path, step, ok=approval(tmp_path, "one", "rerun once")), log)
    with pytest.raises(Stop, match="one further attempt"):
        new(tmp_path, step, ok=approval(tmp_path, "two", "another decision"))
    assert not (tmp_path / "data" / step / "attempt-3").exists()


@pytest.mark.parametrize("step", ["select", "score", "wer", "speed"])
def test_the_other_steps_keep_one_decision_for_each_further_attempt(tmp_path, step):
    attempt(new(tmp_path, step), "RC=1\n")
    attempt(new(tmp_path, step, ok=approval(tmp_path, "one", "one")), "RC=1\n")
    assert new(tmp_path, step, ok=approval(tmp_path, "two", "two")).name == "attempt-3"


def test_a_hang_in_the_log_of_an_rc_0_attempt_allows_a_further_device_attempt_only(tmp_path):
    for step in ("refs", "device"):
        attempt(new(tmp_path, step), "NOC0 is hung\nRC=0\n")
    with pytest.raises(Stop, match="first complete run is the result"):
        new(tmp_path, "refs", ok=approval(tmp_path, "ok", "go"))
    assert new(tmp_path, "device", ok=approval(tmp_path, "ok", "go")).name == "attempt-2"


def test_an_attempt_without_a_log_is_not_complete(tmp_path):
    new(tmp_path)
    with pytest.raises(Stop, match="approval recorded"):
        new(tmp_path)


def test_a_further_attempt_runs_at_the_same_commit_except_the_selection(tmp_path):
    for step in ("refs", "device", "score", "wer", "speed"):
        attempt(new(tmp_path, step), "RC=1\n")
        with pytest.raises(Stop, match="same commit"):
            new(tmp_path, step, "b" * 40, approval(tmp_path, f"ok-{step}", step))
    attempt(new(tmp_path, "select"), "RC=3\n")
    assert new(tmp_path, "select", "b" * 40, approval(tmp_path, "parser", "parser fix")).name == "attempt-2"


def test_the_data_folder_is_outside_the_checkout(tmp_path):
    with pytest.raises(Stop, match="inside the checkout"):
        rs_common.new_attempt("device", ROOT / "eval/cache/x", "a" * 40)
    assert not (ROOT / "eval/cache/x").exists()


def test_a_refusal_is_one_stop_line_and_exit_3(capsys):
    def refuse():
        raise Stop("made up")

    with pytest.raises(SystemExit) as e:
        rs_common.run_cli(refuse)
    assert e.value.code == 3 and capsys.readouterr().out == "STOP: made up\n"


# ---- the step scripts -------------------------------------------------------------------------------------------
STUBS = {
    # flock -n -E 75 <lock> <command...>
    "flock": 'echo "flock $1 $2 $3 $4" >> "$CALLS"\n[ -z "$BUSY" ] || exit "$3"\nshift 4\nexec "$@"',
    "systemd-run": ('echo "systemd-run $*" >> "$CALLS"\nprintf "%b" "$WORK_OUT"\n'
                    'for a; do case $a in */memory_events.txt) printf "%b" "$EVENTS" > "$a";; esac; done\n'
                    'exit "${WORK_RC:-0}"'),
    "journalctl": 'printf "%b" "$JOURNAL"',
    "tt-smi": 'echo "tt-smi $*" >> "$CALLS"',
    "timeout": 'shift\nexec "$@"',  # timeout <limit> <command...>, only for the card reset
}


class Steps:
    def __init__(self, tmp_path: Path):
        self.repo = tmp_path / "checkout"
        for name in ("dev", "code"):
            shutil.copytree(ROOT / name, self.repo / name, ignore=shutil.ignore_patterns("__pycache__"))
        (self.repo / "docs").mkdir()
        shutil.copy(ROOT / "docs/GATES_RS.md", self.repo / "docs")
        shutil.copy(ROOT / "docs/primock57_files.tsv", self.repo / "docs")
        shutil.copy(ROOT / "upstream.lock.json", self.repo)
        shutil.copy(ROOT / ".gitignore", self.repo)
        self.git("init", "-q")
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "freeze")
        self.freeze = self.git("rev-parse", "HEAD")
        bin_dir, home = tmp_path / "bin", tmp_path / "home"
        bin_dir.mkdir()
        (home / "tt-metal/python_env/bin").mkdir(parents=True)
        (home / "tt-metal/python_env/bin/activate").write_text("")
        for name, body in {**STUBS, "python": f'exec "{sys.executable}" "$@"'}.items():
            (bin_dir / name).write_text(f"#!/bin/bash\n{body}\n")
            (bin_dir / name).chmod(0o755)
        self.calls = tmp_path / "calls"
        self.data = tmp_path / "data"
        self.env = {"PATH": f"{bin_dir}:{os.environ['PATH']}", "HOME": str(home), "CALLS": str(self.calls),
                    "RS_JOURNAL_WAIT": "0", "BUSY": "", "JOURNAL": "", "EVENTS": "", "WORK_OUT": "", "WORK_RC": "0",
                    "PYTHONDONTWRITEBYTECODE": "1"}

    def git(self, *args):
        return subprocess.run(["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t",
                               "-c", "commit.gpgsign=false", *args], check=True, capture_output=True,
                              text=True).stdout.strip()

    def to_device_commit(self) -> str:
        (self.repo / INPUTS).write_text("inputs")
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "inputs")
        made_at = self.git("rev-parse", "HEAD")
        (self.repo / MANIFEST).parent.mkdir(parents=True)
        (self.repo / MANIFEST).write_text(json.dumps({"port_commit": made_at}))
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "manifest")
        return self.git("rev-parse", "HEAD")

    def run(self, step: str, *args, **env):
        return subprocess.run(["bash", str(self.repo / f"dev/rs_{step}.sh"), *args], capture_output=True, text=True,
                              env={**self.env, **env})

    def device(self, at, *more, **env):
        return self.run("device", "release", "corpus", str(self.data), self.freeze, at, *more, **env)

    def called(self) -> str:
        return self.calls.read_text() if self.calls.exists() else ""


@pytest.fixture
def steps(tmp_path):
    return Steps(tmp_path)


def test_the_device_script_writes_rc_last_under_lock_limit_and_scope(steps):
    at = steps.to_device_commit()
    got = steps.device(at, WORK_OUT="rs001 done\\n")
    assert got.returncode == 0, got.stdout + got.stderr
    folder = steps.data / "device/attempt-1"
    assert (folder / "run.log").read_text() == "rs001 done\nRC=0\n"
    calls = steps.called()
    assert "flock -n -E 75" in calls and ".p150.lock" in calls and "MemoryMax=12G" in calls
    assert "memory.events" in calls and "nice -n 10 timeout -k 60 30m" in calls and "--scope" in calls and "tt-smi" not in calls
    assert (folder / "host_load_start.txt").is_file() and (folder / "host_load_end.txt").is_file()
    again = steps.device(at)
    assert again.returncode == 3 and "first complete run is the result" in again.stderr
    assert not (steps.data / "device/attempt-2").exists()


@pytest.mark.parametrize("env, rc, reset", [
    ({"WORK_RC": "124"}, 124, True),
    ({"WORK_RC": "137"}, 137, True),
    ({"WORK_OUT": "NOC0 is hung\\n"}, 0, True),
    ({"JOURNAL": "x.scope: A process of this unit has been killed by the OOM killer.\\n"}, 0, False),
    ({"EVENTS": "oom 1\\noom_kill 1\\n"}, 0, False),
    ({"WORK_RC": "143", "JOURNAL": "x.scope: Failed with result 'oom-kill'.\\n"}, 143, True),
    ({"WORK_RC": "143", "EVENTS": "oom 1\\noom_kill 1\\n"}, 143, True),
    ({"WORK_RC": "143", "EVENTS": "oom 0\\noom_kill 0\\n"}, 143, False),
    ({"WORK_RC": "1", "WORK_OUT": "Traceback\\n"}, 1, False),
])
def test_the_card_is_reset_only_after_an_infrastructure_fault_and_nothing_is_rerun(steps, env, rc, reset):
    got = steps.device(steps.to_device_commit(), **env)
    assert got.returncode == rc
    assert (steps.data / "device/attempt-1/run.log").read_text().endswith(f"RC={rc}\n")
    assert ("tt-smi -r 0" in steps.called()) is reset
    assert steps.called().count("systemd-run") == 1


def test_the_speed_script_takes_the_card_lock_and_resets_after_a_hang(steps):
    at = steps.to_device_commit()
    got = steps.run("speed", "release", "corpus", str(steps.data), steps.freeze, at, WORK_RC="124")
    assert got.returncode == 124
    calls = steps.called()
    assert ".p150.lock" in calls and "MemoryMax=12G" in calls and "timeout -k 60 30m" in calls
    assert "tt-smi -r 0" in calls


FIGURE = {"rounds": ["made up"]}


@pytest.mark.parametrize("env, code, fault", [
    ({"WORK_OUT": "median total ms 1.5\\nNOC0 is hung\\n"}, 3, "infrastructure"),
    ({"WORK_OUT": "median total ms 1.5\\n", "WORK_RC": "124"}, 124, "infrastructure"),
    ({"WORK_OUT": "median total ms 1.5\\n", "WORK_RC": "1"}, 1, "code"),
    ({"WORK_OUT": "median total ms 1.5\\n"}, 0, None),
    ({"WORK_OUT": "median total ms 1.5\\nTraceback\\n", "EVENTS": "oom_kill 1\\n"}, 0, None),
])
def test_only_a_complete_speed_attempt_gives_a_figure(steps, env, code, fault):
    at = steps.to_device_commit()
    got = steps.run("speed", "release", "corpus", str(steps.data), steps.freeze, at, **env)
    assert got.returncode == code, got.stdout + got.stderr
    folder = steps.data / "speed/attempt-1"
    (folder / "rs_speed.json").write_text(json.dumps(FIGURE))  # the stand-in for the step writes none
    state = json.loads((folder / "state.json").read_text())
    assert state == {"state": "stopped" if fault else "complete", "fault": fault,
                     "traceback": "Traceback" in env["WORK_OUT"],
                     "host_record": ["memory kill"] if "EVENTS" in env else []}
    assert ("median total ms" in got.stdout) is (fault is None)
    assert ("does not count" in got.stdout) is (fault is not None)
    if fault:
        with pytest.raises(Stop, match="does not count"):
            rs_common.speed_figure(folder)
    else:
        assert rs_common.speed_figure(folder) == FIGURE


@pytest.mark.parametrize("state", [None, "", "{}"])
def test_a_speed_attempt_without_a_written_state_gives_no_figure(tmp_path, state):
    (tmp_path / "rs_speed.json").write_text(json.dumps(FIGURE))
    if state is not None:
        (tmp_path / "state.json").write_text(state)
    with pytest.raises(Stop, match="no readable"):
        rs_common.speed_figure(tmp_path)


@pytest.mark.parametrize("step", ["device", "refs"])
def test_a_step_script_refuses_a_second_further_attempt(steps, tmp_path, step):
    if step == "device":
        at = steps.to_device_commit()
    else:
        (steps.repo / INPUTS).write_text("inputs")
        steps.git("add", "-A")
        steps.git("commit", "-q", "-m", "inputs")
        at = steps.git("rev-parse", "HEAD")
    args = (step, "release", "corpus", str(steps.data), steps.freeze, at)
    assert steps.run(*args, WORK_RC="124").returncode == 124
    assert steps.run(*args, approval(tmp_path, "one", "one"), WORK_RC="124").returncode == 124
    third = steps.run(*args, approval(tmp_path, "two", "two"))
    assert third.returncode == 3 and "one further attempt" in third.stderr
    assert not (steps.data / step / "attempt-3").exists() and steps.called().count("systemd-run") == 2


def test_a_busy_card_is_exit_75_and_no_attempt(steps):
    got = steps.device(steps.to_device_commit(), BUSY="1")
    assert got.returncode == 75 and not (steps.data / "device").exists()


def test_a_refused_commit_check_makes_no_attempt(steps):
    got = steps.device(steps.freeze)
    assert got.returncode == 3 and "STOP:" in got.stderr
    assert not (steps.data / "device").exists() and "systemd-run" not in steps.called()


def test_a_further_device_attempt_takes_the_approval_file(steps, tmp_path):
    at = steps.to_device_commit()
    assert steps.device(at, WORK_RC="124").returncode == 124
    refused = steps.device(at)
    assert refused.returncode == 3 and "approval" in refused.stderr
    assert steps.device(at, approval(tmp_path, "ok")).returncode == 0
    assert (steps.data / "device/attempt-2/approval.txt").read_text() == "approved"
    assert (steps.data / "device/attempt-1/run.log").read_text() == "RC=124\n"


def test_the_reference_script_takes_the_ram_lock_and_writes_the_manifest_only_after_exit_0(steps):
    (steps.repo / INPUTS).write_text("inputs")
    steps.git("add", "-A")
    steps.git("commit", "-q", "-m", "inputs")
    at = steps.git("rev-parse", "HEAD")
    args = ("release", "corpus", str(steps.data), steps.freeze, at)
    got = steps.run("refs", *args, WORK_RC="137")
    assert got.returncode == 137 and not (steps.data / "refs/attempt-1/manifest.log").exists()
    assert ".ram.lock" in steps.called() and "MemoryMax=16G" in steps.called() and "timeout -k 60 2h" in steps.called()
    busy = steps.run("refs", *args, BUSY="1")
    assert busy.returncode == 75


def test_the_selection_script_stops_on_a_corpus_that_is_not_there(steps, tmp_path):
    got = steps.run("select", str(tmp_path / "no-corpus"), str(steps.data), steps.freeze, steps.freeze)
    log = (steps.data / "select/attempt-1/run.log").read_text()
    assert got.returncode == 1 or got.returncode == 3
    assert "STOP:" in log and log.endswith(f"RC={got.returncode}\n")
    assert not (steps.repo / INPUTS).exists()


def test_the_score_script_needs_a_device_attempt(steps):
    at = steps.to_device_commit()
    for step in ("score", "wer"):
        got = steps.run(step, "release", "corpus", str(steps.data), steps.freeze, at)
        assert got.returncode != 0 and not (steps.data / step).exists()


def test_the_score_script_keeps_a_folder_for_each_device_attempt(steps):
    at = steps.to_device_commit()
    attempt(steps.data / "device/attempt-1", "RC=124\n")
    got = steps.run("score", "release", "corpus", str(steps.data), steps.freeze, at)
    log = steps.data / "score/device-1/attempt-1/run.log"
    assert got.returncode != 0 and log.read_text().endswith(f"RC={got.returncode}\n")
    assert json.loads((log.parent / "rs_state.json").read_text())["state"] == "stopped"


def test_a_device_attempt_that_may_still_run_is_not_scored(steps):
    at = steps.to_device_commit()
    attempt(steps.data / "device/attempt-1", "rs001 done\n")
    args = ("release", "corpus", str(steps.data), steps.freeze, at)
    got = steps.run("score", *args, BUSY="1")
    assert got.returncode == 75 and not (steps.data / "score").exists()
    steps.run("score", *args)  # the lock is free: the attempt is dead and is scored as stopped
    assert json.loads((steps.data / "score/device-1/attempt-1/rs_state.json").read_text())["state"] == "stopped"


def test_a_rerun_from_a_public_copy_runs_without_commits(steps):
    (steps.repo / "stray").write_text("x")
    got = steps.run("device", "release", "corpus", str(steps.data), "--recheck")
    assert got.returncode == 0, got.stdout + got.stderr
    assert (steps.data / "device/attempt-1/commit.txt").read_text().strip() == steps.freeze


def test_every_step_script_sets_the_two_shell_options():
    for name in ("select", "refs", "device", "score", "wer", "speed"):
        body = (ROOT / f"dev/rs_{name}.sh").read_text()
        assert "\nset -eo pipefail\nset -o noclobber\n" in body
        assert subprocess.run(["bash", "-n", str(ROOT / f"dev/rs_{name}.sh")]).returncode == 0


# ---- reference, device and speed steps --------------------------------------------------------------------------
@pytest.fixture
def reg(tmp_path, monkeypatch):
    corpus = small_corpus(tmp_path, monkeypatch)
    return corpus, record_inputs(corpus)


class Traced:
    def __init__(self, outputs: list, hang_at: int):
        self.outputs, self.hang_at, self.n = outputs, hang_at, 0

    def run(self, wave):
        if self.n == self.hang_at:
            raise TimeoutError("made-up hang")
        self.n += 1
        return self.outputs[self.n - 1]


def test_a_hang_keeps_every_item_already_finished(reg, tmp_path):
    corpus, r = reg
    made = made_outputs(r, 0.0, 1)
    with pytest.raises(TimeoutError):
        rs_device.run_items(Traced(list(made.values()), 2), corpus.folder, r, tmp_path / "out")
    assert list(gate_rs.read_listed(tmp_path / "out")) == ["rs001", "rs002"]
    assert set(gate_rs.load_device(tmp_path / "out", r)["rs002"]) == set(gate_rs.OUTPUTS)


def test_the_manifest_step_needs_a_complete_reference_attempt(reg, tmp_path):
    _, r = reg
    out = attempt(tmp_path / "attempt-1", "RC=137\n")
    with pytest.raises(Stop, match="did not end with exit 0"):
        rs_refs.manifest(out)
    attempt(out, "NOC0 is hung\nRC=0\n")
    host = {"torch": "2.11.0+cpu", "aten_cpu_capability": "AVX2", "torch_threads": 8, "env": {}}
    host["env"] = dict(rs_refs.refmanifest.CANONICAL_ENV)
    (out / "facts.json").write_text(json.dumps({"commit": "e" * 40, "host": host}))
    for role in ("fp32", "bf16"):
        for item, o in made_outputs(r, 0.0, 1).items():
            gate_rs.write_item(out / role, item, o)
    rs_refs.manifest(out)
    doc = json.loads((out / gate_rs.MANIFEST_NAME).read_text())
    assert doc["port_commit"] == "e" * 40 and len(doc["entries"]) == 2 * len(r) * 6


def test_the_reference_step_stops_off_the_canonical_environment(tmp_path, monkeypatch):
    monkeypatch.setattr(rs_refs, "check_weights", lambda release: "rev")
    monkeypatch.setattr(rs_refs.refmanifest, "host_env", lambda: {"deviations": ["torch_threads=4"]})
    with pytest.raises(Stop, match="canonical"):
        rs_refs.run("release", "corpus", tmp_path, {})
    assert list(tmp_path.iterdir()) == []


def test_the_reference_facts_record_the_transformers_version(reg, tmp_path, monkeypatch):
    import transformers

    corpus, r = reg
    made = made_outputs(r, 0.0, 1)
    monkeypatch.setattr(rs_refs, "check_weights", lambda release: "rev")
    monkeypatch.setattr(rs_refs.refmanifest, "host_env", lambda: {"deviations": []})
    monkeypatch.setattr(rs_refs.upstream, "load", lambda release, dtype: (None, None))
    items = iter(2 * list(made.values()))
    monkeypatch.setattr(rs_refs.upstream, "run_chunk", lambda fe, model, wave: (None, next(items)))
    (tmp_path / "out").mkdir()
    rs_refs.run("release", corpus.folder, tmp_path / "out", {})
    assert json.loads((tmp_path / "out/facts.json").read_text())["transformers"] == transformers.__version__


def test_the_device_facts_record_the_transformers_version(tmp_path, monkeypatch):
    import transformers

    ttnn = type(sys)("ttnn")
    ttnn.open_device = lambda **kwargs: None
    ttnn.close_device = lambda device: None
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    monkeypatch.setattr(rs_device, "check_weights", lambda release: "rev")
    monkeypatch.setattr(rs_device.gate_rs, "registry", dict)
    monkeypatch.setattr(rs_device, "load_release", lambda release: None)
    monkeypatch.setattr(rs_device, "TtMedAsr", lambda *args: None)
    monkeypatch.setattr(rs_device, "TracedMedAsr", lambda *args, **kwargs: argparse.Namespace(release=lambda: None))
    rs_device.run("release", "corpus", tmp_path, {})
    assert json.loads((tmp_path / "facts.json").read_text())["transformers"] == transformers.__version__


def test_the_release_settings_and_weights_are_checked_first(tmp_path, monkeypatch):
    monkeypatch.setattr(rs_refs, "check_release", lambda path: ["vocab_size: 3"])
    with pytest.raises(Stop, match="vocab_size"):
        rs_refs.check_weights(tmp_path)
    monkeypatch.setattr(rs_refs, "check_release", lambda path: [])
    (tmp_path / "model.safetensors").write_bytes(b"other")
    with pytest.raises(Stop, match="pinned release"):
        rs_refs.check_weights(tmp_path)


def test_the_load_label(tmp_path):
    assert rs_speed.load_label(1.49, False) == "quiet"
    assert rs_speed.load_label(1.5, False) == rs_speed.load_label(0.1, True) == "not quiet"
    lock = tmp_path / ".ram.lock"
    assert not rs_speed.ram_lock_held(lock)
    with open(lock, "w") as f:
        assert not rs_speed.ram_lock_held(lock)
        fcntl.flock(f, fcntl.LOCK_EX)
        assert rs_speed.ram_lock_held(lock)


def test_the_speed_step_runs_only_after_the_score(tmp_path):
    attempt(tmp_path / "device/attempt-1")
    ttnn = type(sys)("ttnn")
    sys.modules["ttnn"] = ttnn
    try:
        with pytest.raises(Stop, match="no written verdict"):
            rs_speed.run("release", "corpus", tmp_path, tmp_path, {})
    finally:
        del sys.modules["ttnn"]
