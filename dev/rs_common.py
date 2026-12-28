"""What every step of the real-speech gate shares (docs/GATES_RS.md): the commit check, the attempt folders of
section 9 and the check of a written verdict.

    python dev/rs_common.py check <step> (--freeze F --at C | --recheck)
    python dev/rs_common.py new <step> <step folder> <commit> [<approval file>]     prints the new attempt folder
    python dev/rs_common.py fault <step> <attempt folder>                          prints the kind of stop, or ok
    python dev/rs_common.py state <step> <attempt folder>                          writes state.json, prints the state
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from tt_medasr import gate_rs
from tt_medasr.gate_rs import Stop

ROOT = Path(__file__).resolve().parents[1]
GATE_TEXT = "docs/GATES_RS.md"
INPUTS = "docs/GATES_RS_INPUTS.md"
AMENDMENT = "docs/GATES_RS_AMENDMENT_1.md"
PARSER_FILES = ("code/tt_medasr/textgrid.py", "code/tt_medasr/tests/test_textgrid_host.py")
STEP_FILES = {"select": [], "refs": [INPUTS]}  # every later step: the inputs record and the manifest
for _step in ("device", "score", "wer", "speed"):
    STEP_FILES[_step] = [INPUTS, gate_rs.MANIFEST_PATH]
SAME_COMMIT_STEPS = ("refs", "device", "score", "wer", "speed")  # a parser fix moves the commit of "select" only
ONE_FURTHER_ATTEMPT = ("refs", "device")  # one rerun of the device step, one restart of the reference step
GATE_VERDICTS = ("PASS", "FAIL", "INCONCLUSIVE", "NO-DATA")


def git(root: Path, *args) -> str:
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout


def commit_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--freeze")
    parser.add_argument("--at")
    parser.add_argument("--recheck", action="store_true")


def commit_check(step: str, args, root: Path = ROOT) -> dict:
    """{"kind", "commit", "freeze"}. A registered step runs from a clean checkout, at the commit it is given, which
    differs from the freeze commit only by the files the gate names. A re-check (a rerun from a public copy) skips
    that and records the copy's own commit."""
    if args.recheck:
        try:
            head = git(root, "rev-parse", "HEAD").strip()
        except (subprocess.CalledProcessError, OSError):
            head = "unknown"
        return {"kind": "re-check", "commit": head, "freeze": None}
    if not args.freeze or not args.at:
        raise Stop("give --freeze and --at, or --recheck")
    try:
        head, at, freeze = (git(root, "rev-parse", "--verify", f"{c}^{{commit}}").strip()
                            for c in ("HEAD", args.at, args.freeze))
        if head != at:
            raise Stop(f"the checkout is at {head}, this step runs at {at}")
        if git(root, "status", "--porcelain", "--untracked-files=normal").strip():
            raise Stop("the checkout is not clean")
        git(root, "merge-base", "--is-ancestor", freeze, head)
        git(root, "cat-file", "-e", f"{freeze}:{GATE_TEXT}")
        diff = _diff(root, freeze, head)
        if AMENDMENT in diff:
            _check_amendment(root, freeze, head)
    except subprocess.CalledProcessError as e:
        raise Stop(f"commit check: git {e.cmd[3]} failed; the freeze commit must be an ancestor that holds the "
                   "gate text") from e
    if AMENDMENT in diff:
        if diff.pop(AMENDMENT) != "A":
            raise Stop(f"{AMENDMENT} is not an added file")
        for name in PARSER_FILES:
            diff.pop(name, None)
    if diff != {name: "A" for name in STEP_FILES[step]}:
        raise Stop(f"step {step}: the checkout differs from the freeze commit by {diff}")
    if gate_rs.MANIFEST_PATH in diff:
        made_at = json.loads((root / gate_rs.MANIFEST_PATH).read_text())["port_commit"]
        if _diff(root, made_at, head) != {gate_rs.MANIFEST_PATH: "A"}:
            raise Stop("the references were not made at the inputs commit")
    return {"kind": "registered", "commit": head, "freeze": freeze}


def _check_amendment(root: Path, freeze: str, head: str) -> None:
    """One parser fix, in one commit, made before the inputs commit."""
    fixes = git(root, "log", "--format=%H", f"{freeze}..{head}", "--", AMENDMENT, *PARSER_FILES).split()
    if len(fixes) != 1:
        raise Stop(f"a parser fix is allowed once: {len(fixes)} commits touch the parser or the amendment")
    inputs = git(root, "log", "--format=%H", "--diff-filter=A", f"{freeze}..{head}", "--", INPUTS).split()
    if inputs and fixes[0] not in git(root, "rev-list", inputs[-1]).split():
        raise Stop("the amendment commit does not come before the inputs commit")


def _diff(root: Path, a: str, b: str) -> dict[str, str]:
    out = git(root, "diff", "--name-status", "--no-renames", "-z", a, b).split("\0")
    return dict(zip(out[1::2], out[0::2]))


def new_attempt(step: str, step_dir: str | Path, commit: str, approval: str | None = None,
                root: Path = ROOT) -> Path:
    """<step folder>/attempt-<n>, a new folder. The first needs nothing. A further one is refused after a complete
    attempt, needs an approval written before it starts (copied in, never used twice) and, except for the selection,
    the commit of the attempt before. The reference and device steps get one further attempt and no more."""
    step_dir = Path(step_dir).resolve()
    if step_dir.is_relative_to(root.resolve()):
        raise Stop("the data folder is inside the checkout")
    previous = gate_rs.last_attempt(step_dir)
    digest = None
    if previous:
        if gate_rs.attempt_fault(previous, step) is None:
            raise Stop(f"{previous.name} is complete: the first complete run is the result")
        if step in ONE_FURTHER_ATTEMPT and int(previous.name.split("-")[1]) >= 2:
            raise Stop(f"the {step} step has had its one further attempt")
        if not approval or not Path(approval).is_file() or not Path(approval).read_text().strip():
            raise Stop("a further attempt needs an approval recorded before it starts (a file)")
        digest = hashlib.sha256(Path(approval).read_bytes()).hexdigest()
        if digest in {hashlib.sha256(p.read_bytes()).hexdigest() for p in step_dir.glob("attempt-*/approval.txt")}:
            raise Stop("this approval was used by an earlier attempt")
        if step in SAME_COMMIT_STEPS and (previous / "commit.txt").read_text().strip() != commit:
            raise Stop("a further attempt runs at the same commit")
    folder = step_dir / f"attempt-{int(previous.name.split('-')[1]) + 1 if previous else 1}"
    folder.mkdir(parents=True)
    (folder / "commit.txt").write_text(commit + "\n")
    if digest:
        shutil.copyfile(approval, folder / "approval.txt")
    return folder


def write_state(attempt: str | Path, step: str) -> str:
    """<attempt folder>/state.json, written once; returns "complete" or "stopped"."""
    state, traceback, host = gate_rs.run_state(attempt, step)
    with open(Path(attempt) / "state.json", "x") as f:
        json.dump({"state": state, "fault": gate_rs.attempt_fault(attempt, step), "traceback": traceback,
                   "host_record": host}, f, indent=1)
    return state


def speed_figure(attempt: str | Path) -> dict:
    """rs_speed.json of a speed attempt. The only way a record takes a speed figure: Stop unless state.json of the
    attempt says "complete"."""
    attempt = Path(attempt)
    try:
        if json.loads((attempt / "state.json").read_text())["state"] != "complete":
            raise Stop(f"{attempt.name} is stopped: its speed figure does not count")
        return json.loads((attempt / "rs_speed.json").read_text())
    except (OSError, ValueError, KeyError) as e:
        raise Stop(f"{attempt.name}: no readable state.json and rs_speed.json") from e


def device_attempt(run: str | Path) -> Path:
    attempt = gate_rs.last_attempt(Path(run) / "device")
    if attempt is None:
        raise Stop("there is no device attempt")
    return attempt


def read_verdict(run: str | Path, *, gate_only: bool = True) -> tuple[dict, str]:
    """(rs_verdict.json, its sha256) of the score of the last device attempt. Stop unless
    the file exists, has the recorded sha256 and, with `gate_only`, holds a gate verdict (a stopped run has none)."""
    attempt = device_attempt(run)
    n = attempt.name.split("-")[1]
    score = gate_rs.last_attempt(Path(run) / "score" / f"device-{n}")
    path = score / "rs_verdict.json" if score else None
    if path is None or not path.is_file() or not (score / "rs_verdict.json.sha256").is_file():
        raise Stop("no written verdict for the last device attempt")
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if (score / "rs_verdict.json.sha256").read_text().split()[:1] != [digest]:
        raise Stop("rs_verdict.json does not have the recorded sha256")
    doc = json.loads(data)
    if doc.get("device_attempt") != attempt.name:
        raise Stop("the verdict is of another device attempt")
    allowed = GATE_VERDICTS if gate_only else GATE_VERDICTS + (gate_rs.STOPPED,)
    if doc.get("verdict") not in allowed:
        raise Stop(f"the run holds no gate verdict: {doc.get('verdict')!r}")
    return doc, digest


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check")
    check.add_argument("step", choices=sorted(STEP_FILES))
    commit_args(check)
    new = sub.add_parser("new")
    for name in ("step", "step_dir", "commit"):
        new.add_argument(name)
    new.add_argument("approval", nargs="?")
    for command in ("fault", "state"):
        of_attempt = sub.add_parser(command)
        for name in ("step", "attempt"):
            of_attempt.add_argument(name)
    args = parser.parse_args(argv)
    if args.command == "check":
        print(commit_check(args.step, args)["commit"])
    elif args.command == "new":
        print(new_attempt(args.step, args.step_dir, args.commit, args.approval))
    elif args.command == "state":
        print(write_state(args.attempt, args.step))
    else:
        print(gate_rs.attempt_fault(args.attempt, args.step) or "ok")


def run_cli(function) -> None:
    """Run an entry point; a refusal or a stop ends with one STOP line and exit status 3."""
    try:
        function()
    except Stop as e:
        print(f"STOP: {e}", flush=True)
        raise SystemExit(3)


if __name__ == "__main__":
    run_cli(main)
