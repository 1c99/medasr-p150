"""The refusals of dev/score.py and dev/compare_scores.py, one test or case per check. Synthetic files only."""

import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest
import torch

from tt_medasr import gate
from tt_medasr._vendor.tt_med_common import refmanifest

from . import test_gate_host
from .test_gate_host import _manifest, _run, audio  # noqa: F401  (audio is a fixture)

ROOT = Path(__file__).resolve().parents[3]


def _tool(name):
    spec = importlib.util.spec_from_file_location(f"dev_{name}", ROOT / "dev" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


score, compare = _tool("score"), _tool("compare_scores")


@pytest.fixture(autouse=True)
def small(monkeypatch):
    """Short recordings and narrow outputs: the checks here are about which files are read, not about their size."""
    monkeypatch.setattr(test_gate_host, "N", 4000)
    for output in gate.OUTPUTS:
        monkeypatch.setitem(gate.WIDTH, output, 16)


def _entry(path):
    return {"sha256": refmanifest.file_sha256(path)}


class Files:
    """A synthetic M3 folder: references, their manifest, a device file and the artifact record of all of them."""

    def __init__(self, tmp_path, audio_dir):
        self.root, self.audio, self.out = tmp_path / "refs", audio_dir, tmp_path / "score.json"
        self.doc = _manifest(self.root, _run(0.0, 1), _run(0.01, 2))
        self.manifest, self.device = self.root / "reference_manifest.v2.json", self.root / "m3_device.pt"
        self.artifacts = tmp_path / "artifacts.json"
        torch.save({"outputs": _run(0.008, 3), "facts": {}}, self.device)
        self.write_manifest()
        self.write_artifacts()

    def write_manifest(self):
        self.manifest.write_text(json.dumps(self.doc))

    def write_artifacts(self):
        names = [e["path"] for e in self.doc["entries"]] + [self.manifest.name, self.device.name]
        self.artifacts.write_text(json.dumps({n: _entry(self.root / n) for n in names}))

    def score(self):
        return score.main("release", self.audio, self.root, self.device, self.out, self.artifacts)


@pytest.fixture
def files(tmp_path, audio, monkeypatch):  # noqa: F811
    monkeypatch.setattr(score, "score_commit", lambda: "c" * 40)  # the tree may be dirty while the tests run
    return Files(tmp_path, audio)


def _refused(files, monkeypatch, match):
    monkeypatch.setattr(gate, "score", lambda *a: pytest.fail("gate.score was reached"))
    with pytest.raises(ValueError, match=match):
        files.score()
    assert not files.out.exists()


def test_recorded_files_are_scored(files):
    assert files.score() == 0
    report = json.loads(files.out.read_text())
    assert report["verdict"] == "PASS" and len(report["rows"]) == len(gate.ROWS) and report["per_item"]
    bound = report["binding"]
    assert bound["kind"] == "re-check" and bound["score_commit"] == "c" * 40
    assert bound["scored_at"].endswith("+00:00") and len(bound["reference_files_sha256"]) == len(files.doc["entries"])


def test_per_item_numbers_come_from_the_manifest_paths(files):
    assert files.score() == 0
    before = json.loads(files.out.read_text())["per_item"]
    for e in files.doc["entries"]:
        (files.root / e["path"]).rename(files.root / f"moved_{e['path']}")
        e["path"] = f"moved_{e['path']}"
        torch.save(torch.zeros(1), files.root / e["path"].removeprefix("moved_"))  # a decoy under the old name
    files.write_manifest()
    files.write_artifacts()
    assert files.score() == 0
    assert json.loads(files.out.read_text())["per_item"] == before


def test_wrong_manifest_is_refused(files, monkeypatch):
    files.manifest.write_bytes(files.manifest.read_bytes() + b"\n")
    _refused(files, monkeypatch, "reference_manifest")


def test_wrong_device_file_is_refused(files, monkeypatch):
    torch.save({"outputs": _run(0.008, 4), "facts": {}}, files.device)
    _refused(files, monkeypatch, "m3_device")


def test_swapped_reference_with_a_rewritten_manifest_is_refused(files, monkeypatch):
    e = files.doc["entries"][0]
    value = torch.load(files.root / e["path"], weights_only=True) + 1
    torch.save(value, files.root / e["path"])
    e.update(sha256=refmanifest.file_sha256(files.root / e["path"]), bytes=(files.root / e["path"]).stat().st_size,
             tensor_sha256=refmanifest.tensor_sha256(value))
    files.write_manifest()  # consistent in itself, but not the recorded manifest
    _refused(files, monkeypatch, "reference_manifest")


def test_changed_reference_is_refused_before_scoring(files, monkeypatch):
    e = files.doc["entries"][0]
    torch.save(torch.load(files.root / e["path"], weights_only=True) + 1, files.root / e["path"])
    _refused(files, monkeypatch, "not the file of the manifest")


def test_reference_of_another_size_than_the_manifest_says_is_refused(files, monkeypatch):
    files.doc["entries"][0]["bytes"] += 1
    files.write_manifest()
    files.write_artifacts()
    _refused(files, monkeypatch, "not the file of the manifest")


def test_reported_numbers_refuse_an_unusable_reference(files):
    torch.save(torch.zeros(1), files.root / files.doc["entries"][0]["path"])
    with pytest.raises(ValueError, match="checksum_mismatch"):
        score.reference_runs(files.root, files.doc, sum(gate.expected(gate.verify_inputs(files.audio)).values()))


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A real git repository with a tool, a document and a record, standing in for the port."""
    root = (tmp_path / "repo").resolve()
    for name in ("dev/tool.py", "docs/inputs.md", score.ARTIFACTS):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("committed\n")
    who = ["-c", "user.name=1c99", "-c", "user.email=1c99@users.noreply.github.com", "-c", "commit.gpgsign=false"]
    for args in (["init", "-q"], ["add", "."], [*who, "commit", "-q", "--no-verify", "-m", "x"]):
        subprocess.run(["git", "-C", str(root), *args], check=True)
    monkeypatch.setattr(score, "ROOT", root)
    return root


@pytest.mark.parametrize("name", ["dev/tool.py", "docs/inputs.md", score.ARTIFACTS])
def test_dirty_tree_is_refused(repo, name):
    head = score.score_commit()
    assert len(head) == 40
    (repo / "untracked.txt").write_text("x")
    assert score.score_commit() == head
    (repo / name).write_text("changed\n")
    with pytest.raises(ValueError, match="uncommitted"):
        score.score_commit()


def test_default_record_is_the_committed_one(repo):
    (repo / score.ARTIFACTS).write_text("changed\n")
    assert score.read_record() == (score.ARTIFACTS, b"committed\n")
    assert score.read_record(repo / score.ARTIFACTS) == (score.ARTIFACTS, b"changed\n")


class Compared:
    """A scored synthetic folder, the same score without its binding as the result on record, and compare_scores."""

    def __init__(self, files):
        assert files.score() == 0
        self.files, self.report = files, json.loads(files.out.read_text())
        self.on_record = files.root.parent / "recorded.json"
        self.on_record.write_text(json.dumps({k: v for k, v in self.report.items() if k != "binding"}))

    def __call__(self, change=lambda report: None, *flags):
        report = json.loads(json.dumps(self.report))
        change(report)
        self.files.out.write_text(json.dumps(report))
        return compare.main(self.on_record, self.files.out, self.files.artifacts, self.files.manifest, *flags)

    def edit_record(self, change):
        """Change the artifact record and name the changed one in the binding, so only its content is at issue."""
        art = json.loads(self.files.artifacts.read_text())
        change(art)
        self.files.artifacts.write_text(json.dumps(art))
        digest = hashlib.sha256(self.files.artifacts.read_bytes()).hexdigest()
        self.report["binding"]["artifacts_sha256"] = digest


@pytest.fixture
def compared(files):
    return Compared(files)


def test_score_names_its_record(compared):
    bound = compared.report["binding"]
    assert bound["artifacts_path"] == compared.files.artifacts.name
    assert bound["artifacts_sha256"] == refmanifest.file_sha256(compared.files.artifacts)
    assert compared() == 0


@pytest.mark.parametrize("change", [
    lambda r: r["rows"][0].update(d_device=r["rows"][0]["d_device"] * (1 + 2**-52) + 1e-18),
    lambda r: r.update(verdict="FAIL"),
], ids=["value", "verdict"])
def test_compare_wants_equal_values(compared, change):
    assert compared(change) == 1


@pytest.mark.parametrize("name", ["ref_fp32_sub.pt", "ref_bf16_logits.pt"])
def test_compare_wants_the_recorded_reference_hashes(compared, name):
    assert compared(lambda r: r["binding"]["reference_files_sha256"].update({name: "0" * 64})) == 1


def test_compare_wants_the_recorded_device_hash(compared):
    compared.edit_record(lambda art: art["m3_device.pt"].update(sha256="0" * 64))
    assert compared() == 1


def test_compare_wants_the_committed_manifest(compared):
    compared.files.manifest.write_bytes(compared.files.manifest.read_bytes() + b"\n")
    assert compared() == 1


@pytest.mark.parametrize("change, message", [
    (lambda r: r["binding"]["reference_files_sha256"].pop("ref_bf16_logits.pt"),
     "missing from the binding: ref_bf16_logits.pt"),
    (lambda r: r["binding"]["reference_files_sha256"].update({"ref_extra.pt": "0" * 64}),
     "not in the manifest or not in the record: ref_extra.pt"),
], ids=["missing", "extra"])
def test_compare_wants_exactly_the_reference_files(compared, capsys, change, message):
    assert compared(change) == 1
    assert message in capsys.readouterr().out


def test_compare_counts_the_references_of_the_record(compared, capsys):
    compared.edit_record(lambda art: art.update({"ref_extra.pt": {"sha256": "0" * 64}}))
    assert compared() == 1
    assert "missing from the binding: ref_extra.pt" in capsys.readouterr().out
    compared.edit_record(lambda art: [art.pop("ref_extra.pt"), art.pop("ref_fp32_sub.pt")])
    assert compared() == 1
    assert "not in the manifest or not in the record: ref_fp32_sub.pt" in capsys.readouterr().out


@pytest.mark.parametrize("field, value", [
    ("kind", None), ("kind", "result on record"), ("score_commit", None), ("score_commit", "HEAD"),
    ("scored_at", None), ("scored_at", "today"), ("artifacts_path", None), ("artifacts_path", "other.json"),
    ("artifacts_sha256", None), ("artifacts_sha256", "0" * 64),
])
def test_compare_wants_the_labels(compared, field, value):
    def change(report):
        if value is None:
            del report["binding"][field]
        else:
            report["binding"][field] = value

    assert compared(change) == 1


def test_a_score_without_record_fields_needs_the_flag(compared):
    def unnamed(report):
        del report["binding"]["artifacts_path"], report["binding"]["artifacts_sha256"]

    assert compared(unnamed) == 1
    assert compared(unnamed, "--record-not-named") == 0
    assert compared(lambda r: r["binding"].update(artifacts_sha256="0" * 64), "--record-not-named") == 1
