"""M3, step 3: gate.score and gate.verdict on the saved device run, plus the reported (not gated) numbers of
docs/GATES.md 6.1: per-item metrics, the three transcripts and their word error rate against the dictated text.

    python dev/score.py <release> <gate audio folder> <refs folder> <device.pt> <out.json> [<m3_artifacts.json>]

Nothing is scored unless the reference manifest and the device file have the sha256 recorded in m3_artifacts.json
(default: the one committed at HEAD, read through git; another run names its own record file as the sixth argument),
and unless no tracked file has uncommitted changes. The output is marked as a re-check, with the commit of this tool,
the time, and the record's name and sha256: the result on record is the committed m3_score.json.
"""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

import torch

from tt_medasr import gate, samples, text
from tt_medasr._vendor.tt_med_common import metrics, refmanifest

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = f"packaging/evidence/p150/{refmanifest.HOST_LABEL}/m3_artifacts.json"  # from the repository root


def per_item(runs: dict[str, dict], frames: dict) -> dict:
    """{item: {row: device value}} and bf16's, from the pooled tensors of each run."""
    out, at = {}, 0
    spans: dict[str, list[int]] = {}
    for (item, _), t in frames.items():
        spans.setdefault(item, [at, at])
        at += t
        spans[item][1] = at
    for item, (a, b) in spans.items():
        out[item] = {}
        for who in ("device", "bf16"):
            rows = {}
            for o in gate.OUTPUTS:
                r, x = runs["fp32"][o][a:b], runs[who][o][a:b]
                rows[f"{o}_pcc"], rows[f"{o}_nrmse"] = float(metrics.pcc(r, x)), float(metrics.nrmse(r, x))
            rows["frames_agreement"] = gate.frames_agreement(runs["fp32"]["logits"][a:b], runs[who]["logits"][a:b])
            out[item][who] = rows
    return out


def recorded(name: str, data: bytes, artifacts: dict) -> str:
    """sha256 of `data`; ValueError unless it is the one the artifact record holds for `name`."""
    digest = hashlib.sha256(data).hexdigest()
    if digest != artifacts[name]["sha256"]:
        raise ValueError(f"{name}: sha256 {digest} is not the recorded one")
    return digest


def git(*args) -> bytes:
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True).stdout


def score_commit() -> str:
    """The git commit of this tool; ValueError when any tracked file has uncommitted changes (the run also reads
    files outside dev/ and code/)."""
    if git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("uncommitted changes to tracked files: the commit would not name what ran")
    return git("rev-parse", "HEAD").decode().strip()


def read_record(artifacts=None) -> tuple[str, bytes]:
    """(name, bytes) of the artifact record. The default is the one committed at HEAD, not the working-tree file.
    The name is the path from the repository root; only the file name for a record outside it."""
    if artifacts is None:
        return ARTIFACTS, git("show", f"HEAD:{ARTIFACTS}")
    path = Path(artifacts).resolve()
    name = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name
    return name, path.read_bytes()


def reference_runs(refs: str, manifest: dict, total: int) -> dict:
    """The pooled fp32 and bf16 tensors as the gate reads them: manifest paths, file and tensor hashes checked."""
    runs = {}
    for role in ("fp32", "bf16"):
        runs[role] = {}
        for o in gate.OUTPUTS:
            ref, value = gate._reference(manifest, Path(refs), role, o, total)
            if value is None:
                raise ValueError(f"reference {role} {o}: {ref.status}")
            runs[role][o] = value
    return runs


def binding(refs: str, manifest: dict, manifest_bytes: bytes) -> dict:
    """sha256 of the manifest and of every reference file it lists, each file checked against its manifest entry
    before anything is scored."""
    files = {}
    for e in manifest["entries"]:
        path = Path(refs) / e["path"]
        digest = refmanifest.file_sha256(path)
        if (digest, path.stat().st_size) != (e["sha256"], e["bytes"]):
            raise ValueError(f"{e['path']}: not the file of the manifest")
        files[e["path"]] = digest
    return {"manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(), "reference_files_sha256": files}


def main(release, audio_dir, refs, device_pt, out_path, artifacts=None) -> int:
    record_name, record_bytes = read_record(artifacts)
    art = json.loads(record_bytes)
    manifest_bytes = (Path(refs) / "reference_manifest.v2.json").read_bytes()
    recorded("reference_manifest.v2.json", manifest_bytes, art)
    device_bytes = Path(device_pt).read_bytes()  # read once: the bytes hashed are the bytes loaded
    device_sha256 = recorded("m3_device.pt", device_bytes, art)
    manifest = json.loads(manifest_bytes)
    bound = {"kind": "re-check", "score_commit": score_commit(),
             "scored_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
             "artifacts_path": record_name, "artifacts_sha256": hashlib.sha256(record_bytes).hexdigest(),
             **binding(refs, manifest, manifest_bytes)}
    saved = torch.load(io.BytesIO(device_bytes), weights_only=True)
    results = gate.score(refs, manifest, saved["outputs"], audio_dir, release)
    verdict = gate.verdict(results)
    report = {"verdict": verdict, "device_run": saved["facts"], "reference_host": manifest["host"],
              "reference_commit": manifest["port_commit"],
              "device_file_sha256": device_sha256, "binding": bound,
              "rows": [dataclasses.asdict(r) for r in results]}
    for r in results:
        print(f"{r.key:18s} {r.verdict:12s} d_dev {r.d_device} e_ref {r.e_ref} bound {r.bound}")
    print("VERDICT", verdict)
    Path(out_path).write_text(json.dumps(report, indent=1) + "\n")

    n_samples = gate.verify_inputs(audio_dir)
    frames = gate.expected(n_samples)
    decode = gate.load_decoder(release)
    runs = reference_runs(refs, manifest, sum(frames.values()))
    runs["device"] = {o: gate.pool(saved["outputs"], frames, o) for o in gate.OUTPUTS}
    words = {who: gate.transcripts(runs[who]["logits"], n_samples, decode) for who in runs}
    dictated = [i.text for i in samples.GATE_ITEMS]
    report["per_item"] = per_item(runs, frames)
    report["transcripts"] = {who: dict(zip(gate.items(), t)) for who, t in words.items()}
    report["wer_vs_dictated_text"] = {who: text.wer(dictated, t) for who, t in words.items()}
    report["items_whose_words_differ_from_fp32"] = {
        who: [i for i, a, b in zip(gate.items(), words["fp32"], words[who]) if text.words(a) != text.words(b)]
        for who in ("bf16", "device")}
    print("WER against dictated text", report["wer_vs_dictated_text"])
    print("items differing from fp32", report["items_whose_words_differ_from_fp32"])
    Path(out_path).write_text(json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
