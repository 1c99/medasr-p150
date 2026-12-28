"""dev/check_release_files.py on made-up files, and the lock's own shape."""

import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("check_release_files", ROOT / "dev/check_release_files.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_lock_holds_no_masked_hash():
    lock = json.loads((ROOT / "upstream.lock.json").read_text())
    files = lock["release"]["files"]
    assert "*" not in json.dumps(lock) and {"model.safetensors", "config.json", "tokenizer.json"} <= set(files)
    for name, meta in files.items():
        assert meta["bytes"] > 0 and {"git_blob_sha1", "sha256", "sha256_pending"} & set(meta), name
    assert lock["weights_downloaded"] == []


def test_check_reports_differences(tmp_path):
    small, big = b"{}\n", b"0123456789"
    (tmp_path / "config.json").write_bytes(small)
    (tmp_path / "model.safetensors").write_bytes(big)
    blob = hashlib.sha1(b"blob %d\0" % len(small) + small).hexdigest()
    lock = {"release": {"files": {"config.json": {"bytes": 3, "git_blob_sha1": blob},
                                  "model.safetensors": {"bytes": 10, "sha256_pending": "x"},
                                  "lm_6.kenlm": {"bytes": 5}}}}
    bad, new = mod.check(lock, tmp_path)
    assert bad == [] and new == {"model.safetensors": hashlib.sha256(big).hexdigest()}
    (tmp_path / "config.json").write_bytes(b"[]\n")
    (tmp_path / "model.safetensors").write_bytes(big[:-1])
    bad, _ = mod.check(lock, tmp_path)
    assert len(bad) == 2
    (tmp_path / "model.safetensors").unlink()
    assert "model.safetensors: missing" in mod.check(lock, tmp_path)[0]
