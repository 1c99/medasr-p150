"""Compare a downloaded release folder with upstream.lock.json: size of every file, git blob sha1 or sha256 where
the lock holds one; prints the sha256 of files whose sha256 the lock does not hold yet. The lm_6.* files are skipped.

    python3 dev/check_release_files.py upstream.lock.json <release folder>
"""

import hashlib
import json
import pathlib
import sys


def check(lock: dict, folder: pathlib.Path) -> tuple[list[str], dict[str, str]]:
    """(problems, {file: sha256} for files with no recorded hash)."""
    bad, new = [], {}
    for name, meta in lock["release"]["files"].items():
        if name.startswith("lm_6."):
            continue
        path = folder / name
        if not path.is_file():
            bad.append(f"{name}: missing")
            continue
        data = path.read_bytes()
        if len(data) != meta["bytes"]:
            bad.append(f"{name}: {len(data)} bytes, lock says {meta['bytes']}")
        elif "git_blob_sha1" in meta:
            if hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() != meta["git_blob_sha1"]:
                bad.append(f"{name}: git blob sha1 differs")
        elif "sha256" in meta:
            if hashlib.sha256(data).hexdigest() != meta["sha256"]:
                bad.append(f"{name}: sha256 differs")
        else:
            new[name] = hashlib.sha256(data).hexdigest()
    return bad, new


if __name__ == "__main__":
    problems, unrecorded = check(json.loads(pathlib.Path(sys.argv[1]).read_text()), pathlib.Path(sys.argv[2]))
    for name, digest in unrecorded.items():
        print(f"{name}: size ok, sha256 {digest} (not yet in the lock)")
    if problems:
        sys.exit("\n".join(problems))
    print("release files match the lock")
