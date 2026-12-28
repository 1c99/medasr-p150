"""A bound re-score against the result on record: every value of the recorded score has to be equal, the only
addition may be "binding", it has to list exactly the reference files of the committed manifest and of the artifact
record, and its hashes have to be those of the two. It has to be labelled as a re-check (kind, score_commit,
scored_at) and to name the record it was checked against (artifacts_path, artifacts_sha256).

    python3 dev/compare_scores.py <m3_score.json> <bound score> <m3_artifacts.json> <reference manifest>
        [--record-not-named]

--record-not-named is for m3_score.bound2.json, written before the score named its record: it accepts a binding
with neither of the two record fields. m3_score.bound.json has no re-check labels and does not pass.
"""

import datetime
import hashlib
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
RECORD_FIELDS = ("artifacts_path", "artifacts_sha256")


def leaves(x, at=""):
    if isinstance(x, dict) and x:
        for k, v in x.items():
            yield from leaves(v, f"{at}/{k}")
    elif isinstance(x, list) and x:
        for i, v in enumerate(x):
            yield from leaves(v, f"{at}/{i}")
    else:
        yield at, repr(x)  # repr keeps 0.0 apart from 0 and compares NaN as equal to itself


def label_problems(added: dict) -> list[str]:
    out = []
    if added.get("kind") != "re-check":
        out.append("kind is not re-check")
    if not re.fullmatch("[0-9a-f]{40}", str(added.get("score_commit"))):
        out.append("score_commit is not a commit")
    try:
        datetime.datetime.fromisoformat(added.get("scored_at"))
    except (TypeError, ValueError):
        out.append("scored_at is not a time")
    return out


def record_problems(added: dict, artifacts: str, may_be_unnamed: bool) -> list[str]:
    if may_be_unnamed and not any(k in added for k in RECORD_FIELDS):
        return []
    path = pathlib.Path(artifacts).resolve()
    name = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name
    want = dict(zip(RECORD_FIELDS, (name, hashlib.sha256(path.read_bytes()).hexdigest())))
    return [f"{k} is not that of the record" for k in RECORD_FIELDS if added.get(k) != want[k]]


def main(recorded, bound, artifacts, manifest, *flags) -> int:
    if flags not in ((), ("--record-not-named",)):
        raise SystemExit(f"unknown arguments {flags}")
    old, new, art = (json.loads(pathlib.Path(p).read_text()) for p in (recorded, bound, artifacts))
    added = new.pop("binding")
    a, b = dict(leaves(old)), dict(leaves(new))
    differ = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    hashes = dict(added["reference_files_sha256"], **{"reference_manifest.v2.json": added["manifest_sha256"],
                                                      "m3_device.pt": new["device_file_sha256"]})
    wrong = sorted(n for n, h in hashes.items() if art.get(n, {}).get("sha256") != h)
    manifest_bytes = pathlib.Path(manifest).read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != added["manifest_sha256"]:
        wrong.append("committed manifest")
    bound_files = set(added["reference_files_sha256"])
    listed = {e["path"] for e in json.loads(manifest_bytes)["entries"] if "path" in e}
    on_record = {n for n in art if n.startswith("ref_") and n.endswith(".pt")}
    file_set = sorted([f"missing from the binding: {n}" for n in (listed | on_record) - bound_files]
                      + [f"not in the manifest or not in the record: {n}" for n in bound_files - (listed & on_record)])
    unlabelled = label_problems(added) + record_problems(added, artifacts, bool(flags))
    print(f"rows {len(old['rows'])}, verdict {old['verdict']} / {new['verdict']}, values compared {len(a)}, "
          f"different {len(differ)}, hashes checked {len(hashes) + 1}, wrong {len(wrong)}, "
          f"file set problems {len(file_set)}, label problems {len(unlabelled)}")
    for k in differ[:20]:
        print("  differs:", k, a.get(k), b.get(k))
    for n in wrong:
        print("  wrong hash:", n)
    for line in file_set + unlabelled:
        print(" ", line)
    return int(bool(differ or wrong or file_set or unlabelled))


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
