"""The real-speech gate of docs/GATES_RS.md: the checked audio loader, one output file per item, the reference
manifest, the 14 rows and the verdict (sections 2 to 5), and the stop and fault rules of section 9.

`score` is the one scoring entry: it takes the references only through their manifest, reads the device files only
by the sha256 the device step listed for them, derives all three transcripts from the logits and loads the release
tokenizer itself."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
from pathlib import Path

import numpy as np
import torch

from . import chunking, features, rs_select, text
from ._vendor.tt_med_common import gates_v2, metrics, refmanifest
from .config import VOCAB_SIZE
from .rs_select import Stop

ROOT = Path(__file__).resolve().parents[2]
LOCK_FILE = ROOT / "upstream.lock.json"
MANIFEST_NAME = "reference_manifest.v2.json"
MANIFEST_PATH = f"packaging/evidence/p150/{refmanifest.HOST_LABEL}/rs/{MANIFEST_NAME}"  # from the repository root
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "added_tokens.json", "spiece.model")
LISTED_NAME = "outputs.sha256"

K = gates_v2.K
KEEP = (4, 8, 12)  # also keep the residual stream after these blocks (1-based, of 17)
OUTPUTS = ("sub",) + tuple(f"h{i}" for i in KEEP) + ("enc", "logits")
TENSOR_ROWS = tuple(f"{o}_{m}" for o in OUTPUTS for m in ("pcc", "nrmse"))
ROWS = TENSOR_ROWS + ("frames_agreement", "words_agreement")
WIDTH = {o: (VOCAB_SIZE if o == "logits" else 512) for o in OUTPUTS}
SPLIT = "rs"
PROFILE = "accurate"
FILLERS = ("um", "umm", "uh", "uhh", "er", "erm", "hmm", "mm", "mhm")
BOOTSTRAP = {"resamples": 10000, "seed": 20261228, "cluster": "consultation"}
STOPPED = "stopped, incomplete"

HANG = "NOC0 is hung"
CARD_STEPS = ("device", "speed")
# the unit's journal, the kernel's log, or the scope's memory.events
MEMORY_KILL = re.compile(r"oom-kill|killed by the OOM killer|Out of memory: Killed process|^oom_kill [1-9]",
                         re.IGNORECASE | re.MULTILINE)
INFRA_EXITS = (124, 137)
BUSY_EXIT = 75


# ---- section 9: what kind of stop ----------------------------------------------------------------------------------
def rc_of(log: str) -> int | None:
    """The status of the `RC=` line, only when it is the last line of the log."""
    last = log.removesuffix("\n").rsplit("\n", 1)[-1]
    m = re.fullmatch(r"RC=(\d+)", last)
    return int(m[1]) if m else None


def host_findings(host_record: str) -> list[str]:
    """What the host's record of an attempt's scope shows."""
    found = (("card hang", HANG in host_record), ("memory kill", MEMORY_KILL.search(host_record)))
    return [name for name, hit in found if hit]


def fault(step: str, log: str, host_record: str = "") -> str | None:
    """None for a complete attempt of `step`, else "infrastructure", "busy" or "code". RC=0 is complete, except that
    a card hang in the log of an attempt of a step on the card (the device and speed steps) stops it. Otherwise a card hang in the log, or a memory kill in the
    host's record, is an infrastructure fault whatever the exit status. A card hang in the host's record counts only
    without an RC= line."""
    rc = rc_of(log)
    if rc == 0:
        return "infrastructure" if step in CARD_STEPS and HANG in log else None
    found = host_findings(host_record)
    if HANG in log or rc in INFRA_EXITS or "memory kill" in found or (rc is None and found):
        return "infrastructure"
    return "busy" if rc == BUSY_EXIT else "code"


def _text(path: Path) -> str:
    return path.read_text(errors="replace") if path.is_file() else ""


def attempt_fault(attempt: str | Path, step: str) -> str | None:
    return fault(step, _text(Path(attempt) / "run.log"), _text(Path(attempt) / "host.log"))


def run_state(attempt: str | Path, step: str) -> tuple[str, bool, list[str]]:
    """("complete" or "stopped", whether a complete run's log holds a Traceback, what the host's record of a complete
    run shows). The last two are reported beside the verdict. Reads the logs only."""
    if attempt_fault(attempt, step) is not None:
        return "stopped", False, []
    log, host = (_text(Path(attempt) / name) for name in ("run.log", "host.log"))
    return "complete", "Traceback" in log, host_findings(host)


def last_attempt(step_dir: str | Path) -> Path | None:
    found = {int(m[1]): p for p in Path(step_dir).glob("attempt-*") if (m := re.fullmatch(r"attempt-(\d+)", p.name))}
    return found[max(found)] if found else None


# ---- section 2: the inputs --------------------------------------------------------------------------------------
def registry(path: Path | None = None) -> dict[str, dict]:
    """{item: file, file_sha256, start, end, sha256, words} as committed in docs/GATES_RS_INPUTS.md."""
    out = {}
    for line in Path(path or rs_select.INPUTS_FILE).read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells[0] == "item":
            out[cells[1]] = {"file": cells[2], "file_sha256": cells[3], "start": int(cells[4]), "end": int(cells[5]),
                             "sha256": cells[7], "words": int(cells[8])}
    if list(out) != [f"rs{n:03d}" for n in range(1, rs_select.ITEMS + 1)]:
        raise Stop("the inputs record does not list the registered items")
    return out


def load_audio(corpus: str | Path, item: str, reg: dict) -> np.ndarray:
    """One segment as float32 in [-1, 1] (int16 / 32768), after checking the source file and the segment. Every run
    reads audio only through this."""
    e = reg[item]
    path = Path(corpus) / e["file"]
    data = path.read_bytes() if path.is_file() else b""
    if rs_select.sha256(data) != e["file_sha256"]:
        raise Stop(f"{item}: the source file is missing or not the recorded one")
    samples = rs_select.read_wav(data, e["file"])[e["start"]:e["end"]]
    if rs_select.sha256(samples.tobytes()) != e["sha256"]:
        raise Stop(f"{item}: not the recorded segment")
    return samples.astype(np.float32) / 32768


def frames(reg: dict) -> dict[str, int]:
    """{item: real encoder frames}. Every item is exactly one pipeline chunk."""
    out = {}
    for item, e in reg.items():
        n = e["end"] - e["start"]
        if len(chunking.chunks(n)) != 1:
            raise Stop(f"{item}: {n} samples are not one chunk")
        out[item] = features.encoder_frames(features.mel_frames(n))
    return out


# ---- section 3: one file per item, the manifest -----------------------------------------------------------------
def write_item(folder: str | Path, item: str, outputs: dict) -> str:
    """<folder>/<item>.pt with the item's six outputs, written under a temporary name and renamed; its sha256."""
    if sorted(outputs) != sorted(OUTPUTS):
        raise Stop(f"{item}: not the six outputs")
    path = Path(folder) / f"{item}.pt"
    if path.exists():
        raise Stop(f"{item}: already written")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({o: outputs[o].detach().clone() for o in OUTPUTS}, tmp)
    os.replace(tmp, path)
    return refmanifest.file_sha256(path)


def append_listed(folder: str | Path, name: str, digest: str) -> None:
    with open(Path(folder) / LISTED_NAME, "a") as f:
        f.write(f"{digest}  {name}\n")
        f.flush()
        os.fsync(f.fileno())


def read_listed(folder: str | Path) -> dict[str, str]:
    """{item: sha256} of the device step's list of finished files."""
    path = Path(folder) / LISTED_NAME
    found = re.findall(r"^([0-9a-f]{64})  (rs\d{3})\.pt$", _text(path), re.MULTILINE)
    return {item: digest for digest, item in found}


def read_item(path: Path, digest: str) -> dict:
    """The outputs of one file whose bytes have `digest`; {} when it cannot be read so."""
    try:
        data = Path(path).read_bytes()
        if rs_select.sha256(data) != digest:
            return {}
        return torch.load(io.BytesIO(data), weights_only=True)
    except Exception:  # an unreadable device file fails the rows that need it, whatever the reason
        return {}


def load_device(folder: str | Path, items) -> dict[str, dict]:
    listed = read_listed(folder)
    return {i: read_item(Path(folder) / f"{i}.pt", listed[i]) for i in items if i in listed}


def build_manifest(refs_root: str | Path, items: list[str], n_frames: dict, commit: str, host: dict) -> dict:
    """The v2 manifest of both CPU runs under `refs_root` (<role>/<item>.pt): one entry per run, item and output,
    sample key <item>.<output>. Stops on a missing or mis-shaped output; refuses a duplicate key."""
    root = Path(refs_root)
    entries = []
    for role in refmanifest.ROLES:
        for item in items:
            path = root / role / f"{item}.pt"
            if not path.is_file():
                raise Stop(f"{role} {item}: not written")
            saved = torch.load(path, weights_only=True)
            for o in OUTPUTS:
                value = saved.get(o)
                if value is None or tuple(value.shape) != (n_frames[item], WIDTH[o]):
                    raise Stop(f"{role} {item} {o}: missing or mis-shaped")
                entries.append(refmanifest.entry(root, path, role=role, sample=f"{item}.{o}", split=SPLIT,
                                                 tensor=value))
    return refmanifest.build("medasr-p150", commit, entries, host)


def write_manifest(path: str | Path, doc: dict) -> None:
    with open(path, "x") as f:
        f.write(json.dumps(doc, indent=1) + "\n")


def load_references(manifest: dict, refs_root: str | Path) -> dict:
    """{(role, item, output): (gates_v2.Ref, tensor or None)} of every `rs` entry of the manifest."""
    if manifest.get("schema") != refmanifest.SCHEMA:
        raise Stop(f"reference manifest schema {manifest.get('schema')!r}")
    out, files = {}, {}
    for e in manifest["entries"]:
        if e["split"] != SPLIT:
            continue
        item, output = e["sample"].split(".", 1)
        ref = refmanifest.ref_for(manifest, Path(refs_root), role=e["role"], sample=e["sample"], split=SPLIT)
        value = None
        if ref.status in ("ok", "off_canonical"):
            if e["path"] not in files:
                files[e["path"]] = torch.load(Path(refs_root) / e["path"], weights_only=True)
            value = files[e["path"]].get(output)
            if value is None or refmanifest.tensor_sha256(value) != ref.tensor_sha256:
                ref, value = gates_v2.Ref("checksum_mismatch", ref.tensor_sha256), None
        out[(e["role"], item, output)] = (ref, value)
    return out


# ---- sections 4 and 5: the rows ---------------------------------------------------------------------------------
def load_decoder(release_dir: str | Path):
    """decode(ids) -> text with the release's own tokenizer, after checking its files against upstream.lock.json
    (size; git blob sha1 where the lock has one, sha256 once recorded). Needs transformers."""
    lock = json.loads(LOCK_FILE.read_text())["release"]["files"]
    for name in TOKENIZER_FILES:
        path, meta = Path(release_dir) / name, lock[name]
        data = path.read_bytes() if path.is_file() else b""
        ok = len(data) == meta["bytes"]
        if ok and "git_blob_sha1" in meta:
            ok = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == meta["git_blob_sha1"]
        if ok and "sha256" in meta:
            ok = hashlib.sha256(data).hexdigest() == meta["sha256"]
        if not ok:
            raise Stop(f"{name}: missing or not the pinned release file")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(release_dir))
    return lambda ids: tokenizer.decode(ids, skip_special_tokens=False)


def transcript(logits: torch.Tensor, n_samples: int, decode) -> str:
    """Best id per frame of one item's logits, joined as the pipeline does, then `decode`."""
    return decode(chunking.join([logits.argmax(-1).tolist()], chunking.chunks(n_samples)))


def words_agreement(fp32_texts: list[str], texts: list[str]) -> float:
    """1 minus the pooled word error rate against the fp32 transcripts, not below 0. NaN when the fp32 transcripts
    hold no word: the row is then INCONCLUSIVE."""
    if not any(text.words(t) for t in fp32_texts):
        return math.nan
    return max(0.0, 1.0 - text.wer(fp32_texts, texts))


def frames_agreement(fp32_logits: torch.Tensor, logits: torch.Tensor) -> float:
    return float((fp32_logits.argmax(-1) == logits.argmax(-1)).double().mean())


def _pool(values: list) -> torch.Tensor | None:
    if any(v is None for v in values):
        return None
    return torch.cat([v.float() for v in values])


def _pooled_reference(refs: dict, role: str, items: list[str], output: str):
    got = [refs.get((role, i, output), (gates_v2.Ref("missing"), None)) for i in items]
    value = _pool([v for _, v in got])
    digest = None if value is None else refmanifest.tensor_sha256(value)
    bad = [r for r, _ in got if r.status != "ok"]
    for r in bad:
        if r.status == "not_computable":
            return r, value
    status, reason = (bad[0].status, bad[0].reason) if bad else ("ok", "")
    return gates_v2.Ref(status, digest, reason), value


def score(refs_root: str | Path, manifest: dict, device_dir: str | Path, release_dir: str | Path, reg: dict,
          *, stopped: bool = False, only=None) -> tuple[list, list[str]]:
    """(the gate rows as gates_v2.Result, the items they pool). A stopped run pools the items that have both a
    listed device file and references, and gives no row when there is none. `only` restricts to some items."""
    decode = load_decoder(release_dir)
    n_frames = frames(reg)
    items = [i for i in reg if only is None or i in only]
    device = load_device(device_dir, items)
    refs = load_references(manifest, refs_root)
    if stopped:
        items = [i for i in items if i in device
                 and all(refs.get((r, i, o), (None, None))[1] is not None for r in refmanifest.ROLES for o in OUTPUTS)]
    if not items:
        return [], items

    def shaped(i, o):
        v = device.get(i, {}).get(o)
        return v if v is not None and tuple(v.shape) == (n_frames[i], WIDTH[o]) else None

    dev = {o: _pool([shaped(i, o) for i in items]) for o in OUTPUTS}
    cpu = {(r, o): _pooled_reference(refs, r, items, o) for r in refmanifest.ROLES for o in OUTPUTS}

    def texts(logits):
        out, at = [], 0
        for i in items:
            out.append(transcript(logits[at:at + n_frames[i]], reg[i]["end"] - reg[i]["start"], decode))
            at += n_frames[i]
        return out

    def judge(row, output, value):
        """value(fp32, other) is the row's metric against fp32."""
        (rf, fp32), (rb, bf16) = cpu[("fp32", output)], cpu[("bf16", output)]
        kind = gates_v2.metric_type(row)
        if dev[output] is None:
            return gates_v2.Result(row, gates_v2.FAIL, kind, None, None, None, "device output missing or mis-shaped")
        if "not_computable" not in (rf.status, rb.status) and fp32 is not None and bf16 is not None \
                and refmanifest.tensor_sha256(fp32) == refmanifest.tensor_sha256(bf16):
            return gates_v2.Result(row, gates_v2.NO_DATA, kind, None, None, None,
                                   "ref_bf16 and ref_fp32 are the same computation (equal tensor_sha256)")
        usable = fp32 is not None and bf16 is not None
        dv = value(fp32, dev[output]) if usable else None
        ev = value(fp32, bf16) if usable else None
        return gates_v2.evaluate(gates_v2.Row(row, row, dv, ev, rf, rb))

    out = []
    for o in OUTPUTS:
        for m in ("pcc", "nrmse"):
            fn = getattr(metrics, m)
            out.append(judge(f"{o}_{m}", o, lambda r, x, fn=fn: float(fn(r, x))))
    out.append(judge("frames_agreement", "logits", frames_agreement))
    out.append(judge("words_agreement", "logits", lambda r, x: words_agreement(texts(r), texts(x))))
    return out, items


def verdict(results, state: str) -> str:
    """The port verdict of a complete run; a stopped run as a whole is never PASS or FAIL."""
    if state != "complete":
        return STOPPED
    if [r.key for r in results] != list(ROWS):
        raise ValueError("not the 14 registered rows")
    return gates_v2.port_verdict(results)
