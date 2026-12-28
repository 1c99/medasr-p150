# medasr-p150: engineering notes

The entry page for how the port works and how it was checked. Each topic has its own page.

## What runs where
- **Host:** log-mel features (`code/tt_medasr/features.py`, the arithmetic of transformers' `LasrFeatureExtractor`),
  zero padding to the one chunk length and the two frame masks.
- **Card, one trace per chunk** (`code/tt_medasr/tt/`), padded to 512 encoder frames: the convolution subsampler,
  the 17 Conformer blocks, the final LayerNorm and the CTC head. Each stride-2 convolution is five strided row slices,
  joined, then one matmul; BatchNorm is folded into the depthwise weights and a bias.
- **Host again:** the argmax, the chunk join and the CTC decode, on the logits read back. The speed step runs the
  argmax on the card too and reads back only the token ids.
- Model shape and op mapping: [ARCHITECTURE.md](ARCHITECTURE.md), [OP_MAP.md](OP_MAP.md).

## The reference
- `code/tt_medasr/reference.py` is a plain torch mirror of transformers 5.12.1 `LasrForCTC`, equal to it bit for bit
  in fp32 and bfloat16 on the checked inputs ([M1.md](M1.md)). The device code is written against it.
- Both gates take their CPU references from transformers' own classes, not from the mirror.

## The precision profile
- One profile ships, `accurate`: bf16 weights and matmul inputs, fp32 residual stream and LayerNorm, HiFi4 with fp32
  accumulation, SDPA attention, `ttnn.conv1d` for the depthwise convolution.
- It was chosen on development items by a rule written before the candidate sweep ([M2.md](M2.md)).
- **What did not help:** HiFi2 and bfloat8_b matmul weights failed the rule's error limit. The depthwise convolution
  as 32 shifted adds and matmul attention were eligible but slower than the shipped choice (trace replay 45.37 ms
  and 24.60 ms against 20.96 ms per chunk, on development items).

## How it was checked
1. **The synthetic gate** ([GATES.md](GATES.md), result [M3.md](M3.md)): 16 recordings made with macOS voices,
   PASS 14 of 14 rows. Card against CPU only; it says nothing about real speech.
2. **The real-speech gate** ([GATES_RS.md](GATES_RS.md), inputs [GATES_RS_INPUTS.md](GATES_RS_INPUTS.md)): 171
   segments of PriMock57 doctor-patient consultations, registered before the download, PASS 14 of 14 rows: the card
   computes what the CPU computes. On the same items Google's own pipeline has a word error rate of 0.4703 against the
   human transcripts and the card 0.4713 (doctor 0.447, patient 0.532), deletions the biggest part. Evidence:
   `packaging/evidence/p150/wavefive-r7-9700x/rs/`.
3. **Google's own pipeline on the same recordings** ([RS_UPSTREAM.md](RS_UPSTREAM.md)): the transformers
   `pipeline(...)` call of Google's quick start, on each item and on each whole recording, with an error split and 20
   seeded items read beside their references (counts only). It gives the same text as the gate's fp32 reference on
   every item, so the word error rate near 0.47 belongs to the model on this audio, not to the port.
   Evidence: `packaging/evidence/p150/wavefive-r7-9700x/rs/upstream-2026-12-29/`.
   - `rs_upstream_counts.json`: the step's `rs_upstream.json` without the notebook-normaliser block.
   - `read20/READ20_AI_COUNTS.md`: the counts for the 20 transcripts, by an AI model, not a clinician.
   - `facts_extract.json` (the run's settings, its host field left out) and `EMPTY_TRANSCRIPTS.md` (how many items
     each run returns empty, how that was counted, and the ids of those every run returns empty), added after the step,
     also counts only.

## Speed
Our own p150a times, with the PC's load at each start: `packaging/evidence/p150/wavefive-r7-9700x/SPEED.md`. The card
time per 20 s chunk is about 21 ms of the about 23 ms step; which ops dominate it was not profiled.

## Records not in this repository
Each is kept in the development record and named here with where its sha256 is listed.
- The CPU timings of the synthetic gate's development rounds: `SPEED.md` in the evidence folder.
- The MedGemma notes of the synthetic gate (another port's text output), whose sha256 is in [M3.md](M3.md), and the
  script that wrote them, `dev/notes.py` (sha256
  `c420706742e9ac3c47d97606767fc4480027c3ab7f26aef193030a3c9e77cb86`).
- `m1.json`, the full record of the reference check ([M1.md](M1.md)): it also holds the model's transcripts of Google's
  test audio. `m1_extract.json` is the record without them; its `source_sha256` is the full file's.
- The run record of the real-speech reference step, `rs/run-2026-12-28/data/refs/attempt-1/` (its commit, settings,
  load and memory files, the manifest log): this repository holds no `refs/` folder. All are listed in that run's
  `ALL_FILES.sha256`; the reference manifest itself is `rs/reference_manifest.v2.json`.
- The host load files of the other real-speech steps (`host_load_start.txt`, `host_load_end.txt`): GATES_RS.md
  section 6 item 4 keeps host load unpublished. Listed in the run's `ALL_FILES.sha256`.
- The full `rs_upstream.json` of the upstream-pipeline step: it also holds a second normaliser's numbers, from
  Google's notebook, left out until a possible counting issue is settled. Its sha256 is `source_sha256` in
  `rs_upstream_counts.json`.
- The reading-sheet script `dev/rs_read20.py` and its JSON tally `read20/rs_read20_counts.json`:
  `read20/READ20_AI_COUNTS.md` states the counts. Both are listed in that step's `ALL_FILES.sha256`.
- `EMPTY_COUNTS.md`, the record `EMPTY_TRANSCRIPTS.md` copies: it names folders on the test PC. Its sha256 is in the
  copy.

## Limits and next
- Checked on conversation, not on the dictation MedASR is built for; no language model; batch 1; one chunk shape.
- There is no command-line transcriber or server yet; the card runs through the gate's step scripts (`dev/rs_*.sh`).
- Not profiled per op. Longer recordings (chunk joins on real speech) are not checked.
