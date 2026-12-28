# medasr-p150 accuracy gate (M3): pre-registration

Status: registered 2026-12-25, before any device code exists, before any device run, and before the model has been
run on any of the development or gate recordings. This file, `docs/GATES_INPUTS.md` and the constants in
`code/tt_medasr/gate.py` and `code/tt_medasr/samples.py` (checked by `code/tt_medasr/tests/test_gate_host.py`) are
fixed. They are not edited after the measured run. The first complete run is the result, PASS or FAIL. A rerun is
allowed only after an infrastructure fault (card hang, process killed for memory), and the faulted run is kept in the
evidence too.

The rule is the project's v2 rule (`ports/GATES_V2_PREREG.md`, vendored as `tt_med_common.gates_v2`): a row passes
iff `d_dev <= 1.5 * e_ref + floor`, with `e_ref` the distance of the bfloat16 CPU run from the fp32 CPU run and
`d_dev` that of the device run, on the same input.

## 1. Data
Synthetic speech only: texts invented for this port (no real patient, no real record), spoken by the macOS `say`
voices Samantha, Daniel, Karen, Moira and Rishi, five gate items with white noise at 10 dB SNR. No dataset was
downloaded.

The recordings cannot be in the model's training data as such: they were made on 2026-12-25, after the release. The
project's voice-assistant CPU test of 2026-12-23 (`ports/voice-assistant/`) ran MedASR on other synthetic dictations
in the same voices; none of those sentences is used here (checked on word 5-grams). One first draft of gate item
g14 repeated the scenario of a demo sample that had been run through the model; it was rewritten and re-rendered
before this file was committed.

**Limit:** synthetic speech is not real dictation. This gate asks whether the device computes what the CPU computes.
It says nothing about how accurate MedASR is on real doctors, microphones or wards.

## 2. Inputs
### 2.1 Gate items
16 recordings, `samples.GATE_ITEMS`: g01-g12 are short (7.5 to 12.2 s, one chunk each), g13-g16 are long (36.8 to
49.5 s, three chunks each): 24 chunks, 296.6 s, 730 reference words. The lengths are in `docs/GATES_INPUTS.md`.

### 2.2 Development items
`samples.DEV_ITEMS` (d01-d06) are for M1, M2 and every device setting. Google's `test_audio.wav` from the release
(gated) may also be used for development. Neither is ever a gate input. **No gate item is run through any
implementation of the model before the M3 run**, except as the two CPU references of section 3.

### 2.3 Files
`dev/make_audio.py` made the WAV files once (16 kHz mono int16, git-ignored `eval/cache/`), and wrote their sha256
into `docs/GATES_INPUTS.md`, committed with this file. All runs read these files; a run first checks the hashes. The
files are copied to the test PC, never rendered again. If the files are lost, this gate cannot be run and needs a new
pre-registration.

## 3. The three runs
Chunking in all three runs: 20 s chunks with a 2 s stride on each side, as the public quick-start notebook calls the
transformers pipeline (`chunk_length_s=20, stride_length_s=2`); greedy CTC, no language model.

| run | what runs |
|---|---|
| `fp32` | transformers 5.12.1 `LasrFeatureExtractor`, `LasrForCTC` and `LasrTokenizer` (the upstream code, not this repository's mirror) in float32 on the WAVEFIVE CPU, the release's weights; intermediate outputs taken with forward hooks |
| `bf16` | the same model after `.to(torch.bfloat16)`, the features cast to bfloat16 before the call, as the pipeline does with `dtype=bfloat16` |
| `device` | this port on the WAVEFIVE p150a: its default profile at the commit of the M3 run, from the WAV files; what runs on the host there (features at least) is listed with the result. The profile's settings are fixed before the M3 run from development items only |

All at batch 1. CPU environment: the canonical v2 environment (`ATEN_CPU_CAPABILITY=avx2`, `MKL_CBWR=AVX2,STRICT`,
`ONEDNN_MAX_CPU_ISA=AVX2`, 8 threads, torch 2.11.0+cpu of the tt-metal Python environment). The references are
written to the git-ignored `eval/cache/` with a `reference_manifest.v2.json` (`tt_med_common.refmanifest`).

Before the references: the release's `config.json` and `preprocessor_config.json` must pass `config.check_release`
(`code/tt_medasr/config.py`). If they differ from what this port is built for, the code is fixed first; rows,
items, metrics and the rule of this file do not change.

## 4. Outputs compared
Per chunk, only the real frames (`features.encoder_frames` of the chunk; a 20 s chunk has 497). A device that pads
chunks to a fixed length drops the padded frames before comparison.

| output | definition | size |
|---|---|---|
| `sub` | output of the convolution subsampler | (frames, 512) |
| `h4`, `h8`, `h12` | residual stream after Conformer blocks 4, 8 and 12 of 17 (1-based) | (frames, 512) |
| `enc` | encoder output, after the final LayerNorm | (frames, 512) |
| `logits` | CTC head | (frames, 512) |
| transcript | per item: best id per frame, chunk strides cut and chunks joined (`chunking.join`, equal to the pipeline), decoded by the release's tokenizer with the CTC collapse | text |

## 5. The gate
Tensor metrics, each over all chunks pooled (every value of the output of every chunk, concatenated in item order
then chunk order), `x` the run's output and `r` the fp32 output: `pcc` = Pearson correlation
(`tt_med_common.metrics.pcc`, type `similarity`, distance `1 - pcc`, floor 1e-5) and `nrmse` = rms(x - r) / std(r)
(`tt_med_common.metrics.nrmse`, type `relative_error`, floor 2e-3).

Decision metrics (type `agreement`, distance `1 - v`, floor 1e-3):
- `frames_agreement`: share of all real frames of all chunks whose best id (argmax of `logits`) is the fp32 run's.
- `words_agreement`: 1 minus the pooled word error rate of the run's 16 transcripts against the fp32 run's 16
  transcripts, not below 0. Words: lower case, `</s>` and `<epsilon>` removed, only `[a-z0-9']`, split on spaces
  (the notebook's rule, `text.words`).

Rows (14): `sub_pcc`, `sub_nrmse`, `h4_pcc`, `h4_nrmse`, `h8_pcc`, `h8_nrmse`, `h12_pcc`, `h12_nrmse`, `enc_pcc`,
`enc_nrmse`, `logits_pcc`, `logits_nrmse`, `frames_agreement`, `words_agreement`. Each passes iff
`d_dev <= 1.5 * e_ref + floor` (`gate.rows`). A device output missing for any chunk, one with another shape, or a
non-finite metric fails its row. The reference identity of the decision rows (for the v2 NO-DATA rule) is that of
the `logits`.

The verdict is `gates_v2.port_verdict` of the 14 rows: PASS iff no row fails or is inconclusive and at least one
passes.

Known property of the floor: the fp32 transcripts will have about as many words as the 730 reference words, so one
changed word is about 1.4e-3. If bfloat16 changes no word, the device may change none either. That is the rule as
registered for every port; it is not adjusted for this one.

## 6. Reported, not gated
### 6.1 Per item
Every row's metric per item; the transcripts of the three runs; the word error rate of each run against the dictated
text (`samples.GATE_ITEMS`). That number is on synthetic speech and is **not** an accuracy claim about MedASR; spoken
punctuation and number formats count as errors in it.

### 6.2 Note writing (voice assistant)
For each item, the draft note of the project's MedGemma 4B port from the fp32 transcript and from the device
transcript (greedy). Equal transcripts give equal inputs; where they differ, both notes are shown.

### 6.3 Real speech
None is measured by this gate. A public recorded set needs the owner's approval (docs/PLAN.md, owner actions). If it
is later to be gated, that is a new pre-registration committed before its own first run.

### 6.4 Speed (never gated; docs/WORKLOADS.md)
Device: per 20 s chunk, features + encoder + CTC head + argmax readback, median and p99 of at least 100 traced runs
after warm-up, with host and device time apart; whole recordings as audio seconds per wall second. CPU at the same
boundary: the fp32 and bfloat16 references in the canonical environment (8 threads) and with 16 threads, with the
machine's load average at the time.

## 7. What this gate does not show
Not accuracy on real speech; not the paper's Temporal Posterior Fusion decoding or the 6-gram language model; not
batch sizes above 1; not audio other than 16 kHz mono.

## 8. Constants (machine-readable; `code/tt_medasr/tests/test_gate_host.py` compares them with the code)
```json
{
  "K": 1.5,
  "floors": {"similarity": 1e-05, "relative_error": 0.002, "agreement": 0.001},
  "rows": ["sub_pcc", "sub_nrmse", "h4_pcc", "h4_nrmse", "h8_pcc", "h8_nrmse", "h12_pcc", "h12_nrmse",
           "enc_pcc", "enc_nrmse", "logits_pcc", "logits_nrmse", "frames_agreement", "words_agreement"],
  "keep_blocks": [4, 8, 12],
  "chunk_s": 20.0,
  "stride_s": 2.0,
  "snr_db": 10.0,
  "gate_items": ["g01", "g02", "g03", "g04", "g05", "g06", "g07", "g08", "g09", "g10", "g11", "g12", "g13", "g14",
                 "g15", "g16"],
  "noisy_gate_items": ["g03", "g06", "g09", "g12", "g14"],
  "dev_items": ["d01", "d02", "d03", "d04", "d05", "d06"],
  "gate_chunks": 24,
  "texts_sha256": "adc3ab9bad1a7ca19290d328d2d8afe2e2d7c0a70fa3e7fbb2b3d167d1855583"
}
```

## 9. Amendment 1 (2026-12-25, before any reference, device output or model run on a gate recording)
From the cross-family review of the first commit. No item, row, metric, floor or input changes. Sections 1 to 8 are
as first committed. This fixes how they are enforced:

1. `gate.score` is the only scoring entry (it replaces the `gate.rows` named in section 5). It takes the recordings' lengths from files that match the hashes of
   `docs/GATES_INPUTS.md` (`gate.verify_inputs`), and nothing else about them from the caller.
2. It takes both CPU references only through their v2 manifest: one pooled float32 tensor per (role, output),
   written by `gate.write_reference`. A missing, changed or off-canonical reference makes its rows INCONCLUSIVE
   (`ports/GATES_V2_PREREG.md` section 4).
3. It derives all three transcripts from the `logits` itself (`gate.transcripts`: argmax, `chunking.join`, then the
   release tokenizer with `skip_special_tokens=False`). No run hands in text.
4. A missing or mis-shaped device output is FAIL even where the references alone would give INCONCLUSIVE or
   NO-DATA. That is stricter than the order of v2 section 4 and is kept from section 5.

## 10. Amendment 2 (2026-12-25, before any reference, device output or model run on a gate recording)
From a second cross-family review. No item, row, metric, floor or input changes.

1. Every run reads its audio through `gate.load_audio`, and `gate.write_reference` takes the audio folder, not
   lengths: both check the registered hashes. A scorer cannot prove which audio produced a tensor; that rests on
   the committed M3 run scripts, which are part of the evidence.
2. `gate.score` loads the tokenizer itself from the release folder, after checking the tokenizer files against
   `upstream.lock.json` (`gate.load_decoder`). The caller no longer passes a decoder (this replaces "then the
   release tokenizer" of section 9 item 3 in how it is enforced, not in what it does).
3. If the fp32 transcripts of all 16 items hold no word, `words_agreement` is INCONCLUSIVE (v2 section 4: `e_ref`
   is not a number).
4. A reference file is read from the path its manifest entry names.
