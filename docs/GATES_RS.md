# medasr-p150 accuracy gate on real speech: pre-registration

Registered by the commit that adds this file, before any audio or transcript file of the corpus was downloaded and
before any run of the model on it. This file, the constants of section 10 and the selection rule are not edited after
the measured run. The first complete run is the result, PASS or FAIL. A FAIL is recorded and goes first wherever it is
shown.

The question is whether the card computes what the CPU computes on real recorded speech that anyone may download. The
accuracy rule is the project's rule, version 2 (vendored as `tt_med_common.gates_v2`), written out in sections 3 to 5.

**The order of commits.**
1. **Freeze commit (F).** It adds this file, the code and the host tests. The download happens only after it.
   If a parser fix is needed (section 9), an **amendment commit (A)** comes after the download and before I. It adds
   only `docs/GATES_RS_AMENDMENT_1.md`, the parser and its test.
2. **Inputs commit (I).** It adds only `docs/GATES_RS_INPUTS.md` (section 2). The CPU references run at this commit.
3. **Manifest commit (R).** It adds only the reference manifest (section 3), and is made before the device run. The
   device run, the score, the word error step and the speed step run at this commit, from a clean checkout.

Each step refuses to run unless the checkout is clean, is at its commit, and differs from the freeze commit only by
the files named above and, if there is an amendment commit, by the amendment file, the parser and its test.
This applies to the registered run. A rerun from a public copy skips the commit check, records the copy's own commit and is labelled a re-check.

## 1. Data
**The corpus.** PriMock57 (github.com/babylonhealth/primock57) at commit
`cd2ac707ad03cb4d2531f4ec6b90c659bf4357c5`, CC BY 4.0. It holds 57 mock primary-care consultations recorded over 5
days: 7 clinicians and 57 employees of the authors' company acting as patients, from case cards.
- **Two channels.** Each consultation has a doctor channel (laptop) and a patient channel (mobile phone). Both are
  16 kHz 16-bit WAV, decoded from Opus.
- **Transcripts.** Each channel has a TextGrid of utterances: start, end, text.

**The files used.** All 114 WAV files and all 114 TextGrid files, listed with size and hash in
`docs/primock57_files.tsv`. The notes, checklists and evaluation data are not used.

**The items are segments.** Each item is one segment of one channel: a run of consecutive utterances, at most 20.0 s
long with its padding, so each item is exactly one pipeline chunk (320,000 samples at most). There are 171 items: 2
from each doctor channel and 1 from each patient channel, 57 x 3.
- **Why 2 doctor segments to 1 patient segment.** Clinicians carry most of the medical words (897 against 592 words
  per consultation, the corpus paper, p. 590), and MedASR is built for clinicians. The patient channel adds phone
  audio and non-US accents, both named as limits on MedASR's card.
- **Why one chunk per item.** Full-length chunks are the shape long dictation feeds the card. The chunk joins are
  host code, the same in all three runs.

**The selection rule (`code/tt_medasr/rs_select.py`):**
1. **Channel files.** The 114 files are taken in sorted path order. Each WAV must be RIFF PCM, 16,000 Hz, 1 channel,
   16 bits. Each TextGrid must have exactly one interval tier, read as UTF-8 or UTF-16 by its byte-order mark.
   Anything else is a stop (section 9).
2. **Utterances.** An utterance is an interval whose text is not empty after markup is removed: every `<...>` tag,
   with the words between `<UNSURE>` tags kept. Utterances are sorted by start time. Times are read as decimal numbers
   (Python `Decimal`), so no float rounding enters.
3. **Candidate starts.** A candidate is an utterance `u_i` with `0.5 s <= end - start <= 19.5 s`.
4. **The run.** From `u_i`, add `u_{i+1}`, `u_{i+2}`, ... while `end(last) - start(u_i) <= 19.5 s`.
5. **The padding.** The start pad is `min(0.25 s, half the gap to the utterance before u_i)`, and the end pad is the
   same rule toward the utterance after the last one. Both are clipped to the file and are 0 for an overlap.
6. **The samples.** The segment starts at sample `floor(16000 * (start - pad))`. It ends at
   `ceil(16000 * (end + pad))`, capped at the start plus 320,000.
7. **The rank.** Candidates are ranked by `sha256("medasr-rs-2026-12-28|<file stem>|<i>")`, ascending hex, with `i`
   the 0-based utterance index.
8. **Accepting segments.** Walk the ranks and accept a segment if its sample range does not overlap one already
   accepted from the same file. Stop at 2 for a `_doctor` file and 1 for a `_patient` file.
9. **Item ids.** `rs001`-`rs171`, in sorted (file, start sample) order.
10. **A short file is a stop.** A file with fewer than its 2 or 1 segments stops the check before any model run; it
    does not shrink the sample.

**Reference text of an item.** The texts of its utterances in time order, markup removed as in step 2, joined with
spaces. It is used only for the reported word error rate (section 6). It is never published.

## 2. The inputs record (`docs/GATES_RS_INPUTS.md`)
Written by `rs_select.py` once, after the file checks and before any model run, with the sha256 of the selection
output JSON.
- **One row per item:** id, file, the file's sha256 (equal to its published Git LFS `oid`), start and end sample,
  seconds, the sha256 of the segment's int16 little-endian bytes, and the number of reference words (section 1 step 2, then text.words; fillers are counted). No reference
  text.
- **Totals:** items per channel, seconds and words.
- **Short segments and words.** The number of segments under 5 seconds (fewer than 80,000 samples, padding included)
  and the median number of reference words, each for the doctor channel and for the patient channel. A record only.
- **Unintelligible speech.** The number of items whose time span overlaps an interval that holds only `<UNIN/>` tags.
  That audio has no reference words. A record only.
- **Exclusions:** candidates excluded by step 3, per file.

Every run reads audio only through `gate_rs.load_audio`. It checks the source file's sha256, cuts the samples, and
checks the segment's sha256. The selection is rerun at scoring and must give the same JSON byte for byte.

**No audio of the corpus goes through any implementation of the model before the reference step.** Smoke tests use
random tensors. The device profile is `accurate`, fixed before this text, and nothing is tuned on these segments.

## 3. The three runs
Each item is one chunk with no stride cut (chunk 20 s, stride 2 s; `chunking.chunks` gives one chunk for at most
320,000 samples). Decoding is greedy CTC with no language model. Batch 1.

| run | what runs |
|---|---|
| `fp32` | transformers 5.12.1 `LasrFeatureExtractor`, `LasrForCTC` and `LasrTokenizer` (upstream code, not this repository's mirror) in float32 on the test PC CPU, the release's weights (revision `ae1e4845`); intermediate outputs taken with forward hooks |
| `bf16` | the same model after `.to(torch.bfloat16)`, the features cast to bfloat16 before the call |
| `device` | this port on the test PC p150a, profile `accurate`, traced. What runs on the host (log-mel features, padding, masks) is listed with the result |

- **The canonical CPU environment.** `ATEN_CPU_CAPABILITY=avx2`, `MKL_CBWR=AVX2,STRICT`, `ONEDNN_MAX_CPU_ISA=AVX2`,
  `OMP_NUM_THREADS` and `MKL_NUM_THREADS` 8, 8 torch threads, torch 2.11.0+cpu. Any deviation stops the reference
  step.
- **Release check.** `config.check_release` must pass first.
- **One file per item.** Each run writes one file per item, `rsNNN.pt`, holding that item's six outputs, as soon as
  the item is finished: written under a temporary name, then renamed. A hang loses nothing already measured. The
  device step appends each finished file's sha256 to its list of outputs.
- **The reference manifest.** When all 171 items of both CPU runs are written and the step has ended with exit 0,
  `reference_manifest.v2.json` (`tt_med_common.refmanifest`) is written: split `rs`, one entry per run, item and
  output (sample key `<segment id>.<output>`, for example `rs001.logits`, unique per run; the writer refuses a
  duplicate before writing, and the scorer splits the key at the first dot to get the item and the output back), with the file's sha256 and the output tensor's sha256, and the inputs commit as `port_commit`. It is
  committed as `packaging/evidence/p150/<host label>/rs/reference_manifest.v2.json`. That is the manifest commit.

## 4. Outputs compared
Per item, only the real frames (`features.encoder_frames`; a 20 s chunk has 497). The device's padded frames are
dropped.

| output | definition | size |
|---|---|---|
| `sub` | output of the convolution subsampler | (frames, 512) |
| `h4`, `h8`, `h12` | residual stream after Conformer blocks 4, 8 and 12 of 17 (1-based) | (frames, 512) |
| `enc` | encoder output, after the final LayerNorm | (frames, 512) |
| `logits` | CTC head | (frames, 512) |
| transcript | per item: best id per frame of `logits`, decoded by the release's tokenizer with the CTC collapse (`chunking.join`, `skip_special_tokens=False`) | text |

## 5. The gate
A row passes iff `d_dev <= 1.5 * e_ref + floor`. `e_ref` is the distance of the bf16 CPU run from the fp32 CPU run,
and `d_dev` that of the device run, on the same 171 items pooled. Pooling concatenates every value of every item in
item order.

| rows | metric | type | distance | floor |
|---|---|---|---|---|
| `sub_pcc`, `h4_pcc`, `h8_pcc`, `h12_pcc`, `enc_pcc`, `logits_pcc` | Pearson correlation `pcc` | similarity | `max(0, 1 - pcc)` | 1e-5 |
| `sub_nrmse`, `h4_nrmse`, `h8_nrmse`, `h12_nrmse`, `enc_nrmse`, `logits_nrmse` | rms(x - r) / std(r), r the fp32 output | relative_error | the value | 2e-3 |
| `frames_agreement` | share of real frames whose best id is the fp32 run's | agreement | `max(0, 1 - v)` | 1e-3 |
| `words_agreement` | 1 - pooled word error rate of the run's 171 transcripts against the fp32 run's 171, not below 0 | agreement | `max(0, 1 - v)` | 1e-3 |

- **Words.** Lower case, `</s>` and `<epsilon>` removed, only `[a-z0-9']`, split on spaces (`text.words`).
- **The 14 rows, in order:** `sub_pcc`, `sub_nrmse`, `h4_pcc`, `h4_nrmse`, `h8_pcc`, `h8_nrmse`, `h12_pcc`,
  `h12_nrmse`, `enc_pcc`, `enc_nrmse`, `logits_pcc`, `logits_nrmse`, `frames_agreement`, `words_agreement`.
- **A row's verdict** is the first that applies:
  1. **FAIL** when a device output the row needs is missing for any item, has another shape, or cannot be read
     with the sha256 the device step listed for it. This holds whatever the references say.
  2. **NO-DATA** when a reference is recorded as not computable, or when the bf16 and fp32 pooled outputs have the
     same tensor sha256. For the two decision rows the outputs are the `logits`.
  3. **INCONCLUSIVE** when a reference is missing, its file does not match the manifest sha256, its manifest was not
     made in the canonical environment, or `e_ref` is not a finite number. `words_agreement` is INCONCLUSIVE if the
     fp32 transcripts of all items hold no word.
  4. **FAIL** when the device metric is not finite, or `d_dev` exceeds the bound.
  5. **PASS** otherwise.
- **The verdict of the check.** FAIL if any row fails, else INCONCLUSIVE if any row is inconclusive, else PASS if any
  row passes, else NO-DATA.
- **The one scoring entry** is `gate_rs.score`. It takes the references only through the manifest, derives all three
  transcripts from the `logits` itself, and loads the tokenizer itself after checking the tokenizer files against
  `upstream.lock.json`. No run hands in text.
- **Known property of the floor.** The fp32 transcripts should hold several thousand words (171 segments; a guess), so
  one changed word is well below the 1e-3 floor.

## 6. Reported, not gated
**Who sees what, in this order.**
- `dev/rs_score.py` prints and writes the 14 rows and the verdict first, to `rs_verdict.json` in the data folder (never inside the
  checkout, which must stay clean for the later steps), and writes that file's
  sha256 to `rs_verdict.json.sha256`.
- `dev/rs_wer.py` refuses to start unless `rs_verdict.json` exists, its sha256 equals the recorded one and it holds a
  PASS, FAIL, INCONCLUSIVE or NO-DATA verdict. It writes that sha256 into its own output. A stopped run (section 9) has
  no gate verdict, so the word error step does not run for it.
- Nobody reads model transcripts or the word error rate before the gate verdict is written down. No run script or
  score script prints transcript text.

1. **Per channel.** Every row's value on the doctor items (114) and on the patient items (57) apart, with the verdict
   each would get. Labelled as not the gate.
2. **Word error rate against the human transcripts, for all three runs.** Pooled over all items and per channel.
   Every run is pooled over all items. A device transcript that is missing or unreadable in a complete run counts as
   empty, so every reference word is a deletion, and the output names these items. If a transcript of a reference run
   is missing, the word error step does not run. The bootstrap uses the same items.
   - **Hypothesis clean-up:** drop `{...}` and `[...]` markup, then `text.words`.
   - **Reference clean-up:** section 1 step 2, then `text.words`.
   - **Fillers:** remove `um umm uh uhh er erm hmm mm mhm` from both sides.
   - **Counting:** edits by `text.edits`.
   - **Not touched:** numbers and spellings, so "5" against "five" counts as an error, the same in every run.
3. **The device-fp32 difference.** The difference in pooled word error rate, device minus fp32, with a 95 %
   percentile interval from a bootstrap over the 57 consultations: 10,000 resamples,
   `numpy.random.default_rng(20261228)`, numpy version recorded. Also the number of items whose device transcript
   differs from fp32's, and the same for bf16.
4. **The run record.** Step times, peak memory and host load are kept in the run's own logs. They are not results and
   are not published.
5. **Speed, device only.** A separate step after the score, on the card, on item `rs001`. The figure is not taken from
   the gate run's log, which has too few comparable runs. It measures features + encoder + CTC head + argmax readback,
   with the pipeline's host step and the device time apart: median and p99 of 200 traced runs after 10 warm-ups, 3
   rounds. The length of `rs001` in seconds is given with the figure.
   - **The load label.** A round is quiet if the host's 1-minute load is below 1.5 and no other job holds its RAM lock
     at the round's start. A round that is not quiet is labelled so, and the label goes with the figure wherever it is
     shown.
   - No CPU timing is taken for publication.

**What stays on the test PC.** Model transcripts, reference texts and audio stay in the run's data folder, outside the
repository. The evidence holds metrics, counts, ids, sample ranges and hashes only.

## 7. Medical vocabulary: what the corpus tests and what it does not
**It tests** spoken primary-care English:
- **Vocabulary.** Presenting complaints, symptoms, history, common conditions (the 12 case-card types of the corpus
  paper's Table 1: cardiovascular 11, gastroenteritis 8, UTI 6, upper respiratory infection 6, migraine 6, dermatitis
  4, fever 4, anaphylactic reaction 3, mental health 3, otitis 2, asthma 2, physical injury 2), common drug names and
  plans.
- **Speakers.** British and Indian-accented clinicians on laptops. Patients with British, European and other accents
  on mobile phones in an office with background noise.
- **Audio.** It was Opus-compressed at the source.

**It does not test:**
- **Dictation.** MedASR is built for it, with spoken punctuation, section headings and dictated measurements.
- **Radiology.** The model card's own examples are radiology reports.
- **Specialist vocabulary.** Long drug names and procedures are absent or rare.
- **US-accented physicians on good microphones.** Most of the model card's training data is that.
- **Real patients.** The consultations are mock.
- **Medical-term accuracy.** No term list is applied. Google's "medical WER" is not reproduced.

So the word error rate of section 6 is a conversational figure under our normalisation. It is not comparable with
Google's dictation figures or with the corpus paper's Table 3.

## 8. What this check does not show
- Not MedASR's accuracy on dictation, not clinical fitness.
- Not the model paper's Temporal Posterior Fusion or the 6-gram language model.
- Each segment fits in one chunk, so the joins in longer recordings weren't checked on real speech.
- Not batch sizes above 1, not audio other than 16 kHz mono.

## 9. Stop and fault rules
No automatic retry. A hang stops the run.
- **The scripts.** Each step is one bash script with `set -eo pipefail` and `set -o noclobber`. It captures the exit
  status of its work and writes `RC=<status>` as the last line of that attempt's log. It refuses to start if one of
  its outputs exists, and every attempt keeps its own folder, logs and files. Nothing is deleted by a step.
- **The download.** An HTTP error, a stalled or over-long transfer (a time limit), a size mismatch or a hash mismatch
  stops it. There is no retry and no mirror, and the folder stays as it is.
- **Checks and selection.** A file that is not 16 kHz mono int16, a TextGrid with a tier count other than 1, a parse
  error, or a file with too few segments stops the check before any model run.
  - **A parser fix** is allowed once, as a written amendment that changes no rule or constant, before any model
    output, passed by two independent reviews. It is its own **amendment commit A**, made after the download and before
    the inputs commit I. F stays the registration commit. `GATES_RS.md` stays byte-identical; the amendment goes into its
    own file, `docs/GATES_RS_AMENDMENT_1.md`.
  - **A rule change** needs a new pre-registration.
- **Limits and locks.** The reference step runs under the host's RAM lock, `systemd-run --user --scope -p
  MemoryMax=16G`, `nice` and a 2 h timeout. The device step runs under the card's lock (`flock -n -E 75`), `nice`, a
  30 min timeout and a `MemoryMax=12G` scope. Exit 75 means the card was busy and nothing ran: try later, and never
  stop another job.
- **What kind of stop it was.**
  - **Infrastructure fault:** exit 124 (timeout: a hang), exit 137 (killed: a memory kill), or `NOC0 is hung` in that
    attempt's log. An attempt with no `RC=` line counts as one only if the host's record shows a card hang or a memory
    kill. A memory kill counts as an infrastructure fault if the host's record shows it, whatever the non-zero exit
    code. If the run ended RC=0, it is complete, and the record is reported beside the verdict.
  - **Code error or refusal:** any other non-zero exit. A plain Python error is a code error, not a card fault. It is
    not rerun as an infrastructure fault.
- **After a stop.** Nothing is rerun by a script. After an infrastructure fault the card is reset (`tt-smi -r 0`,
  inside the held lock) only to free it, and one rerun at the same commit is allowed, only on an explicit approval
  recorded before it starts. The stopped attempt's files are kept in the evidence. A reference step may be restarted
  the same way, into a new folder. Any other further run needs its own decision, recorded before it starts.
- **Complete or stopped.** The scorer reads the last line of the last device attempt's log.
  - **A hang first:** a device log that holds `NOC0 is hung` is "stopped, incomplete" even if it ends RC=0. A device log
    is the log of a step that runs on the card: the device step or the speed step. A `Traceback` in a log that ends RC=0
    is reported beside the verdict and doesn't change it. The scorer writes down "complete" or "stopped" before it opens
    any output file. One host test for each case.
  - **`RC=0`: the run is complete.** A required device output that is missing from a complete run fails its rows
    (section 5).
  - **Anything else, or no `RC=` line: "stopped, incomplete".** The run as a whole is never PASS or FAIL. Every
    measured row is still reported, over the items that have both a listed device file and references, and labelled so.
    The word error step does not run.
- **After a FAIL.** No setting is tuned on these segments. A fix needs its own pre-registration on segments not used
  here, drawn with a new seed; the same speakers would recur, and that is said.

## 10. Constants (machine-readable; `code/tt_medasr/tests/test_gate_rs_host.py` compares them with the code)
```json
{
  "K": 1.5,
  "floors": {"similarity": 1e-05, "relative_error": 0.002, "agreement": 0.001},
  "rows": ["sub_pcc", "sub_nrmse", "h4_pcc", "h4_nrmse", "h8_pcc", "h8_nrmse", "h12_pcc", "h12_nrmse",
           "enc_pcc", "enc_nrmse", "logits_pcc", "logits_nrmse", "frames_agreement", "words_agreement"],
  "keep_blocks": [4, 8, 12],
  "split": "rs",
  "corpus": {"repo": "babylonhealth/primock57", "commit": "cd2ac707ad03cb4d2531f4ec6b90c659bf4357c5",
             "files_tsv_sha256": "4fa88503540ccb6b41cd2175073abdbcc8f4d339c2ec9d4000452f4b1401b8a7"},
  "seed": "medasr-rs-2026-12-28",
  "per_file": {"doctor": 2, "patient": 1},
  "items": 171,
  "rate": 16000,
  "max_span_s": "19.5",
  "pad_s": "0.25",
  "min_utterance_s": "0.5",
  "chunk_s": 20.0,
  "stride_s": 2.0,
  "fillers": ["um", "umm", "uh", "uhh", "er", "erm", "hmm", "mm", "mhm"],
  "bootstrap": {"resamples": 10000, "seed": 20261228, "cluster": "consultation"},
  "profile": "accurate"
}
```
