# medasr-p150: upstream's own pipeline on the gate's recordings

The gate (`docs/GATES_RS.md`) passed 14/14, with word error rates against the human transcripts of 0.4703 (fp32),
0.4710 (bf16) and 0.4713 (device). This step asks whether a figure near 0.47 belongs to the model on this audio, or to
this port or its scoring. It is **reported, not gated**. It changes no frozen file, rule or verdict.

## Upstream's recipe
- **Model card** (`README.md` of `google/medasr` at `ae1e4845`, "Run model with the pipeline API"; the same call is in
  the release's `notebook.ipynb`, cell "Run model with the pipeline API"):
  `pipe = pipeline("automatic-speech-recognition", model=model_id)`, then
  `pipe(audio, chunk_length_s=20, stride_length_s=2)`. Greedy CTC; transformers joins the chunks itself.
- **This step** passes each checked recording as a float32 array (int16 / 32768) instead of a file name: the test PC
  has no ffmpeg. For 16 kHz mono int16 audio that is the same input.
- **Scoring by upstream** (model card, "Evaluation"; notebook `normalize`): jiwer, lower case, `</s>` removed, only
  `[a-z0-9']`. Dictation markup and fillers stay as words.
- **The 6-gram language model is not run.** `lm_6.kenlm` is not in the release folder on the test PC and neither
  `pyctcdecode` nor `kenlm` is installed; nothing is downloaded. The model card reports it lowers WER on dictation.

## The runs

| run | what | units |
|---|---|---|
| `upstream_items` (a) | upstream's call on each pre-cut gate item | 171 items |
| `upstream_recordings` (b) | upstream's call on each full recording the items come from | 114 recordings |
| `fp32` | the gate's fp32 reference transcripts, from its saved logits | 171 items |
| `device` | the gate's device transcripts, from its saved logits | 171 items |

**(b) is not cut to the item spans.** A cut would not be exact: an encoder frame has no exact sample span, a word can
lie across a cut, and the CTC collapse runs over the joined sequence. So (b) is the word error rate of each whole
recording against the whole transcript of its channel (every utterance in time order, markup removed).

## What the numbers mean
- **Per run, all / doctor / patient:** reference words, substitutions, deletions, insertions, errors and WER, pooled.
  The normaliser and the edit count are those of `dev/rs_wer.py` (`{...}` and `[...]` dropped, `text.words`, fillers
  removed, `text.edits`). The split comes from one minimum-edit alignment (ties: diagonal, then delete, then insert);
  another tool can split the same total differently. The step stops if the split does not add up to `text.edits`.
- **It reproduces the gate first:** `fp32` and `device` must give the recorded reference words, WER (to 1e-12) and
  count of device transcripts differing from fp32 (`packaging/evidence/.../wer/device-1/attempt-1/rs_wer.json`), or
  the step stops.
- **`differs_from_fp32`:** for (a) and the device, how many items' transcripts differ as text and as words, and the
  word edits between them. If (a) is equal to fp32, the chunking and decoding of this port's references are upstream's.
- **`upstream_notebook_normaliser`:** WER under upstream's `normalize` (markup and fillers stay). The reference text
  is the same. The gap to `runs` is what the normaliser is worth. This block is in the development record only (see
  "The count files").
- **`jiwer_total_errors_equal`:** jiwer's total edits against ours, per run.

## Limits
- (a) and (b) are not comparable item by item: (b) also transcribes what the items leave out (long stretches without
  speech, the other speaker heard on the channel, speech marked `<UNIN/>`), and those words count as insertions.
- The reference transcripts are of conversation; MedASR is built for dictation (`docs/GATES_RS.md` section 7).
- Numbers and spellings are not normalised ("5" against "five" is an error), the same in every run.
- The pipeline runs on the test PC CPU with 4 threads, the dtype it loads by default (recorded in `facts_extract.json`), and
  the canonical CPU flags; the gate's references ran with 8 threads.
- WER from these recordings is not comparable with Google's dictation figures.

## Run it
On the test PC, in a fresh clone of the development repository with a clean checkout. It needs nothing but the gate's
data folders:

    bash dev/rs_upstream.sh <weights> <primock57> <gate-run> <out>

- **Python:** tt-metal's `python_env`, unchanged (`dev/env.sh`, `dev/canonical.sh`). No card.
- **Limits:** two steps in the public copy (run and score), three with the reading sheet. Each runs at `nice -n 10`
  with 4 threads (OMP, MKL, OpenBLAS, torch) in its own `systemd-run --user --scope` with `MemoryMax=8G`; time limits
  4 h, 1 h and 30 min, noclobber logs, no retry. The 4 threads are shared with other test PC jobs.
- **Output folder:** must not exist, and is outside the checkout. `log-run/`, `log-score/`, `log-sheet/` and
  `rs_upstream.json` hold counts and hashes. `hyp/` and `read20/sheet.txt` hold transcript text: they stay on the test
  PC, mode 600, and are never committed, copied or quoted.
- **Memory:** 8 GiB is enough by the gate run's own record; the pipeline runs on one recording at a time.

## Twenty transcripts read beside the references
The seed is `medasr-read20-2026-12-29`; the 20 ids are the first 20 of the 171 by `sha256("<seed>|<id>")`, fixed here
before any transcript was read: rs014 rs019 rs027 rs028 rs037 rs039 rs043 rs045 rs054 rs060 rs062 rs079 rs093 rs094 rs095 rs099 rs114 rs115 rs130 rs163

`read20/sheet.txt` gives, per item, the reference words, the device words, the (a) words, and the numbered word
differences of the device from the reference and from (a). The reader reads it **on the test PC** and fills
`read20/counts.tsv`: each device-reference difference goes into exactly one column, so each row adds up to
`device_errors`.

| column | a difference is counted here when |
|---|---|
| `medical_term_wrong` | a medical word (symptom, condition, drug, anatomy, test, dose unit) is wrong, missing or invented |
| `number_wrong` | a number, date, duration or dose value is wrong or missing |
| `name_or_filler` | a person or place name, or a filler or false start |
| `punctuation_or_normalisation_only` | the two sides say the same thing, written differently ("5" / "five", "ok" / "okay") |
| `real_other_error` | any other wrong, missing or added word |

Then, from the same checkout of the development repository (the public one does not ship `dev/rs_read20.py`):

    python dev/rs_read20.py count <out>/read20 <out>/read20/rs_read20_counts.json

It refuses a table that is not filled with whole numbers that add up. `rs_read20_counts.json` holds numbers only; it
and `rs_upstream.json` are the step's only outputs that may be committed. `dev/rs_read20.py` and
`rs_read20_counts.json` stay in the development record; the public copy of the counts is `read20/READ20_AI_COUNTS.md`.

## The count files
Every file in `packaging/evidence/p150/wavefive-r7-9700x/rs/upstream-2026-12-29/` holds counts and hashes only. The public
release ships these:
- `rs_upstream_counts.json`: `rs_upstream.json` without its `upstream_notebook_normaliser` block, with the full file's
  sha256 (`source_sha256`). The full file stays in the development record: its notebook-normaliser numbers are left
  out until a possible counting issue is settled.
- `read20/READ20_AI_COUNTS.md`: the reading counts. The 20 transcripts were read by an AI model, not by a clinician.
- `ALL_FILES.sha256`: the sha256 of the reading script and of its JSON tally, which stay in the development record.
- `facts_extract.json`: the run's `facts.json` without its host field.
- `EMPTY_TRANSCRIPTS.md`: how many items each run returns empty, and the ids of the 12 that every run returns empty.
  It is a copy of the development record `EMPTY_COUNTS.md` written without paths or folder names, with those ids added.
