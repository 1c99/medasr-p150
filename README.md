**Research use only. Not a medical device. Not for diagnosis or treatment.**

# MedASR medical speech recognition on Tenstorrent p150a

**Accuracy gate: PASS, 14 of 14 rows. On the same 171 doctor-patient conversation segments (PriMock57), Google's own pipeline has a word error rate of 0.4703 and the card 0.4713, about 47 errors per 100 words** (the card: doctor 0.447, patient 0.532). Deletions are the biggest part: 1,168 of the card's 2,000 word errors. The gate, registered before the data was downloaded, checks that the p150a computes what the CPU computes. The word error rates are the model's own on conversation, which it was not built for.

- **What Google built MedASR for.** Its model card calls it a speech-to-text model "pre-trained for medical dictation", "intended as a starting point for developers", "well-suited for dictation tasks involving medical terminologies, such as radiology dictation". It says the outputs "may include transcription errors and are not intended to directly inform clinical diagnosis, patient management decisions, treatment recommendations, or any other direct clinical practice applications" ([model card at `ae1e4845`](https://huggingface.co/google/medasr/blob/ae1e4845b4b07479735d93e1e591e566435b7104/README.md), gated).
- **20 of the card's transcripts, picked at random, read by an AI model, not by a clinician:** 9 of the 20 were affected: all 9 had a wrong medical term or number, and among them 5 also lost a long stretch at the start and 1 came back empty. Google's own pipeline also returns that one empty (0 scored words) ([`READ20_AI_COUNTS.md`](packaging/evidence/p150/wavefive-r7-9700x/rs/upstream-2026-12-29/read20/READ20_AI_COUNTS.md)).
- **Empty transcripts.** Google's own pipeline returns 12 of the 171 items empty; the card returns 14: the same 12, plus two items where the model's fp32 output is a single word; a 16-bit run of the same model on the CPU also returns 14 empty (not exactly the same items) ([`EMPTY_TRANSCRIPTS.md`](packaging/evidence/p150/wavefive-r7-9700x/rs/upstream-2026-12-29/EMPTY_TRANSCRIPTS.md)).

Google's MedASR (a 105 M-parameter Conformer with a CTC head, English, built for medical dictation) on one Tenstorrent Blackhole p150a: the encoder and the CTC head run on the card as one trace, the log-mel features on the host.

**Not for clinical use. Every transcript needs a person to check it.**

[![Code licence: Apache-2.0](https://img.shields.io/badge/code%20licence-Apache--2.0-blue)](LICENSE)
[![CI](https://github.com/1c99/medasr-p150/actions/workflows/ci.yml/badge.svg)](https://github.com/1c99/medasr-p150/actions/workflows/ci.yml)
[![tt-metal 18b718f8](https://img.shields.io/badge/tt--metal-18b718f8-6f42c1)](https://github.com/tenstorrent/tt-metal/tree/18b718f8cc9c9f15ecec754e28489d1dc915dd81)
[![Status: Runs on p150a](https://img.shields.io/badge/status-Runs%20on%20p150a-green)](#validation)

## What it does

- Transcribes 16 kHz mono English speech in 20 s chunks with greedy CTC decoding and no language model, batch 1, as Google's quick start runs it (`chunk_length_s=20`, `stride_length_s=2`).
- Runs on the card, as one trace per chunk: the convolution subsampler, the 17 Conformer blocks, the final LayerNorm and the CTC head. Runs on the host: the log-mel features, padding and masks, then the argmax, the joining of chunks and the CTC decode on the logits read back. The speed step also runs the argmax on the card and reads back only the token ids.
- The CPU reference is transformers 5.12.1's own `LasrForCTC`. The torch mirror the device code is written against equals it bit for bit on the checked inputs ([docs/M1.md](docs/M1.md)).
- Ships one precision profile, `accurate` (bf16 weights and matmul inputs, fp32 residual stream and LayerNorm, HiFi4), the one both gates measured ([docs/M2.md](docs/M2.md), [docs/ENGINEERING.md](docs/ENGINEERING.md)).
- No command-line transcriber and no server: the card runs through the gate's step scripts (`dev/rs_*.sh`).

## Results on Tenstorrent p150a

| measurement | median | p99 | card only, median | 1-minute load at start | label |
| --- | --- | --- | --- | --- | --- |
| `accurate`, one 18.3 s segment, round 1 | 23.14 ms | 24.01 ms | 20.97 ms | 2.34 | not quiet |
| `accurate`, the same segment, round 2 | 23.12 ms | 23.94 ms | 20.97 ms | 2.87 | not quiet |
| `accurate`, the same segment, round 3 | 23.06 ms | 23.86 ms | 20.97 ms | 2.80 | not quiet |

Measured on one Tenstorrent Blackhole p150a in the test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5), tt-metal v0.81.0-rc1 `18b718f8`, batch 1, on 2026-12-28. Source: [`SPEED.md`](packaging/evidence/p150/wavefive-r7-9700x/SPEED.md). Timed from the samples in memory to the token ids read back: log-mel features, upload, the traced encoder and CTC head, the argmax on the card, readback. 200 runs after 10 warm-ups per round, on the registered speed step's segment. **Every round is labelled "not quiet":** the PC's load average was above 1.5 at each start, and the gate calls a round quiet only below that (docs/GATES_RS.md section 6). Only the p150a's own times are shown. There is no NVIDIA comparison: we have no NVIDIA figure that times the same span on the same input.

## Quickstart

Host tests, on any machine with Python 3.12 and `uv`. They need no card and no weights: they compare this code with transformers' own classes on random weights.

```bash
git clone https://github.com/1c99/medasr-p150
cd medasr-p150
dev/host_env.sh python3.12
PYTHONPATH=code .venv/bin/python -m pytest -q -m "not device"
```

The weights: accept the HAI-DEF terms on [google/medasr](https://huggingface.co/google/medasr) with your own Hugging Face account and log in with `hf auth login`. Then, on a host with a p150a and tt-metal v0.81.0-rc1 (`18b718f8`) built in `$HOME/tt-metal`, with its Python environment in `$HOME/tt-metal/python_env`, download the pinned release files (no language model) and check them against `upstream.lock.json`.

```bash
dev/fetch_weights.sh ~/medasr-weights
```

Reproduce the real-speech check as a re-check. Get PriMock57 yourself with Git LFS (CC BY 4.0, about 2 GB). The step scripts take a lock file in your home folder (`~/.ram.lock` for the CPU references, `~/.p150.lock` for the card), run in a `systemd-run --user` memory scope and never overwrite an earlier attempt; `--recheck` skips the registration commit check and labels the output a re-check. The selection must equal the registered one. The references need torch 2.11.0+cpu and transformers 5.12.1 in that environment and count only in the canonical CPU environment (docs/GATES_RS.md section 3). The score reads the committed reference manifest, so references made on other CPUs or with other library builds can differ from it bit for bit, and then rows come out INCONCLUSIVE.

```bash
git lfs install
git clone https://github.com/babylonhealth/primock57 ~/primock57
git -C ~/primock57 checkout cd2ac707ad03cb4d2531f4ec6b90c659bf4357c5
R=~/medasr-recheck
bash dev/rs_select.sh ~/primock57 $R --recheck
bash dev/rs_refs.sh ~/medasr-weights ~/primock57 $R --recheck
bash dev/rs_device.sh ~/medasr-weights ~/primock57 $R --recheck
bash dev/rs_score.sh ~/medasr-weights ~/primock57 $R --recheck
bash dev/rs_wer.sh ~/medasr-weights ~/primock57 $R --recheck
```

## Validation

The real-speech check ([docs/GATES_RS.md](docs/GATES_RS.md)) compares three runs on the same 171 items: transformers' own MedASR classes in fp32 and in bfloat16 on the CPU, and the p150a.

Each item is one segment of one PriMock57 channel, at most 20 s, so one chunk: two from each doctor channel, one from each patient channel. A row passes when the p150a is at most 1.5 times as far from fp32 as the bfloat16 run is, plus a small floor (1e-5 for correlations, 2e-3 for relative errors, 1e-3 for agreements). The rule, the rows and the selection were committed before the corpus was downloaded, the inputs record and the reference manifest before the device run, and the result is the first complete run. The columns are distances from fp32; lower is closer.

**MedASR real-speech gate (v2 rule), profile `accurate`: PASS** (14 PASS of 14 rows; [`rs/run-2026-12-28/data/score/device-1/attempt-1/rs_verdict.json`](packaging/evidence/p150/wavefive-r7-9700x/rs/run-2026-12-28/data/score/device-1/attempt-1/rs_verdict.json)).

This says the p150a computes what the CPU computes, not that the transcripts are good: on these doctor-patient conversations Google's own pipeline has a word error rate of 0.4703 and the card 0.4713 (doctor 0.447, patient 0.532), and deletions are the biggest part of the errors.

| row | verdict | p150a | bf16 CPU | bound | p150a / bound |
| --- | --- | --- | --- | --- | --- |
| `sub_pcc` | PASS | 1.714e-05 | 1.799e-05 | 3.698e-05 | 46.3 % |
| `sub_nrmse` | PASS | 0.005941 | 0.006027 | 0.01104 | 53.8 % |
| `h4_pcc` | PASS | 2.587e-06 | 1.901e-05 | 3.852e-05 | 6.7 % |
| `h4_nrmse` | PASS | 0.002462 | 0.006202 | 0.0113 | 21.8 % |
| `h8_pcc` | PASS | 6.519e-06 | 2.554e-05 | 4.831e-05 | 13.5 % |
| `h8_nrmse` | PASS | 0.003779 | 0.007282 | 0.01292 | 29.2 % |
| `h12_pcc` | PASS | 8.051e-06 | 2.258e-05 | 4.388e-05 | 18.3 % |
| `h12_nrmse` | PASS | 0.004223 | 0.00677 | 0.01216 | 34.7 % |
| `enc_pcc` | PASS | 4.545e-05 | 8.868e-05 | 0.000143 | 31.8 % |
| `enc_nrmse` | PASS | 0.00957 | 0.01348 | 0.02223 | 43.1 % |
| `logits_pcc` | PASS | 4.507e-05 | 7.128e-05 | 0.0001169 | 38.5 % |
| `logits_nrmse` | PASS | 0.009583 | 0.01218 | 0.02027 | 47.3 % |
| `frames_agreement` | PASS | 0.001558 | 0.002596 | 0.004894 | 31.8 % |
| `words_agreement` | PASS | 0.01337 | 0.02188 | 0.03383 | 39.5 % |

- The p150a is closer to fp32 than the bf16 CPU run on every scored row. The p150a keeps the residual stream and LayerNorm in fp32 while the bfloat16 run rounds every operation, so these columns do not compare the arithmetic of the two chips.
- No row needs the floor to pass.
- `sub_nrmse` is closest to its bound, at 53.82 % of it.

**Word error rate against the human transcripts** (reported, not gated: [`rs_wer.json`](packaging/evidence/p150/wavefive-r7-9700x/rs/run-2026-12-28/data/wer/device-1/attempt-1/rs_wer.json), [`rs_upstream_counts.json`](packaging/evidence/p150/wavefive-r7-9700x/rs/upstream-2026-12-29/rs_upstream_counts.json)). Lower case, markup and fillers removed, numbers and spellings not normalised ("5" against "five" is an error), the same for every run. Greedy decoding, no language model.

| run | all (171 items) | doctor (114) | patient (57) |
| --- | --- | --- | --- |
| Google's own pipeline, one call per item | 0.4703 | 0.4467 | 0.5306 |
| fp32 CPU reference (the gate's) | 0.4703 | 0.4467 | 0.5306 |
| bfloat16 CPU (the gate's) | 0.4710 | 0.4471 | 0.5323 |
| the p150a | 0.4713 | 0.4474 | 0.5323 |

- The card's errors, from one minimum-edit alignment: 732 substitutions, 1,168 deletions and 100 insertions against 4,244 reference words.
- Google's pipeline and the gate's fp32 reference give the same text on every item (0 differ). The p150a's text differs from fp32 on 39 items, the bfloat16 run's on 55. The card minus fp32 is 0.0009, 95 % interval -0.0008 to 0.0026 (a bootstrap over the 57 consultations).
- On the 114 whole recordings, against each channel's whole transcript, Google's pipeline has 0.5142. That run also transcribes what the items leave out, so it is not comparable item by item ([docs/RS_UPSTREAM.md](docs/RS_UPSTREAM.md)).
- These figures are conversational, under our clean-up. They are not comparable with Google's dictation figures (docs/GATES_RS.md section 7).

The first gate, on synthetic speech from macOS voices ([docs/GATES.md](docs/GATES.md), [docs/M3.md](docs/M3.md)), also passed all 14 rows. Like the real-speech gate it compares the card with the CPU; the word error rates above are what the model gets on conversation. [docs/GATES.md](docs/GATES.md), [docs/GATES_RS.md](docs/GATES_RS.md) and their inputs records are the records as registered. docs/PLAN.md and docs/WORKLOADS.md, which docs/GATES.md names, are development notes and are not shipped.

## Limitations

- Built for dictation, checked on conversation: the PriMock57 consultations are mock primary-care conversations, and the word error rates on this page are conversational figures. No dictation, radiology or specialist vocabulary was tested (docs/GATES_RS.md section 7).
- Greedy CTC decoding only: the 6-gram language model in Google's release and the paper's Temporal Posterior Fusion are neither fetched nor run (docs/GATES_RS.md section 8).
- English only, 16 kHz mono, batch 1. Each checked segment fits in one 20 s chunk, so the joins of longer recordings were not checked on real speech.
- Speed: three rounds on one segment, all labelled "not quiet". No speed-up is claimed.
- Compiled and traced for one chunk shape: 20 s, padded to 512 encoder frames.
- The weights are Google's, under the HAI-DEF terms, which restrict use; they are not a medical device.

## Citation

Cite the model: Wu et al., "MedASR: An Open-Source Model for High-Accuracy Medical Dictation", [arXiv:2605.16555](https://arxiv.org/abs/2605.16555).

The data: A. Papadopoulos Korfiatis, F. Moramarco, R. Sarac, A. Savkov, "PriMock57: A Dataset Of Primary Care Mock Consultations", Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (2022), [arXiv:2204.00333](https://arxiv.org/abs/2204.00333).

## Model licence and weights

Unofficial port: not affiliated with or endorsed by Tenstorrent, Google or Babylon Health.

**No weights are in this repository, and none are re-hosted.** The weights are Google's [google/medasr](https://huggingface.co/google/medasr) at revision `ae1e4845`, a gated repository governed by the [Health AI Developer Foundations terms of use](https://developers.google.com/health-ai-developer-foundations/terms), including their use restrictions. You accept those terms on Hugging Face with your own account; `dev/fetch_weights.sh` then downloads the release files from Google's repository and checks them against `upstream.lock.json`.

The real-speech check used **PriMock57** (Papadopoulos Korfiatis et al., ACL 2022, [arXiv:2204.00333](https://arxiv.org/abs/2204.00333); [babylonhealth/primock57](https://github.com/babylonhealth/primock57) at `cd2ac707`), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We changed it for evaluation: 171 segments of at most 20 s cut from its recordings, transcribed and scored against its transcripts. This repository holds hashes, sample ranges, counts and metric values from it, and none of its audio or transcript text.

The only model transcripts shipped here are those of this port's own synthetic gate and development recordings, whose text is our own, written for this port (in m1_extract.json and the three m3_score records); no PriMock57 transcript and no transcript of Google's test audio is shipped.

The port code is Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)), with tt-metal's NOTICE in [NOTICE](NOTICE). It re-implements parts of [transformers](https://github.com/huggingface/transformers) 5.12.1 and of Google's [MedASR notebook](https://github.com/Google-Health/medasr) (both Apache-2.0).
