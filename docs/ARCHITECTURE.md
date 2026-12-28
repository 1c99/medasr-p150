# MedASR: what the release runs

Written 2026-12-25 from public sources only. **No gated file of `google/medasr` was read** for this repository.
Sources, pinned in `upstream.lock.json`:

| short name | what |
|---|---|
| `transformers/` | transformers 5.12.1 (PyPI, Apache-2.0): `models/lasr/`, `pipelines/automatic_speech_recognition.py`. The model class of the release (`model_type: lasr_ctc`, from the Hub API) |
| paper | Wu, Variani, Bagby, Reddy, Pilgrim, "MedASR: An Open-Source Model for High-Accuracy Medical Dictation", arXiv 2605.16555v1 (CC BY 4.0) |
| card | the model card (developers.google.com/health-ai-developer-foundations/medasr/model-card) |
| repo | github.com/Google-Health/medasr @ `ad843cb` (Apache-2.0): quick-start notebook, serving code |
| Hub API | public metadata of google/medasr @ `ae1e4845`: file list, sizes, LFS hashes, parameter count |

## 1. The model
A 105 M-parameter Conformer encoder with a CTC head for English medical dictation. 16 kHz mono in, text with
dictation markup out (`[FINDINGS]`, `{period}`, `</s>`).

## 2. Path, for one 20 s chunk
| step | what | shape out |
|---|---|---|
| audio | float32 in [-1, 1] | 320000 |
| features (host) | 25 ms symmetric Hann frames every 10 ms, 512-point power spectrum, 128 Kaldi-mel bands 125-7500 Hz, `log(max(x, 1e-5))`; float64, no normalisation | 1998 x 128 |
| subsampler | Linear 128->512, ReLU; Conv1d 512->512 k5 s2, ReLU; Conv1d 512->256 k5 s2, ReLU; Linear 256->512. No padding | 497 x 512 |
| 17 blocks | section 3 | 497 x 512 |
| final | LayerNorm (no bias) | 497 x 512 |
| CTC head | 1x1 conv 512->512, with bias | 497 x 512 |
| decode (host) | argmax per frame; long audio: strides cut, chunks joined; repeats merged, blank (id 0) dropped; SentencePiece pieces | text |

The encoder frame rate is 25 Hz. A 20 s chunk gives **497** frames here (the paper says 500, the round figure).

## 3. One block
```
x = 1.5 x + 0.5 FFN(LN(x))          FFN: Linear 512->2048, SiLU, Linear 2048->512 (no bias)
x = x + MHSA(LN(x))                 8 heads of 64, RoPE (theta 10000, rotate-half), no bias, no causal mask
x = 2.0 x + 1.0 Conv(LN(x))         pointwise 512->1024, GLU, depthwise k32 "same" (15 left, 16 right),
                                    BatchNorm (running statistics), SiLU, pointwise 512->512 (no bias)
x = 1.5 x + 0.5 FFN(LN(x))
x = LN(x)
```
The residual weights (1.5 / 0.5 and 2.0 / 1.0) are the transformers defaults, not the Conformer paper's 1 / 0.5.
With padding, padded frames are zeroed before the depthwise conv and masked as attention keys.

## 4. Parameters
| part | values |
|---|---|
| subsampler | 2,164,480 |
| 17 blocks x 6,049,280 | 102,837,760 |
| final LayerNorm, CTC head | 512 + 262,656 |
| BatchNorm running mean and variance | 17,408 |
| **total float32 values** | **105,282,816**, equal to the Hub API's count for the release's safetensors |

## 5. What is confirmed, and what is not
- Confirmed by the paper: 17 layers, width 512, 8 heads, RoPE, 128 log-mel every 10 ms with 25 ms windows, two
  stride-2 kernel-5 convolutions, 512-token SentencePiece vocabulary, CTC.
- Consistent with the parameter count: the weight shapes above give exactly the release's total. A matching total
  does not prove each shape; loading the release with `strict=True` will.
- **Not yet checked against the release** (they do not change a shape; its `config.json` and
  `preprocessor_config.json` are gated): the residual weights, the activation, rope theta, the mel settings.
  `config.check_release` must pass before weights are used.
- The paper says biases were removed from "all layer normalization and dense layers"; the transformers subsampler
  and CTC head have biases, and only with them does the parameter count match.

## 6. Long audio: two different recipes
- **Public code** (card, notebook): the transformers pipeline, 20 s chunks, 2 s strides, frames of the overlap
  dropped. This port mirrors it (`code/tt_medasr/chunking.py`).
- **Paper** section 2.3, Temporal Posterior Fusion: 20 s windows at a smaller stride, the posteriors of the windows
  that cover a frame averaged with Hann weights. Not in the pipeline; not in this port yet.

## 7. The vendor's accuracy figures (not ours)
Word error rate on Eye Gaze: 6.6 % greedy and 5.2 % with the 6-gram model (card); 6.0 % and 5.2 % (paper table 2,
which uses its fusion decoding). RAD-DICT: 6.6 / 4.6 % (card), 5.4 / 4.6 % (paper). The private sets cannot be
reproduced. Fine-tuning data: "4,500+ hours" (paper), "approximately 5000 hours" (card). Limits named by the card:
English only, mostly US-raised native speakers, more men, good microphones; not for direct clinical use.
