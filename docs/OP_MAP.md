# TTNN op map (plan; nothing here has run on a device)

One chunk, batch 1, padded to T = 512 encoder frames (16 tiles): 2057 mel frames. `features.padded_mel_frames(512)`.
On the CPU, padding plus the frame mask moves the real frames by about 1e-6 relative and keeps every argmax (random
weights; `test_padding_keeps_the_real_frames` holds it to 1e-4). One shape means one trace for any recording.

| step | on | plan | open question (measure in M2) |
|---|---|---|---|
| audio -> log-mel | host | `features.log_mel`, float64 | move to the card only if host time matters |
| dense_0 + ReLU | card | `ttnn.linear`, [1, 2057, 128] -> 512 | |
| conv_0, conv_1 (k5, s2) | card | `ttnn.conv1d`; fallback: 5 strided slices concatenated, then one matmul | conv config and L1 small use; accuracy of the first stage (Parakeet needed fp32 subsampling) |
| dense_1 | card | `ttnn.linear` 256 -> 512 | |
| LayerNorm (5 per block + 1) | card | `ttnn.layer_norm`, no bias | fused kernel error against a composite (Parakeet measured 1.5e-3 NRMSE on fp32 inputs for the fused one) |
| FFN | card | linear 512->2048, `silu`, linear 2048->512; `1.5 x + 0.5 y` | bf16 or bfp8 weights: 62 % of the multiply-adds |
| q, k, v, o | card | linear, then head split / concat | |
| RoPE | card | constant cos / sin [1, 1, 512, 64]; rotate-half is a slice at 32 (tile aligned), negate, concat | or fold the swap into doubled q/k weights |
| attention | card | `ttnn.transformer.scaled_dot_product_attention` with a mask, or matmul + softmax composite | tt-metal Parakeet found the SDPA `attn_mask` path wrong on its runtime; check against the CPU first |
| GLU | card | pointwise_conv1 as two matmuls (the two halves), `a * sigmoid(b)` | |
| depthwise k32 | card | (a) `ttnn.conv1d` with groups = 512; (b) 32 shifted copies, scaled and summed | see below |
| BatchNorm | card | folded into the depthwise weights and a bias (inference only; exact in real arithmetic) | |
| pointwise_conv2 | card | `ttnn.linear` | |
| CTC head | card | `ttnn.linear` 512 -> 512 (the 1x1 conv) | |
| argmax, stride cut, CTC collapse, tokenizer | host | read back [512, 512] logits | device argmax if the readback matters |

**Depthwise conv, the one non-obvious op.** tt-metal's Parakeet (`models/experimental/parakeet`, Apache-2.0, kernel
9) builds a stacked shift matrix and uses one matmul. At kernel 32 and T = 512 that matmul alone is 4.3 G
multiply-adds per block, 73 G for 17 blocks: more than the whole model (59 G at T = 512). So it is not the plan here;
(a) or (b) is, chosen by measurement.

**Precision.** To be chosen on development items only. Start: bf16 weights, fp32 accumulation, HiFi4; LayerNorm and
softmax fp32. bfp8 weights and HiFi2 are candidates for a second, ungated profile.

**Reuse.** tt-metal Parakeet shows Conformer blocks on Blackhole (Apache-2.0, to learn from, attribute if code is
taken). It is not the same model: relative-position attention and a 2-D subsampler there; RoPE and 1-D
convolutions here. tt-med-common: trace handling, the v2 gate and reference manifest.
