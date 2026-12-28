# Empty transcripts on the 171 items (a read-only count on the test PC, 2026-12-29 01:09; counts and ids only)

A copy of the development record `EMPTY_COUNTS.md` (sha256 `59a4d0dd0b79dc03979f692a60c28a2955110c12eb74de518e3aa7482fceb5f7`), its "How" paragraph
written without paths or folder names.

How: in a clean checkout of commit a119745, in an 8 GiB memory scope at nice 10 with 4 threads:
`rs_wer.transcripts(<weights>, <the gate run of 2026-12-28>, gate_rs.registry())` (the gate's own decoder, in memory),
the upstream run's item transcripts (`hyp_sha256.items` in `rs_upstream_counts.json`), and "empty" =
`rs_wer.hypothesis_words(t) == []` (the gate's normaliser). rc 0 both times; the tree stayed clean. No transcript text was printed.

| run | items | empty |
|---|---|---|
| Google's pipeline (upstream items) | 171 | 12 |
| fp32 CPU reference | 171 | 12 (the same 12) |
| bf16 CPU | 171 | 14: the 12 + rs159, rs162 |
| card | 171 | 14: the 12 + rs154, rs159 |

Nothing is empty upstream that is not empty on the card. Scored words in fp32 / bf16 / card: rs154 1 / 1 / 0; rs159 1 / 0 / 0.

The 12 ids every run returns empty (Google's pipeline, the fp32 reference, the bf16 run and the card):
rs007 rs016 rs020 rs030 rs068 rs087 rs114 rs121 rs127 rs135 rs144 rs147.
Listed by a second read-only count at commit a119745 (clean tree before and after) with the gate's own decoder and
normaliser, printing ids only; empty = `rs_wer.hypothesis_words(t) == []`.

The page's line: "Google's own pipeline returns 12 of the 171 items empty; the card returns 14: the same 12, plus two
items where the model's fp32 output is a single word; a 16-bit run of the same model on the CPU also returns 14 empty (not
exactly the same items)." A count only, no claim about the cause; the ids are in this file, off the page.
