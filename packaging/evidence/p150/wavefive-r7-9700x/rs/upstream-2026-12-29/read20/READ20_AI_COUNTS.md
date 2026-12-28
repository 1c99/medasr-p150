# Twenty of the card's transcripts: counts by an AI model, not a clinician

The split between filler and other errors depends on where the line is drawn.

20 of the card's 171 transcripts, picked by the seed `medasr-read20-2026-12-29` before any was read (docs/RS_UPSTREAM.md),
were read beside their human references by an AI model, not by a clinician. Counts only; no transcript text is here.
The JSON tally `rs_read20_counts.json` stays in the development record, sha256
`e1d609df81e6cc43a5a5d828bf697619812df81016c2b5a078e25020ef0199f2`. This file is the public record of the counts.

9 of the 20 were affected: all 9 had a wrong medical term or number, and among
them 5 also lost a long stretch at the start and 1 came back empty.

- A medical term: 6 (rs019 rs054 rs093 rs095 rs114 rs130). A number: 3 (rs027 rs028 rs043).
- The 5 that lost a long stretch of conversation at the start (rs019 rs027 rs028 rs043 rs114): together
  86 of the 187 `real_other_error` differences.
- The 1 that came back empty (rs114): 35 of the 287 differences. Google's own
  pipeline also returns it empty: it is one of the 12 items every run returns empty (`../EMPTY_TRANSCRIPTS.md`).

| column | differences (287 in all) | items with any |
| --- | --- | --- |
| `medical_term_wrong` | 9 | 6 |
| `number_wrong` | 6 | 3 |
| `name_or_filler` | 52 | 14 |
| `punctuation_or_normalisation_only` | 33 | 12 |
| `real_other_error` | 187 | 17 |

The columns are those of docs/RS_UPSTREAM.md, with one tie-break: a medical word wins over every other column.
The counts of the long stretches and the empty item come from the reader's notes, not from a field of the tally;
its per-item counts agree with them. The reading sheet holds transcript text and stays on the test PC; its sha256
is `62c03e85bc56aa4520aee0881c5237a9baa47ece1f82c2f6245c4bd9fc491955`.
