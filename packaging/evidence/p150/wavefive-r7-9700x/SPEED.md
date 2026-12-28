# p150a speed, 2026-12-28

Times of this port on one Tenstorrent Blackhole p150a. tt-metal v0.81.0-rc1, commit `18b718f8cc9c9f15ecec754e28489d1dc915dd81`. Batch 1. Measured 2026-12-28 on the test PC, at the manifest commit `c0297da`. Every round is labelled "not quiet": the 1-minute load was 1.5 or more at its start. No speed-up is claimed.

## The registered speed step (docs/GATES_RS.md section 6 item 5)

Item `rs001`, 18.290875 s of audio, one chunk. 200 timed runs after 10 warm-ups per round. Median / p99 in ms.

The span, as the record states it: features + encoder + CTC head + argmax readback, batch 1; features_host is the pipeline's own host step.

| round | label | 1-minute load at start | total | features_host | upload | device | readback |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | not quiet | 2.34 | 23.144 / 24.010 | 1.745 / 2.516 | 0.340 / 0.482 | 20.973 / 20.996 | 0.095 / 0.146 |
| 2 | not quiet | 2.87 | 23.118 / 23.942 | 1.729 / 2.461 | 0.350 / 0.427 | 20.970 / 21.002 | 0.093 / 0.147 |
| 3 | not quiet | 2.80 | 23.056 / 23.863 | 1.643 / 2.355 | 0.349 / 0.430 | 20.968 / 20.998 | 0.091 / 0.151 |

Source: [`rs/run-2026-12-28/data/speed/attempt-1/rs_speed.json`](rs/run-2026-12-28/data/speed/attempt-1/rs_speed.json), written by `dev/rs_speed.py`.

## Development rounds of the synthetic gate (docs/M3.md)

One 20 s chunk of development audio, the same span, 200 timed runs after 10 warm-ups. Median in ms.

| record | 1-minute load before | total | device |
| --- | --- | --- | --- |
| [`speed/dev_r1.json`](speed/dev_r1.json) | 2.38 | 23.912 | 20.956 |
| [`speed/dev_r2.json`](speed/dev_r2.json) | 2.51 | 24.029 | 20.956 |
| [`speed/dev_r3.json`](speed/dev_r3.json) | 2.45 | 23.980 | 20.958 |

## Records not in this repository

CPU timings of the same development rounds (docs/GATES.md 6.4). Each is kept in the development record.

| file | sha256 |
| --- | --- |
| `speed/canon8_r1.json` | `66df7f0e320bb7c79c9a86c2c1ca64406c3b79067db9ef16c2273cbb79e15442` |
| `speed/canon8_r2.json` | `92263c538630352c1bb479271c4a5ea97a238d2a63ace57cc2b5e8b056985e5b` |
| `speed/canon8_r3.json` | `95bbcae7d8b7fe1336f09f6a13c59932c076fa0f8cb526e096c5154597346f9d` |
| `speed/native8_r1.json` | `3ed86e4f74e68cdb42a6191777ef6aa012de773dde615b3a608168bf4aa713a3` |
| `speed/native8_r2.json` | `006a29b7be2f43aba8d3352162f8b847a5a55ff2d04206e708de71be95f11bac` |
| `speed/native8_r3.json` | `0666b588aec179d0f48c9fe316c54b4f4222f51a96109ab57f0361b9973ecbf5` |
