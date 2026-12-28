"""The selection rule of docs/GATES_RS.md section 1 and the inputs record of section 2, on made-up files."""

import hashlib
from decimal import Decimal as D

import numpy as np
import pytest

from tt_medasr import gate_rs, rs_select
from tt_medasr.rs_select import Stop

from .rs_fixtures import ITEMS, RATE, UTTERANCES, small_corpus, textgrid, write_wav


def utts(*spans):
    return [(D(a), D(b), "x") for a, b in spans]


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    return small_corpus(tmp_path, monkeypatch)


def test_markup_keeps_the_words_between_tags():
    assert rs_select.markup_free("<UNSURE>maybe this</UNSURE> <UNIN/> yes") == "maybe this yes"
    assert rs_select.markup_free("a<UNIN/>b") == "a b"


def test_utterances_drop_empty_ones_and_sort_by_start():
    got = rs_select.utterances([(D("3"), D("4"), "b"), (D("2"), D("3"), "<UNIN/>"), (D("0"), D("1"), " a ")])
    assert got == [(D("0"), D("1"), "a"), (D("3"), D("4"), "b")]


def test_candidate_durations_are_half_a_second_to_nineteen_and_a_half():
    spans = utts(("0", "0.49"), ("1", "1.5"), ("2", "21.5"), ("30", "49.51"))
    assert rs_select.candidates(spans) == [1, 2]


def test_the_run_grows_while_it_spans_at_most_19_5_s():
    spans = utts(("1", "2"), ("3", "4"), ("10", "20.5"), ("20.6", "21"))
    assert rs_select.segment(spans, 0, 10**7)[2] == 2  # 1 .. 20.5 is exactly 19.5 s
    spans = utts(("1", "2"), ("3", "4"), ("10", "20.51"))
    assert rs_select.segment(spans, 0, 10**7)[2] == 1


def test_padding_is_a_quarter_second_or_half_the_gap():
    spans = utts(("0", "1"), ("10", "11"), ("40", "41"))
    assert rs_select.segment(spans, 1, 10**7)[:2] == (int(9.75 * RATE), int(11.25 * RATE))
    near = utts(("0", "9.9"), ("10", "11"), ("40", "41"))  # utterance 1 alone; 0.05 s before it
    assert rs_select.segment(near, 1, 10**7)[0] == int(9.95 * RATE)
    overlap = utts(("0", "10.5"), ("10", "11"), ("10.8", "41"))
    assert rs_select.segment(overlap, 1, 10**7)[:2] == (10 * RATE, 11 * RATE)
    after = utts(("10", "11"), ("40", "41"))
    after[1] = (D("11.1"), D("40"), "x")
    assert rs_select.segment(after, 0, 10**7)[1] == int(11.05 * RATE)


def test_samples_are_floored_ceiled_and_clipped():
    spans = [(D("10.00001"), D("11.00001"), "x")]
    assert rs_select.segment(spans, 0, 10**7)[:2] == (156000, 180001)
    assert rs_select.segment(utts(("0.1", "1")), 0, 10**7)[0] == 0
    assert rs_select.segment(utts(("1", "2")), 0, 30000)[1] == 30000
    assert rs_select.segment(utts(("1", "20.49")), 0, 10**7)[:2] == (12000, 331840)
    long = [(D("1"), D("20.49999999"), "x")]
    first, last, _ = rs_select.segment(long, 0, 10**7)
    assert last - first <= rs_select.MAX_SAMPLES


def test_the_cap_of_one_chunk(monkeypatch):
    monkeypatch.setattr(rs_select, "PAD_S", D("2"))
    first, last, _ = rs_select.segment(utts(("5", "24")), 0, 10**7)
    assert last - first == 320000


def test_a_segment_outside_the_audio_stops():
    with pytest.raises(Stop, match="outside"):
        rs_select.segment(utts(("10", "11")), 0, 1000)


def test_rank_is_the_registered_hash():
    assert rs_select.rank("day1_consultation01_doctor", 3) == hashlib.sha256(
        b"medasr-rs-2026-12-28|day1_consultation01_doctor|3").hexdigest()


def test_pick_takes_rank_order_without_overlap():
    spans = utts(("0", "1"), ("30", "31"), ("60", "61"))
    order = sorted(range(3), key=lambda i: rs_select.rank("s", i))
    assert [p[2] for p in rs_select.pick("s", spans, 10**7, 2)] == order[:2]
    close = utts(("0", "1"), ("1.2", "2"), ("40", "41"))  # utterances 0 and 1 share one run
    got = rs_select.pick("s", close, 10**7, 2)
    assert got[0][0] >= got[1][1] or got[0][1] <= got[1][0]


def test_a_file_with_too_few_segments_stops():
    with pytest.raises(Stop, match="1 segments, 2 needed"):
        rs_select.pick("s", utts(("0", "1"), ("1.2", "2")), 10**7, 2)


@pytest.mark.parametrize("kwargs", [{"rate": 8000}, {"channels": 2}, {"width": 1}])
def test_another_audio_format_stops(tmp_path, kwargs):
    write_wav(tmp_path / "a.wav", np.zeros(800), **kwargs)
    with pytest.raises(Stop, match="not 16 kHz"):
        rs_select.read_wav((tmp_path / "a.wav").read_bytes(), "a")


def test_a_broken_or_truncated_wav_stops(tmp_path):
    with pytest.raises(Stop, match="not a PCM WAV"):
        rs_select.read_wav(b"junk", "a")
    write_wav(tmp_path / "a.wav", np.zeros(800))
    with pytest.raises(Stop, match="truncated"):
        rs_select.read_wav((tmp_path / "a.wav").read_bytes()[:-10], "a")


def test_selection(corpus):
    got = rs_select.select(corpus.folder)
    items = got["items"]
    assert [i["id"] for i in items] == [f"rs{n:03d}" for n in range(1, ITEMS + 1)]
    assert [(i["file"], i["start"]) for i in items] == sorted((i["file"], i["start"]) for i in items)
    assert sum(i["file"].endswith("_doctor.wav") for i in items) == 4
    assert rs_select.selection_bytes(rs_select.select(corpus.folder)) == rs_select.selection_bytes(got)
    assert set(got["excluded"].values()) == {0} and len(got["excluded"]) == 4
    audio = (corpus.folder / items[0]["file"]).read_bytes()
    assert items[0]["file_sha256"] == hashlib.sha256(audio).hexdigest()
    cut = rs_select.read_wav(audio, "a")[items[0]["start"]:items[0]["end"]]
    assert items[0]["sha256"] == hashlib.sha256(cut.tobytes()).hexdigest()


def test_words_count_fillers_and_unintelligible_spans_are_noted(corpus):
    got = rs_select.select(corpus.folder)
    texts = rs_select.reference_texts(corpus.folder, got)
    for i in got["items"]:
        assert i["words"] == len(texts[i["id"]].split()) and "<" not in texts[i["id"]]
        covers = i["start"] < 4.7 * RATE and i["end"] > 4.6 * RATE
        assert i["unintelligible"] is covers  # only the interval that holds nothing but <UNIN/>


def test_the_excluded_candidates_are_counted_per_file(corpus):
    path = corpus.folder / "transcripts/day1_consultation01_doctor.TextGrid"
    path.write_text(textgrid(UTTERANCES + [("6.2", "6.3", "short")]))
    got = rs_select.select(corpus.folder, tsv_sha256=corpus.refresh())
    assert got["excluded"]["audio/day1_consultation01_doctor.wav"] == 1


@pytest.mark.parametrize("damage, why", [
    (lambda c: (c.folder / "audio/day1_consultation01_doctor.wav").write_bytes(b"x"), "published"),
    (lambda c: (c.folder / "audio/day1_consultation01_doctor.wav").unlink(), "missing"),
    (lambda c: (c.folder / "transcripts/day1_consultation02_patient.TextGrid").write_text("x"), "published"),
    (lambda c: c.tsv.write_text(c.tsv.read_text() + "#\n"), "registered"),
])
def test_a_file_that_is_not_the_listed_one_stops(corpus, damage, why):
    damage(corpus)
    with pytest.raises(Stop, match=why):
        rs_select.select(corpus.folder)


@pytest.mark.parametrize("name", ["audio/day1_consultation01_doctor.wav",
                                  "transcripts/day1_consultation01_doctor.TextGrid"])
def test_a_file_of_the_right_size_with_another_hash_stops(corpus, name):
    data = bytearray((corpus.folder / name).read_bytes())
    data[-2] ^= 1
    (corpus.folder / name).write_bytes(bytes(data))
    with pytest.raises(Stop, match="published"):
        rs_select.select(corpus.folder)


def test_a_size_that_differs_from_the_list_stops(corpus):
    corpus.tsv.write_text(corpus.tsv.read_text().replace("\taudio\t224044\t", "\taudio\t224045\t", 1))
    with pytest.raises(Stop, match="published"):
        rs_select.select(corpus.folder, tsv_sha256=hashlib.sha256(corpus.tsv.read_bytes()).hexdigest())


@pytest.mark.parametrize("body", ["not a grid", textgrid(UTTERANCES, tiers=2)])
def test_a_transcript_that_does_not_parse_stops(corpus, body):
    (corpus.folder / "transcripts/day1_consultation01_doctor.TextGrid").write_text(body)
    with pytest.raises(Stop, match="parse error"):
        rs_select.select(corpus.folder, tsv_sha256=corpus.refresh())


def test_channel_and_item_counts_must_match(corpus, monkeypatch):
    monkeypatch.setattr(rs_select, "CONSULTATIONS", 3)
    with pytest.raises(Stop, match="3 doctor"):
        rs_select.select(corpus.folder)
    monkeypatch.setattr(rs_select, "CONSULTATIONS", 2)
    monkeypatch.setattr(rs_select, "ITEMS", 7)
    with pytest.raises(Stop, match="7 registered"):
        rs_select.select(corpus.folder)


def test_the_inputs_record(corpus):
    selection = rs_select.select(corpus.folder)
    record = rs_select.render_inputs(selection)
    assert hashlib.sha256(rs_select.selection_bytes(selection)).hexdigest() in record
    for word in ("alpha", "gamma", "epsilon", "theta"):
        assert word not in record
    lengths = [i["end"] - i["start"] for i in selection["items"] if i["file"].endswith("_doctor.wav")]
    words = sorted(i["words"] for i in selection["items"] if i["file"].endswith("_doctor.wav"))
    row = next(line for line in record.splitlines() if line.startswith("| doctor |"))
    assert [c.strip() for c in row.strip("|").split("|")] == [
        "doctor", "4", str(D(sum(lengths)) / RATE), str(sum(words)), str(sum(n < 80000 for n in lengths)),
        f"{(words[1] + words[2]) / 2:g}"]
    count = sum(i["unintelligible"] for i in selection["items"])
    assert f"`<UNIN/>` tags: {count}" in record
    rs_select.INPUTS_FILE.write_text(record)
    reg = gate_rs.registry()
    assert [(i["id"], i["file"], i["start"], i["end"], i["sha256"], i["words"]) for i in selection["items"]] == [
        (k, e["file"], e["start"], e["end"], e["sha256"], e["words"]) for k, e in reg.items()]


def test_the_step_writes_once_and_a_check_compares(corpus, tmp_path):
    rs_select.main([str(corpus.folder), str(tmp_path / "one")])
    record = rs_select.INPUTS_FILE.read_text()
    assert (tmp_path / "one/selection.json").is_file()
    with pytest.raises(Stop, match="exists"):
        rs_select.main([str(corpus.folder), str(tmp_path / "two")])
    rs_select.main([str(corpus.folder), str(tmp_path / "three"), "--check"])
    assert rs_select.INPUTS_FILE.read_text() == record
    rs_select.INPUTS_FILE.write_text(record.replace("rs001", "rs01"))
    with pytest.raises(Stop, match="does not give"):
        rs_select.main([str(corpus.folder), str(tmp_path / "four"), "--check"])


def test_the_step_never_overwrites_a_selection(corpus, tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "out/selection.json").write_text("kept")
    with pytest.raises(Stop, match="exists"):
        rs_select.main([str(corpus.folder), str(tmp_path / "out")])
    assert (tmp_path / "out/selection.json").read_text() == "kept"
