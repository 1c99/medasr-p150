"""The TextGrid reader on made-up files: both forms, both encodings, and every refusal."""

from decimal import Decimal

import pytest

from tt_medasr import textgrid

from .rs_fixtures import textgrid as long_form

INTERVALS = [("0", "1.25", 'say "hello" [now] 7'), ("1.25", "2.5e0", "")]
WANT = [(Decimal("0"), Decimal("1.25"), 'say "hello" [now] 7'), (Decimal("1.25"), Decimal("2.5"), "")]
SHORT = ('File type = "ooTextFile"\nObject class = "TextGrid"\n\n0\n2.5\n<exists>\n1\n"IntervalTier"\n"words"\n0\n2.5\n2\n'
         '0\n1.25\n"say ""hello"" [now] 7"\n1.25\n2.5\n""\n')


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])
def test_long_and_short_forms(encoding):
    assert textgrid.read(long_form(INTERVALS).encode(encoding)) == WANT
    assert textgrid.read(SHORT.encode(encoding)) == WANT


def test_big_endian_utf16():
    assert textgrid.read(b"\xfe\xff" + SHORT.encode("utf-16-be")) == WANT


@pytest.mark.parametrize("data, why", [
    (long_form(INTERVALS, tiers=2), "one tier"),
    (SHORT.replace('"IntervalTier"', '"TextTier"'), "interval tier"),
    (SHORT.replace('"TextGrid"', '"Pitch"'), "TextGrid"),
    (SHORT.replace('""\n', '"\n'), "unterminated"),
    (SHORT + "7\n", "counts"),
    (SHORT.replace("\n2\n0\n", "\n3\n0\n"), "expected"),
    (SHORT.replace("\n2\n0\n", "\n1\n0\n"), "counts"),
    (SHORT.replace("\n2\n0\n", "\n1.5\n0\n"), "counts"),
    (SHORT.replace("\n1.25\n2.5\n", "\n2.5\n1.25\n"), "ends before"),
    (SHORT.replace('"words"', "words"), "expected"),
])
def test_refusals(data, why):
    with pytest.raises(ValueError, match=why):
        textgrid.read(data.encode())


def test_bytes_that_are_not_utf8_are_refused():
    with pytest.raises(ValueError):
        textgrid.read(SHORT.encode() + b"\xff\x00\xc3")
