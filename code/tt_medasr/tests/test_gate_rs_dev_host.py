"""Development repository only: the real-speech gate compares the same outputs as the earlier check."""

from tt_medasr import gate, gate_rs


def test_same_outputs():
    assert (gate_rs.KEEP, gate_rs.OUTPUTS, gate_rs.ROWS, gate_rs.WIDTH) == (gate.KEEP, gate.OUTPUTS, gate.ROWS,
                                                                            gate.WIDTH)
