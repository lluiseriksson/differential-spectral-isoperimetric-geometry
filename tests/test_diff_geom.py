import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diff_geom_suite import (
    verify_theorem_21,
    verify_theorem_31,
    verify_theorem_41,
    verify_theorem_51,
)


def test_theorem_21_curvature_isoperimetric_sandwich():
    res = verify_theorem_21()
    assert res["violations"] == 0
    assert res["max_att_err"] < 1e-13
    m7 = [r for r in res["harmonic_rows"] if r["m"] == 7][0]
    assert abs(m7["gain_over_bonnesen"] - 24.0) < 1e-12


def test_theorem_31_weighted_circle_eigenvalue():
    res = verify_theorem_31()
    assert res["violations"] == 0
    assert res["benchmarks"]["narrow_neck"]["lb_gain"] > 15.0
    assert res["benchmarks"]["pi_waist"]["ub_gain"] > 30.0


def test_theorem_41_space_form_isoperimetric():
    res = verify_theorem_41()
    assert res["violations"] == 0
    d3 = [r for r in res["hyperbolic_rows"] if r["d"] == 3 and r["r"] == 1.0][0]
    assert d3["lb_gain_over_max_classical"] > 1.05


def test_theorem_51_liouville_bessel_ball_eigenvalue():
    res = verify_theorem_51()
    assert res["violations"] == 0
    d2 = [r for r in res["hyperbolic_rows"] if r["d"] == 2 and r["r"] == 1.0][0]
    assert d2["rel_width_pct"] < 0.3
