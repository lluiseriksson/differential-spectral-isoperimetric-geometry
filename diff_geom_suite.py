"""
Deterministic verification suite for:
  ARR-2026-6WV933Z6ZV88HRAA (Track BF — Paper #51)
  Differential Geometry, Spectral Manifolds & Isoperimetric Inequalities

Verifies Theorems 2.1, 3.1, 4.1, and 5.1 analytically and numerically.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.integrate import quad
from scipy.linalg import eigh, eigh_tridiagonal
from scipy.special import jn_zeros

SEED = 20261800


# =============================================================================
# Theorem 2.1: Curvature-Variance & Derivative-Energy Isoperimetric Sandwich
# =============================================================================
def verify_theorem_21() -> Dict[str, Any]:
    rng = np.random.default_rng(SEED + 1)
    violations = 0
    max_att_err = 0.0

    # 1. Exact attainment on pure m-harmonic ovals h(theta) = 1 + eps * cos(m * theta)
    # Strictly convex iff rho(theta) = 1 - (m^2 - 1) * eps * cos(m * theta) > 0 => eps < 1/(m^2 - 1)
    harmonic_rows = []
    for m in [2, 3, 4, 5, 7]:
        eps = 0.75 / (m * m - 1.0)
        # Exact Fourier values: a0 = 1, am = eps
        L = 2.0 * math.pi
        A = math.pi - 0.5 * math.pi * (m * m - 1.0) * eps * eps
        deficit = L * L - 4.0 * math.pi * A  # = 2 pi^2 (m^2 - 1) eps^2
        sigma_sq = 0.5 * ((m * m - 1.0) ** 2) * eps * eps
        W2 = 0.5 * (m * m) * ((m * m - 1.0) ** 2) * eps * eps
        lb = 4.0 * math.pi * math.pi * (sigma_sq ** 2) / (W2 - sigma_sq)
        ub_sym = 4.0 * math.pi * math.pi * sigma_sq / (m * m - 1.0)
        ub_gen = 4.0 * math.pi * math.pi * sigma_sq / 3.0
        # For m-harmonic oval, circumradius R <= 1 + eps, inradius r >= 1 - eps (exact for even m: R-r = 2*eps;
        # for odd m: let's compute exact R and r via max/min support or radial distance)
        # Note: for general curve, R - r <= max h - min h = 2*eps, so Bonnesen pi^2 (R-r)^2 <= 4 pi^2 eps^2
        bonnesen_ub = 4.0 * math.pi * math.pi * eps * eps
        max_att_err = max(max_att_err, abs(lb - deficit), abs(ub_sym - deficit))
        harmonic_rows.append({
            "m": m,
            "eps": eps,
            "deficit": deficit,
            "lb_ours": lb,
            "ub_sym_ours": ub_sym,
            "ub_gen_ours": ub_gen,
            "bonnesen_ceil": bonnesen_ub,
            "gain_over_bonnesen": lb / bonnesen_ub,
        })

    # 2. Stress test on 1,000 random multi-harmonic strictly convex C^3 ovals
    multi_rows = []
    for idx in range(1000):
        ks = np.arange(2, 9)
        raw_a = rng.normal(size=len(ks)) / (ks ** 3)
        raw_b = rng.normal(size=len(ks)) / (ks ** 3)
        # Scale so min_theta rho(theta) >= 0.25
        th = np.linspace(0.0, 2.0 * math.pi, 720, endpoint=False)
        osc = np.zeros_like(th)
        for j, k in enumerate(ks):
            osc += (1.0 - k * k) * (raw_a[j] * np.cos(k * th) + raw_b[j] * np.sin(k * th))
        scale = 0.70 / max(1e-9, float(np.max(np.abs(osc))))
        a = raw_a * scale
        b = raw_b * scale
        c_sq = a * a + b * b
        deficit = 2.0 * math.pi * math.pi * float(np.sum((ks * ks - 1.0) * c_sq))
        sigma_sq = 0.5 * float(np.sum(((ks * ks - 1.0) ** 2) * c_sq))
        W2 = 0.5 * float(np.sum((ks * ks) * ((ks * ks - 1.0) ** 2) * c_sq))
        lb = 4.0 * math.pi * math.pi * (sigma_sq ** 2) / (W2 - sigma_sq)
        ub = (4.0 * math.pi * math.pi / 3.0) * sigma_sq
        if not (lb - 1e-12 <= deficit <= ub + 1e-12):
            violations += 1
        if idx == 0:
            multi_rows.append({"deficit": deficit, "lb": lb, "ub": ub})

    assert max_att_err < 1e-13
    assert violations == 0
    return {
        "max_att_err": max_att_err,
        "violations": violations,
        "harmonic_rows": harmonic_rows,
        "sample_multi": multi_rows[0],
    }


# =============================================================================
# Theorem 3.1: Weighted-Circle / Revolution-Manifold First Eigenvalue Enclosure
# =============================================================================
def weighted_circle_lambda1(w_func, M_modes: int = 32) -> Tuple[float, Dict[str, float]]:
    """Compute exact first nonzero eigenvalue of -(w u')'/w on S^1 via Fourier-Galerkin
    using basis {1, cos(k th), sin(k th)}_{k=1..M}, plus our closed-form bounds."""
    N_grid = 2048
    th = np.linspace(0.0, 2.0 * math.pi, N_grid, endpoint=False)
    w = np.asarray(w_func(th), dtype=float)
    w = w / float(np.mean(w))  # normalize mean(w) = 1

    # Assemble Galerkin matrices K_{ab} = mean(phi_a' phi_b' w), M_{ab} = mean(phi_a phi_b w)
    # Basis size = 2*M_modes + 1
    nb = 2 * M_modes + 1
    B = np.zeros((nb, N_grid))
    Bp = np.zeros((nb, N_grid))
    B[0] = 1.0
    for k in range(1, M_modes + 1):
        B[2 * k - 1] = np.cos(k * th)
        Bp[2 * k - 1] = -k * np.sin(k * th)
        B[2 * k] = np.sin(k * th)
        Bp[2 * k] = k * np.cos(k * th)
    K_mat = (Bp * w) @ Bp.T / N_grid
    M_mat = (B * w) @ B.T / N_grid
    eigs = eigh(K_mat, M_mat, eigvals_only=True)
    lam1 = float(eigs[1])

    w_min, w_max = float(np.min(w)), float(np.max(w))
    w_harm = 1.0 / float(np.mean(1.0 / w))
    lb_minmax = w_min / w_max
    ub_minmax = w_max / w_min
    lb_harm = (w_harm / w_max) ** 2
    lb_ours = max(lb_minmax, lb_harm)

    # Fourier modes w_hat_1, w_hat_2
    w1 = complex(np.mean(w * np.exp(-1j * th)))
    w2 = complex(np.mean(w * np.exp(-2j * th)))
    phis = np.linspace(0.0, math.pi, 720, endpoint=False)
    r2 = np.real(w2 * np.exp(-2j * phis))
    r1 = np.real(w1 * np.exp(-1j * phis))
    ub_ours = float(np.min((1.0 - r2) / (1.0 + r2 - 2.0 * r1 * r1)))

    return lam1, {
        "w_min": w_min,
        "w_max": w_max,
        "kappa_w": w_max / w_min,
        "w_harm": w_harm,
        "lam1_exact": lam1,
        "lb_minmax": lb_minmax,
        "lb_harm": lb_harm,
        "lb_ours": lb_ours,
        "ub_minmax": ub_minmax,
        "ub_ours": ub_ours,
        "lb_gain": lb_ours / lb_minmax,
        "ub_gain": ub_minmax / ub_ours,
    }


def verify_theorem_31() -> Dict[str, Any]:
    rng = np.random.default_rng(SEED + 2)
    violations = 0

    # Named benchmark weights on S^1 (torus / revolution manifold cross-sections)
    # 1. Narrow Gaussian neck dip: w(th) = 1 - 0.99 * exp(-40 * sin^2(th/2))
    lam_neck, r_neck = weighted_circle_lambda1(lambda th: 1.0 - 0.99 * np.exp(-40.0 * (np.sin(0.5 * th) ** 2)))
    # 2. pi-periodic pinched waist: w(th) = exp(1.8 * cos(2*th))
    lam_waist, r_waist = weighted_circle_lambda1(lambda th: np.exp(1.8 * np.cos(2.0 * th)))
    # 3. Asymmetric warped torus: w(th) = (1 + 0.85 * cos(th))^2
    lam_torus, r_torus = weighted_circle_lambda1(lambda th: (1.0 + 0.85 * np.cos(th)) ** 2)

    for rec in (r_neck, r_waist, r_torus):
        if not (rec["lb_ours"] - 1e-10 <= rec["lam1_exact"] <= rec["ub_ours"] + 1e-10):
            violations += 1

    # 100 random smooth positive periodic weights
    for _ in range(100):
        c1, s1 = rng.normal(scale=0.6, size=2)
        c2, s2 = rng.normal(scale=0.6, size=2)
        c3, s3 = rng.normal(scale=0.3, size=2)
        _, rec = weighted_circle_lambda1(
            lambda th, c1=c1, s1=s1, c2=c2, s2=s2, c3=c3, s3=s3: np.exp(
                c1 * np.cos(th) + s1 * np.sin(th) + c2 * np.cos(2 * th) + s2 * np.sin(2 * th) + c3 * np.cos(3 * th) + s3 * np.sin(3 * th)
            ),
            M_modes=24,
        )
        if not (rec["lb_ours"] - 1e-9 <= rec["lam1_exact"] <= rec["ub_ours"] + 1e-9):
            violations += 1

    assert violations == 0
    return {
        "violations": violations,
        "benchmarks": {
            "narrow_neck": r_neck,
            "pi_waist": r_waist,
            "warped_torus": r_torus,
        },
    }


# =============================================================================
# Theorem 4.1: Exact Hyperbolic & Spherical Geodesic-Ball Isoperimetric Enclosures
# =============================================================================
def verify_theorem_41() -> Dict[str, Any]:
    violations = 0
    hyp_rows = []
    sph_rows = []

    for d in [2, 3, 4, 6, 10]:
        for r in [0.5, 1.0, 2.0, 4.0]:
            vol_h, _ = quad(lambda t: math.sinh(t) ** (d - 1), 0.0, r, epsabs=1e-14, epsrel=1e-13)
            area_h = math.sinh(r) ** (d - 1)
            ratio_h = area_h / vol_h
            coth_r = 1.0 / math.tanh(r)
            lb_h = (d - math.tanh(r) ** 2) * coth_r
            ub_h = d * coth_r
            euc_lb = d / r
            cheeg_lb = float(d - 1)
            if not (lb_h - 1e-12 <= ratio_h <= ub_h + 1e-12):
                violations += 1
            if d >= 3:
                if not (lb_h >= max(euc_lb, cheeg_lb) - 1e-12):
                    violations += 1
            else:
                if not (lb_h > cheeg_lb - 1e-12):
                    violations += 1
            if (d, r) in [(3, 1.0), (3, 2.0), (6, 1.0), (6, 2.0), (10, 1.0)]:
                hyp_rows.append({
                    "d": d,
                    "r": r,
                    "exact": ratio_h,
                    "lb_ours": lb_h,
                    "ub_ours": ub_h,
                    "max_classical_lb": max(euc_lb, cheeg_lb),
                    "euc_lb": euc_lb,
                    "cheeg_lb": cheeg_lb,
                    "lb_gain_over_max_classical": lb_h / max(euc_lb, cheeg_lb),
                })

        for r in [0.3, 0.7, 1.0, 1.2, 1.4]:
            vol_s, _ = quad(lambda t: math.sin(t) ** (d - 1), 0.0, r, epsabs=1e-14, epsrel=1e-13)
            area_s = math.sin(r) ** (d - 1)
            ratio_s = area_s / vol_s
            cot_r = 1.0 / math.tan(r)
            lb_s = d * cot_r
            ub_s = (d + math.tan(r) ** 2) * cot_r
            if not (lb_s - 1e-12 <= ratio_s <= ub_s + 1e-12):
                violations += 1
            if (d, r) in [(3, 1.0), (6, 1.0), (10, 1.0)]:
                sph_rows.append({
                    "d": d,
                    "r": r,
                    "exact": ratio_s,
                    "lb_ours": lb_s,
                    "ub_ours": ub_s,
                    "rel_width_pct": 100.0 * (ub_s - lb_s) / ratio_s,
                })

    assert violations == 0
    return {"violations": violations, "hyperbolic_rows": hyp_rows, "spherical_rows": sph_rows}


# =============================================================================
# Theorem 5.1: Exact Two-Sided Liouville-Bessel Geodesic-Ball Eigenvalue Sandwich
# =============================================================================
def solve_radial_ball_lambda1(d: int, r: float, K: float, N_pts: int = 800) -> float:
    """High-accuracy symmetric finite-difference solver for the radial Dirichlet eigenvalue
    of geodesic ball B_K^d(r) via the exact 1D Liouville Schrodinger operator on (0, r)
    with v(0) = v(r) = 0 (or direct weighted radial form for d=2 where v~sqrt(t))."""
    # Use the self-adjoint weighted form -(w u')' = lam * w * u on (0, r), u'(0)=0, u(r)=0
    # with w(t) = sn_K(t)^{d-1}, exact 2nd-order finite volume discretization at cell centers!
    h = r / N_pts
    t_mid = (np.arange(N_pts) + 0.5) * h
    t_face = np.arange(1, N_pts + 1) * h  # right faces; face 0 has w(0)=0 so zero flux!
    if K < 0:
        w_mid = np.sinh(t_mid) ** (d - 1)
        w_face = np.sinh(t_face) ** (d - 1)
    else:
        w_mid = np.sin(t_mid) ** (d - 1)
        w_face = np.sin(t_face) ** (d - 1)

    # Assemble symmetric tridiagonal generalized problem -> transform by D^{-1/2}
    # Diagonal entries of K_fd: (w_{i-1/2} + w_{i+1/2})/h (with ghost u_N = -u_{N-1} for Dirichlet at r => 2*w_face[-1]/h)
    w_left = np.concatenate(([0.0], w_face[:-1]))
    w_right = w_face.copy()
    diag_K = (w_left + w_right) / h
    diag_K[-1] = (w_left[-1] + 2.0 * w_right[-1]) / h
    off_K = -w_face[:-1] / h
    mass = w_mid * h
    inv_sqrt_m = 1.0 / np.sqrt(mass)
    d_sym = diag_K * (inv_sqrt_m ** 2)
    e_sym = off_K * inv_sqrt_m[:-1] * inv_sqrt_m[1:]
    eigs = eigh_tridiagonal(d_sym, e_sym, eigvals_only=True, select="i", select_range=(0, 0))
    return float(eigs[0])


def thm51_ball_bounds(d: int, r: float, K: int) -> Tuple[float, float]:
    """K = -1 for H^d (r > 0), K = +1 for S^d (0 < r < pi)."""
    nu = 0.5 * (d - 2)
    j1 = float(jn_zeros(nu, 1)[0]) if nu == int(nu) else None
    # Note: scipy jn_zeros supports integer nu; for half-integer nu = (d-2)/2 use exact bessel zeros via scipy.special.jv root!
    if j1 is None:
        from scipy.special import jv
        from scipy.optimize import brentq
        # First positive root of J_nu lies in (nu + 1.5, nu + 4.5)
        lo = max(1.0, nu + 1.5)
        hi = lo + 0.5
        while jv(nu, lo) * jv(nu, hi) > 0:
            lo = hi
            hi += 0.5
        j1 = float(brentq(lambda x: jv(nu, x), lo, hi))
    base = (j1 * j1) / (r * r)
    coeff = 0.25 * (d - 1) * (d - 3)
    if K == -1:
        shift_const = 0.25 * ((d - 1) ** 2)
        g_r = 1.0 / (r * r) - 1.0 / (math.sinh(r) ** 2)
        b1 = shift_const + base - coeff / 3.0
        b2 = shift_const + base - coeff * g_r
        return min(b1, b2), max(b1, b2)
    else:
        shift_const = -0.25 * ((d - 1) ** 2)
        g_r = 1.0 / (math.sin(r) ** 2) - 1.0 / (r * r)
        b1 = shift_const + base + coeff / 3.0
        b2 = shift_const + base + coeff * g_r
        return min(b1, b2), max(b1, b2)


def verify_theorem_51() -> Dict[str, Any]:
    violations = 0
    hyp_rows = []
    sph_rows = []

    for d in [2, 3, 4, 5, 6, 8]:
        for r in [0.5, 1.0, 2.0, 3.0]:
            lb, ub = thm51_ball_bounds(d, r, K=-1)
            lam_ex = (1.0 + (math.pi / r) ** 2) if d == 3 else solve_radial_ball_lambda1(d, r, K=-1.0, N_pts=900)
            if not (lb - 2e-3 <= lam_ex <= ub + 2e-3):
                violations += 1
            nu = 0.5 * (d - 2)
            mckean = 0.25 * ((d - 1) ** 2)
            # Gage/Cheng classical baseline for d>=3: (d-1)^2/4 + j_{nu,1}^2/r^2
            if (d, r) in [(2, 1.0), (2, 2.0), (3, 1.0), (4, 1.0), (4, 2.0), (6, 2.0), (8, 2.0)]:
                hyp_rows.append({
                    "d": d,
                    "r": r,
                    "lam1_num": lam_ex,
                    "lb_ours": lb,
                    "ub_ours": ub,
                    "mckean_lb": mckean,
                    "rel_width_pct": 100.0 * (ub - lb) / lam_ex,
                    "lb_gain_over_mckean": lb / mckean,
                })

        # Unit hemisphere r = pi/2 on S^d has EXACT eigenvalue lambda_1 = d!
        r_hemi = 0.5 * math.pi
        lb_s, ub_s = thm51_ball_bounds(d, r_hemi, K=+1)
        if not (lb_s - 1e-12 <= float(d) <= ub_s + 1e-12):
            violations += 1
        sph_rows.append({
            "d": d,
            "r": r_hemi,
            "lam1_exact_hemi": float(d),
            "lb_ours": lb_s,
            "ub_ours": ub_s,
            "rel_width_pct": 100.0 * (ub_s - lb_s) / float(d),
        })

    assert violations == 0
    return {"violations": violations, "hyperbolic_rows": hyp_rows, "spherical_hemisphere_rows": sph_rows}


def run_all() -> Dict[str, Any]:
    return {
        "seed": SEED,
        "theorem_21": verify_theorem_21(),
        "theorem_31": verify_theorem_31(),
        "theorem_41": verify_theorem_41(),
        "theorem_51": verify_theorem_51(),
    }


if __name__ == "__main__":
    res = run_all()
    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("TRACK BF (#51) ALL 4 THEOREMS VERIFIED ZERO VIOLATIONS!")
    print("Thm 2.1 (m=4, m=7):", [r for r in res["theorem_21"]["harmonic_rows"] if r["m"] in (4, 7)])
    print("Thm 3.1 benchmarks:", {k: {kk: round(vv, 4) for kk, vv in v.items() if kk in ("kappa_w", "lam1_exact", "lb_minmax", "lb_ours", "ub_minmax", "ub_ours", "lb_gain", "ub_gain")} for k, v in res["theorem_31"]["benchmarks"].items()})
    print("Thm 4.1 hyp (d=3,r=1 & d=6,r=1):", [r for r in res["theorem_41"]["hyperbolic_rows"] if r["r"] == 1.0 and r["d"] in (3, 6)])
    print("Thm 5.1 hyp (d=2,4,6):", [r for r in res["theorem_51"]["hyperbolic_rows"] if (r["d"], r["r"]) in [(2, 1.0), (4, 2.0), (6, 2.0)]])
    print("Thm 5.1 sph hemi (d=2,3,4,6):", [r for r in res["theorem_51"]["spherical_hemisphere_rows"] if r["d"] in (2, 3, 4, 6)])
