"""Generate publication-quality vector figures for Track BF (ARR-2026-6WV933Z6ZV88HRAA)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from diff_geom_suite import thm51_ball_bounds, solve_radial_ball_lambda1

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)


def make_figures() -> None:
    res = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "font.size": 9.5,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.5,
        "legend.fontsize": 7.8,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    # ------------------------------------------------------------------
    # Figure 1: (a) Thm 2.1 Planar isoperimetric deficit vs Bonnesen on m-harmonic ovals
    #           (b) Thm 3.1 Weighted S^1 / revolution manifold eigenvalue bounds (log bar)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.85), dpi=300)

    ms = np.arange(2, 11)
    gain_bonn = 0.5 * (ms * ms - 1.0)
    ax1.plot(ms, gain_bonn, color="#0B5394", marker="o", ms=5.0, lw=2.2,
             label=r"Thm. 2.1 exact gain $(m^2-1)/2$ over Bonnesen")
    ax1.axhline(1.0, color="#B45309", lw=1.6, ls="--", label=r"Bonnesen baseline $\pi^2(R-r)^2 = 4\pi^2\varepsilon^2$")
    for m_pt in (2, 4, 7, 10):
        g_pt = 0.5 * (m_pt * m_pt - 1.0)
        dx = -16 if m_pt == 7 else -8
        ax1.annotate(f"{g_pt:.1f}x", (m_pt, g_pt), textcoords="offset points", xytext=(dx, 8),
                     fontsize=7.8, color="#0B5394", fontweight="bold")
    ax1.set_xlabel(r"Harmonic symmetry order $m$ of oval $h(\theta)=1+\varepsilon\cos(m\theta)$")
    ax1.set_ylabel(r"Lower-bound tightening ratio over Bonnesen")
    ax1.set_title(r"(a) Exact planar deficit gain vs. Bonnesen ($h=1+\varepsilon\cos m\theta$)")
    ax1.set_ylim(0, 58)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax1.grid(True, alpha=0.25)

    bm = res["theorem_31"]["benchmarks"]
    keys = ["narrow_neck", "pi_waist", "warped_torus"]
    labels = ["Narrow neck\n" + r"($\kappa_w=100$)", r"$\pi$-waist" + "\n" + r"($\kappa_w=36.6$)", "Warped torus\n" + r"($\kappa_w=152$)"]
    x = np.arange(3)
    w = 0.16
    ax2.bar(x - 2*w, [bm[k]["ub_minmax"] for k in keys], width=w, color="#B91C1C", label=r"Min-max upper $w_{\max}/w_{\min}$")
    ax2.bar(x - 1*w, [bm[k]["ub_ours"] for k in keys], width=w, color="#0B5394", label="Thm. 3.1 Fourier upper")
    ax2.bar(x,       [bm[k]["lam1_exact"] for k in keys], width=w, color="#0F766E", label=r"Exact $\lambda_1(w)$")
    ax2.bar(x + 1*w, [bm[k]["lb_ours"] for k in keys], width=w, color="#2563EB", alpha=0.72, label="Thm. 3.1 harmonic/min-max lower")
    ax2.bar(x + 2*w, [bm[k]["lb_minmax"] for k in keys], width=w, color="#9CA3AF", label=r"Min-max lower $w_{\min}/w_{\max}$")
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel(r"Eigenvalue $\lambda_1(w)$ (log scale)")
    ax2.set_title(r"(b) Weighted $S^1$ eigenvalue enclosure ($116\times$--$180\times$ tighter)")
    ax2.set_ylim(2e-3, 1.5e4)
    ax2.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94, fontsize=6.9)
    ax2.grid(True, axis="y", which="both", alpha=0.22)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig1_isoperimetric_and_circle.pdf", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: (a) Thm 4.1 Hyperbolic geodesic-ball A/V sandwich (d=6)
    #           (b) Thm 5.1 Liouville-Bessel Dirichlet lambda_1 on H^4(r) vs McKean
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.85), dpi=300)

    rs = np.linspace(0.35, 3.0, 120)
    d_iso = 6
    from scipy.integrate import quad
    ex_av = [math.sinh(r) ** (d_iso - 1) / quad(lambda t: math.sinh(t) ** (d_iso - 1), 0.0, r)[0] for r in rs]
    lb_av = [(d_iso - math.tanh(r) ** 2) / math.tanh(r) for r in rs]
    ub_av = [d_iso / math.tanh(r) for r in rs]
    cl_av = [max(d_iso / r, d_iso - 1.0) for r in rs]

    ax1.plot(rs, ub_av, color="#B91C1C", lw=1.7, ls="--", label=r"Thm. 4.1 upper $d\coth r$")
    ax1.plot(rs, ex_av, color="#111827", lw=2.0, label=r"Exact $A_{-1}(r)/V_{-1}(r)$ ($d=6$)")
    ax1.plot(rs, lb_av, color="#0B5394", lw=2.0, ls="-.", label=r"Thm. 4.1 lower $(d-\tanh^2 r)\coth r$")
    ax1.plot(rs, cl_av, color="#B45309", lw=1.6, ls=":", label=r"Classical $\max(d/r,\; d-1)$")
    ax1.fill_between(rs, lb_av, ub_av, color="#0B5394", alpha=0.08)
    ax1.set_xlabel(r"Geodesic ball radius $r$")
    ax1.set_ylabel(r"Isoperimetric ratio $A_{-1}(r)/V_{-1}(r)$")
    ax1.set_title(r"(a) Hyperbolic ball $A/V$ sandwich in $\mathbb{H}^6$")
    ax1.set_ylim(4.0, 21.0)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax1.grid(True, alpha=0.25)

    rs2 = np.linspace(0.6, 3.2, 24)
    d_eig = 4
    lam_num = [solve_radial_ball_lambda1(d_eig, float(r), K=-1.0, N_pts=400) for r in rs2]
    bnds = [thm51_ball_bounds(d_eig, float(r), K=-1) for r in rs2]
    lbs_e = [b[0] for b in bnds]
    ubs_e = [b[1] for b in bnds]
    mckean = [0.25 * (d_eig - 1) ** 2 for _ in rs2]

    ax2.semilogy(rs2, ubs_e, color="#B91C1C", lw=1.8, ls="--", label="Thm. 5.1 Liouville–Bessel upper")
    ax2.semilogy(rs2, lam_num, color="#111827", lw=1.8, label=r"Exact radial $\lambda_1(B_{-1}^4(r))$")
    ax2.semilogy(rs2, lbs_e, color="#0B5394", lw=1.9, ls="-.", label="Thm. 5.1 Liouville–Bessel lower")
    ax2.semilogy(rs2, mckean, color="#B45309", lw=1.6, ls=":", label=r"McKean floor $(d-1)^2/4 = 2.25$")
    ax2.fill_between(rs2, lbs_e, ubs_e, color="#0B5394", alpha=0.10)
    ax2.set_xlabel(r"Geodesic ball radius $r$")
    ax2.set_ylabel(r"First Dirichlet eigenvalue $\lambda_1(B_{-1}^4(r))$")
    ax2.set_title(r"(b) Liouville–Bessel eigenvalue sandwich in $\mathbb{H}^4$")
    ax2.set_ylim(1.5, 65.0)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax2.grid(True, which="both", alpha=0.22)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig2_spaceform_isoperimetric_and_spectrum.pdf", bbox_inches="tight")
    plt.close(fig)
    print("GENERATED BOTH VECTOR PDF FIGURES FOR TRACK BF!")


if __name__ == "__main__":
    make_figures()
