"""Experiment 2: General vs. Projective vs. Block-Diagonal Effect Stability Regimes."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

IMPL_DIR = Path(__file__).resolve().parents[1]
WORKSPACE_DIR = IMPL_DIR
if str(IMPL_DIR) not in sys.path:
    sys.path.insert(0, str(IMPL_DIR))

from src import (
    PALETTE,
    conditional_attention,
    configure_publication_matplotlib,
    general_sym_c4_witness,
    halmos_projective_extremizer,
    induced_positional_distribution,
    operator_norm,
    pure_state_density,
    random_density_matrix,
    random_unitary_conjugation_projector,
    rank2_projective_unitary_perturbation,
    save_figure_pair,
    theorem_bounds as tb,
    total_variation_distance,
    trace_distance,
    validate_effect,
    write_json,
)


def fit_loglog_slope(x: np.ndarray, y: np.ndarray) -> float:
    """Fit slope in unsaturated asymptotic regime."""
    slope, _ = np.polyfit(np.log10(x), np.log10(y), 1)
    return float(slope)


def run(config: Dict) -> Dict:
    t0 = time.perf_counter()
    cfg = config["exp02_effect_stability"]
    rng = np.random.default_rng(cfg["seed"])
    alphas = cfg["alphas"]
    deltas = np.logspace(np.log10(cfg["delta_min"]), np.log10(cfg["delta_max"]), cfg["num_delta_points"])

    rows = []
    # Explicit sharpness witnesses on C^4 (M=2 positional, d_s=2 semantic)
    e0 = np.eye(4, dtype=np.complex128)[:, 0]
    e1 = np.eye(4, dtype=np.complex128)[:, 1]
    e2 = np.eye(4, dtype=np.complex128)[:, 2]

    for alpha in alphas:
        psi = math.sqrt(alpha) * e0 + math.sqrt(1.0 - alpha) * e1
        rho_pure = pure_state_density(psi)
        # Positional witness on M=2, d_s=2 for TV: diagonal |0><0| + dE |1><1| (blocks in computational basis acting as positional here)
        E_gen = np.outer(e0, e0.conj())
        E_proj2 = np.outer(e0, e0.conj()) + np.outer(e2, e2.conj())  # rank-2 projector

        for dE in deltas:
            # 1. General witness: E_tilde = |0><0| + dE |1><1|
            Et_gen = E_gen + float(dE) * np.outer(e1, e1.conj())
            validate_effect(Et_gen)
            Q_g1, _ = conditional_attention(E_gen, rho_pure)
            Q_g2, a_gt = conditional_attention(Et_gen, rho_pure)
            obs_gen = trace_distance(Q_g1, Q_g2)
            low_g, up_g = tb.modulus_general_effect_bounds(alpha, float(dE))

            # 2. Projective rank-2 legacy witness vs exact C^4 Halmos extremizer (Thm 5.9(3))
            Et_proj = rank2_projective_unitary_perturbation(E_proj2, e2, e1, float(dE))
            Q_p1, _ = conditional_attention(E_proj2, rho_pure)
            Q_p2, a_pt = conditional_attention(Et_proj, rho_pure)
            obs_proj = trace_distance(Q_p1, Q_p2)
            low_p, up_p = tb.modulus_projective_effect_bounds(alpha, float(dE))
            P_h, Pt_h, rho_h = halmos_projective_extremizer(alpha, float(dE))
            Qh_1, _ = conditional_attention(P_h, rho_h, sqrt_E=P_h)
            Qh_2, _ = conditional_attention(Pt_h, rho_h, sqrt_E=Pt_h)
            obs_halmos = trace_distance(Qh_1, Qh_2)
            theo_proj_exact = tb.modulus_projective_exact(alpha, float(dE))

            # General cosine UB & symmetric 4D witness (Thm 5.9(2))
            theo_gen_cos_ub = tb.modulus_general_cosine_ub(alpha, float(dE))
            if alpha >= 0.5 * float(dE):
                Esym, Etsym, rhosym = general_sym_c4_witness(alpha, float(dE))
                Qs_1, _ = conditional_attention(Esym, rhosym)
                Qs_2, _ = conditional_attention(Etsym, rhosym)
                obs_sym = trace_distance(Qs_1, Qs_2)
            else:
                obs_sym = 0.0

            # 3. Block-diagonal positional TV witness on H_P (M=2, d_s=2): E0 = I_S, E1 = dE I_S
            # Use orthogonal |0>,|1> in M=2 directly: p(0) = alpha/(alpha + dE(1-alpha)), p_t(1) = dE(1-alpha)/(...)
            obs_tv = (float(dE) * (1.0 - alpha)) / (alpha + float(dE) * (1.0 - alpha))
            up_tv = tb.thm1_block_diagonal_tv_bound(0.0, float(dE), max(alpha, a_gt))

            # Random admissible projective samples (mixed rho in C^4)
            rand_proj_vals = []
            for _ in range(cfg["random_trials_per_point"]):
                rho_m = random_density_matrix(4, rng)
                Pt_r, actual_dE = random_unitary_conjugation_projector(E_proj2, float(dE), rng)
                a1r = float(np.real(np.trace(E_proj2 @ rho_m)))
                a2r = float(np.real(np.trace(Pt_r @ rho_m)))
                if a1r >= alpha and a2r >= alpha:
                    Qp_r1, _ = conditional_attention(E_proj2, rho_m)
                    Qp_r2, _ = conditional_attention(Pt_r, rho_m)
                    rand_proj_vals.append(trace_distance(Qp_r1, Qp_r2))
            rand_proj_max = max(rand_proj_vals) if rand_proj_vals else np.nan

            rows.append(
                {
                    "alpha": alpha,
                    "delta_E": float(dE),
                    "obs_general_witness": obs_gen,
                    "obs_sym_c4_witness": obs_sym,
                    "theo_general_lower": low_g,
                    "theo_general_cosine_ub": theo_gen_cos_ub,
                    "theo_general_upper": up_g,
                    "obs_proj2_witness": obs_proj,
                    "obs_halmos_proj_witness": obs_halmos,
                    "theo_proj_exact": theo_proj_exact,
                    "theo_proj_lower": low_p,
                    "theo_proj_upper": up_p,
                    "rand_proj_max": rand_proj_max,
                    "obs_blockdiag_tv": obs_tv,
                    "theo_tv_upper": up_tv,
                }
            )

    df = pd.DataFrame(rows)
    raw_path = WORKSPACE_DIR / "results" / "raw" / "exp02_effect_stability.csv"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(raw_path, index=False)

    # Fit slopes strictly in asymptotic regime delta_E <= alpha / 10 (for alpha = 0.01 -> delta_E <= 1e-3)
    slopes = {}
    for alpha in alphas:
        sub = df[(df["alpha"] == alpha) & (df["delta_E"] <= alpha * 0.05) & (df["obs_proj2_witness"] > 1e-12)]
        slopes[f"alpha_{alpha}"] = {
            "general_slope": fit_loglog_slope(sub["delta_E"].to_numpy(), sub["obs_general_witness"].to_numpy()),
            "projective_slope": fit_loglog_slope(sub["delta_E"].to_numpy(), sub["obs_proj2_witness"].to_numpy()),
            "halmos_projective_slope": fit_loglog_slope(sub["delta_E"].to_numpy(), sub["obs_halmos_proj_witness"].to_numpy()),
            "blockdiag_tv_slope": fit_loglog_slope(sub["delta_E"].to_numpy(), sub["obs_blockdiag_tv"].to_numpy()),
        }

    # Check violations across all rows
    gen_viol = float((df["obs_general_witness"] - df["theo_general_upper"]).max())
    sym_viol = float((df["obs_sym_c4_witness"] - df["theo_general_cosine_ub"]).max())
    proj_viol = float((df["obs_proj2_witness"] - df["theo_proj_upper"]).max())
    halmos_exact_dev = float(np.abs(df["obs_halmos_proj_witness"] - df["theo_proj_exact"]).max())
    tv_viol = float((df["obs_blockdiag_tv"] - df["theo_tv_upper"]).max())

    # Panel (b) saturation verification grid across both regimes (alpha <= 1/2 and alpha > 1/2)
    sat_alphas = [0.10, 0.25, 0.50, 0.75]
    sat_grid = np.linspace(0.0, 1.0, 101)
    sat_marker_dEs = np.linspace(0.05, 1.0, 10)
    sat_rows = []
    sat_max_dev = 0.0
    for sa in sat_alphas:
        for d_val in sat_marker_dEs:
            P_h, Pt_h, rho_h = halmos_projective_extremizer(sa, float(d_val))
            assert operator_norm(P_h - Pt_h) <= float(d_val) + 1e-11
            Qh1, _ = conditional_attention(P_h, rho_h, sqrt_E=P_h)
            Qh2, _ = conditional_attention(Pt_h, rho_h, sqrt_E=Pt_h)
            obs_s = trace_distance(Qh1, Qh2)
            ex_s = tb.modulus_projective_exact(sa, float(d_val))
            sat_max_dev = max(sat_max_dev, abs(obs_s - ex_s))
            sat_rows.append((sa, float(d_val), obs_s, ex_s))

    # Two-panel figure: (a) log-log scaling at alpha=1e-3, (b) exact projective saturation regimes
    configure_publication_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    s3 = df[df["alpha"] == alphas[-1]].sort_values("delta_E")
    ax1.loglog(s3["delta_E"], s3["theo_general_upper"], "--", color=PALETTE["blue"], lw=1.3, label=r"General upper $2\sqrt{\delta_E/\alpha}$")
    ax1.loglog(s3["delta_E"], s3["obs_general_witness"], "-", color=PALETTE["blue"], lw=1.7, label=r"General witness (slope $1/2$)")
    ax1.loglog(s3["delta_E"], s3["theo_proj_upper"], "--", color=PALETTE["vermillion"], lw=1.2, label=r"Projective asymptotic $2\delta_E/\sqrt{\alpha}$")
    ax1.loglog(s3["delta_E"], s3["theo_proj_exact"], "-", color=PALETTE["orange"], lw=1.8, label=r"Exact projective $\omega_{\mathcal{C}_{\mathrm{proj}}}$")
    ax1.loglog(s3["delta_E"].iloc[::2], s3["obs_halmos_proj_witness"].iloc[::2], "o", ms=4.2, color=PALETTE["orange"], label=r"4D Halmos witness (slope $1$)")
    ax1.loglog(s3["delta_E"], s3["obs_proj2_witness"], ":", color=PALETTE["purple"], lw=1.5, label=r"Phase IV rank-$2$ proj. witness")
    ax1.loglog(s3["delta_E"], s3["obs_blockdiag_tv"], "-.", color=PALETTE["green"], lw=1.5, label=r"Block-diag $D_{\mathrm{TV}}$ (slope $1$)")
    ax1.set_xlabel(r"Effect perturbation $\delta_E = \|E - \widetilde{E}\|_{\mathrm{op}}$")
    ax1.set_ylabel(r"Attention distortion ($\|\Delta\mathcal{Q}\|_1$ or $D_{\mathrm{TV}}$)")
    ax1.set_ylim(1e-6, 4.0)
    ax1.set_title(r"(a) Scaling separation at $\alpha = 10^{-3}$")
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, loc="lower right", fontsize=6.6)

    sat_colors = [PALETTE["blue"], PALETTE["vermillion"], PALETTE["orange"], PALETTE["green"]]
    for idx_a, sa in enumerate(sat_alphas):
        col = sat_colors[idx_a]
        exact_curve = [tb.modulus_projective_exact(sa, float(x)) for x in sat_grid]
        cap_label = r"2" if sa <= 0.5 else rf"{4*math.sqrt(sa*(1-sa)):.2f}"
        ax2.plot(sat_grid, exact_curve, "-", color=col, lw=1.7, label=rf"$\alpha={sa:.2f}$ (cap {cap_label})")
        pts_d = [r[1] for r in sat_rows if r[0] == sa]
        pts_y = [r[2] for r in sat_rows if r[0] == sa]
        ax2.plot(pts_d, pts_y, "o", ms=4.0, color=col)
        d_crit = math.sqrt(2.0 * sa) if sa <= 0.5 else 2.0 * math.sqrt(sa * (1.0 - sa))
        ax2.axvline(d_crit, color=col, ls=":", lw=0.9, alpha=0.65)
    ax2.axhline(2.0, color="0.35", ls="--", lw=1.0, label="Trace saturation $2$")
    ax2.set_xlabel(r"Projective perturbation $\delta_E = \|P - \widetilde{P}\|_{\mathrm{op}}$")
    ax2.set_ylabel(r"Exact projective modulus $\omega_{\mathcal{C}_{\mathrm{proj}}}$")
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 2.15)
    ax2.set_title(r"(b) Exact $\omega_{\mathcal{C}_{\mathrm{proj}}}$ and saturation regimes")
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, loc="lower right", fontsize=7.0)

    fig_paths = save_figure_pair(fig, "fig02_effect_stability_regimes", WORKSPACE_DIR / "figures")

    summary = {
        "experiment": "exp02_effect_stability",
        "fitted_asymptotic_slopes": slopes,
        "max_general_upper_violation": gen_viol,
        "max_sym_cosine_upper_violation": sym_viol,
        "max_projective_upper_violation": proj_viol,
        "max_halmos_exact_deviation": max(halmos_exact_dev, sat_max_dev),
        "max_tv_upper_violation": tv_viol,
        "raw_csv": str(raw_path),
        "figures": fig_paths,
        "elapsed_sec": time.perf_counter() - t0,
    }
    write_json(WORKSPACE_DIR / "results" / "processed" / "exp02_summary.json", summary)
    return summary


if __name__ == "__main__":
    cfg = json.loads((IMPL_DIR / "configs" / "experiment_config.json").read_text())
    print(json.dumps(run(cfg), indent=2))
