"""Experiment 7: Coherent vs. Block-Diagonal Contextual Expressivity Separation."""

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
    block_diagonal_effect,
    conditional_attention,
    configure_publication_matplotlib,
    contextual_pure_state,
    fourier_positional_vector,
    operator_schmidt_rank,
    pure_state_density,
    random_effect,
    save_figure_pair,
    scalar_diagonal_effect,
    semantic_marginal,
    symmetric_swap_projector,
    trace_distance,
    validate_effect,
    write_json,
)


def run(config: Dict) -> Dict:
    t0 = time.perf_counter()
    cfg = config["exp07_coherent_expressivity"]
    rng = np.random.default_rng(cfg["seed"])

    thetas = np.linspace(0.0, 2.0 * math.pi, cfg["num_phases"])
    M, d_s = 2, 2
    phi0 = np.array([1.0, 0.0], dtype=np.complex128)
    phi1_base = np.array([0.0, 1.0], dtype=np.complex128)

    # Effects: scalar diagonal, arbitrary operator-valued diagonal, and coherent rank-1 projector
    E_scalar = scalar_diagonal_effect([0.8, 0.5], M, d_s)
    E_diag = block_diagonal_effect([random_effect(d_s, rng, eig_floor=0.25), random_effect(d_s, rng, eig_floor=0.25)], M)
    p_plus = (fourier_positional_vector(0, 2) + fourier_positional_vector(1, 2)) / math.sqrt(2.0)
    E_coh = np.kron(np.outer(p_plus, p_plus.conj()), np.eye(d_s, dtype=np.complex128))
    validate_effect(E_coh, name="E_coh")

    # Reference state at theta = 0
    rho_ref = pure_state_density(contextual_pure_state(2, [phi0, phi1_base], M=M))
    sig_sc_ref = semantic_marginal(conditional_attention(E_scalar, rho_ref)[0], M, d_s)
    sig_dg_ref = semantic_marginal(conditional_attention(E_diag, rho_ref)[0], M, d_s)
    sig_ch_ref = semantic_marginal(conditional_attention(E_coh, rho_ref, sqrt_E=E_coh)[0], M, d_s)

    phase_rows = []
    for th in thetas:
        rho_th = pure_state_density(contextual_pure_state(2, [phi0, np.exp(1.0j * th) * phi1_base], M=M))
        sig_sc = semantic_marginal(conditional_attention(E_scalar, rho_th)[0], M, d_s)
        sig_dg = semantic_marginal(conditional_attention(E_diag, rho_th)[0], M, d_s)
        sig_ch = semantic_marginal(conditional_attention(E_coh, rho_th, sqrt_E=E_coh)[0], M, d_s)

        # Closest trace distance to convex hull conv{|0><0|, |1><1|} for diagonal |0><0| + ...: analytic min over p in [0,1]
        # Convex hull matrices are diag(p, 1-p). Distance between |psi_+><psi_+| and diag(p,1-p) is minimized at p=1/2 -> 1.0!
        dist_conv_ch = min(trace_distance(sig_ch, np.diag([p, 1.0 - p]).astype(np.complex128)) for p in np.linspace(0, 1, 41))
        dist_conv_sc = min(trace_distance(sig_sc, np.diag([p, 1.0 - p]).astype(np.complex128)) for p in np.linspace(0, 1, 41))

        phase_rows.append(
            {
                "theta": float(th),
                "coh_purity": float(np.real(np.trace(sig_ch @ sig_ch))),
                "scalar_purity": float(np.real(np.trace(sig_sc @ sig_sc))),
                "diag_purity": float(np.real(np.trace(sig_dg @ sig_dg))),
                "coh_phase_shift_dist": trace_distance(sig_ch, sig_ch_ref),
                "scalar_phase_shift_dist": trace_distance(sig_sc, sig_sc_ref),
                "diag_phase_shift_dist": trace_distance(sig_dg, sig_dg_ref),
                "coh_dist_to_convex_hull": dist_conv_ch,
                "scalar_dist_to_convex_hull": dist_conv_sc,
            }
        )

    # Collinear degenerate CE-6 verification
    rho_col = pure_state_density(contextual_pure_state(2, [phi0, phi0], M=M))
    sig_col = semantic_marginal(conditional_attention(E_coh, rho_col, sqrt_E=E_coh)[0], M, d_s)
    ce6_escape = trace_distance(sig_col, np.outer(phi0, phi0.conj()))

    # Operator Schmidt Rank check across dims_grid
    osr_rows = []
    for M_g, ds_g in cfg["dims_grid"]:
        Ed = block_diagonal_effect([random_effect(ds_g, rng, eig_floor=0.2) for _ in range(M_g)], M_g)
        Ec = symmetric_swap_projector(M_g, ds_g)
        osr_d, _ = operator_schmidt_rank(Ed, (M_g, ds_g))
        osr_c, _ = operator_schmidt_rank(Ec, (M_g, ds_g))
        osr_rows.append(
            {
                "M": M_g,
                "d_S": ds_g,
                "diag_osr": osr_d,
                "diag_ceiling": min(M_g, ds_g ** 2),
                "coh_osr": osr_c,
                "coh_ceiling": min(M_g ** 2, ds_g ** 2),
                "strict_separation": ds_g ** 2 > M_g,
            }
        )

    df_phase = pd.DataFrame(phase_rows)
    df_osr = pd.DataFrame(osr_rows)
    raw_phase = WORKSPACE_DIR / "results" / "raw" / "exp07_phase_sensitivity.csv"
    raw_osr = WORKSPACE_DIR / "results" / "raw" / "exp07_operator_schmidt_rank.csv"
    raw_phase.parent.mkdir(parents=True, exist_ok=True)
    df_phase.to_csv(raw_phase, index=False)
    df_osr.to_csv(raw_osr, index=False)

    # Publication Figure 7
    configure_publication_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.8))

    ax1.plot(df_phase["theta"] / math.pi, df_phase["coh_phase_shift_dist"], "-", color=PALETTE["blue"], lw=1.8, label=r"$E_{\mathrm{coh}}$ phase shift $\|\sigma(\vartheta)-\sigma(0)\|_1$")
    ax1.plot(df_phase["theta"] / math.pi, df_phase["coh_dist_to_convex_hull"], "--", color=PALETTE["green"], lw=1.6, label=r"$E_{\mathrm{coh}}$ distance outside convex hull")
    ax1.plot(df_phase["theta"] / math.pi, df_phase["diag_phase_shift_dist"], ":", color=PALETTE["orange"], lw=1.8, label=r"Arbitrary $E_{\mathrm{diag}}$ (phase-blind)")
    ax1.set_xlabel(r"Relative token phase $\vartheta / \pi$")
    ax1.set_ylabel(r"Semantic marginal trace distance")
    ax1.set_ylim(-0.08, 2.2)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8, loc="upper right")
    ax1.set_title("(a) Cross-token interference vs. phase blindness", fontsize=10)

    labels = [f"({r['M']},{r['d_S']})" for _, r in df_osr.iterrows()]
    x = np.arange(len(labels))
    w = 0.34
    ax2.bar(x - w / 2, df_osr["diag_osr"], width=w, color=PALETTE["orange"], label=r"Observed $\mathrm{OSR}(E_{\mathrm{diag}})$")
    ax2.bar(x + w / 2, df_osr["coh_osr"], width=w, color=PALETTE["blue"], label=r"Observed $\mathrm{OSR}(E_{\mathrm{SYM}}^{(r)})$")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_xlabel(r"Dimensions $(M, d_S)$")
    ax2.set_ylabel(r"Operator Schmidt rank")
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0, loc="upper left")
    ax2.set_title(r"(b) Operator Schmidt rank: $\min(M, d_S^2)$ vs. $\min(M^2, d_S^2)$", fontsize=10)

    fig.tight_layout()
    fig_paths = save_figure_pair(fig, "fig07_coherent_expressivity", WORKSPACE_DIR / "figures")

    summary = {
        "experiment": "exp07_coherent_expressivity",
        "max_coh_phase_shift_dist": float(df_phase["coh_phase_shift_dist"].max()),
        "max_diag_phase_shift_dist": float(df_phase["diag_phase_shift_dist"].max()),
        "min_coh_purity": float(df_phase["coh_purity"].min()),
        "ce6_collinear_escape": ce6_escape,
        "osr_records": osr_rows,
        "raw_csv_phase": str(raw_phase),
        "raw_csv_osr": str(raw_osr),
        "figures": fig_paths,
        "elapsed_sec": time.perf_counter() - t0,
    }
    write_json(WORKSPACE_DIR / "results" / "processed" / "exp07_summary.json", summary)
    return summary


if __name__ == "__main__":
    cfg = json.loads((IMPL_DIR / "configs" / "experiment_config.json").read_text())
    print(json.dumps(run(cfg), indent=2))
