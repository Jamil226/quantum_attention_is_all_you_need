"""Experiment 5: Context Extension Consistency (Static, Weak Compatibility, Dynamic Appending, Causal)."""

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
    contextual_dimensions,
    contextual_pure_state,
    fourier_extension_isometry,
    fourier_positional_vector,
    matrix_sqrt_psd,
    measurement_probability,
    pure_state_density,
    random_effect,
    save_figure_pair,
    semantic_state_from_angle,
    theorem_bounds as tb,
    trace_distance,
    validate_effect,
    write_json,
)


def run(config: Dict) -> Dict:
    t0 = time.perf_counter()
    cfg = config["exp05_context_extension"]
    rng = np.random.default_rng(cfg["seed"])
    N = cfg["base_N"]
    d_s = cfg["d_s"]
    _, M, _, _ = contextual_dimensions(N, 1)

    sems_all = [semantic_state_from_angle(0.27 * j + 0.1, 0.2 * j, d_s) for j in range(max(cfg["target_Ns"]))]
    psi_X = contextual_pure_state(N, sems_all[:N], M=M)
    rho_X = pure_state_density(psi_X)

    # Nonsingular on active H_{C,N}^{act}: strictly positive diagonal blocks on j < N
    blocks_N = [random_effect(d_s, rng, eig_floor=0.25, eig_ceil=0.85) for _ in range(N)] + [
        np.zeros((d_s, d_s), dtype=np.complex128) for _ in range(M - N)
    ]
    E_N = block_diagonal_effect(blocks_N, M)
    sqrt_EN = block_diagonal_effect(
        [matrix_sqrt_psd(b) for b in blocks_N[:N]] + [np.zeros((d_s, d_s), dtype=np.complex128) for _ in range(M - N)],
        M,
    )
    Q_N, a_N = conditional_attention(E_N, rho_X, sqrt_E=sqrt_EN)

    rows = []
    for Np in cfg["target_Ns"]:
        _, Mp, _, _ = contextual_dimensions(Np, 1)
        J = fourier_extension_isometry(N, Np, d_s)
        rho_emb = J @ rho_X @ J.conj().T
        psi_Xp = contextual_pure_state(Np, sems_all[:Np], M=Mp)
        rho_Xp = pure_state_density(psi_Xp)

        # 1. Exact reducing-subspace static & dynamic extension
        blocks_ext = [random_effect(d_s, rng, eig_floor=0.25, eig_ceil=0.85) for _ in range(Np - N)] + [
            np.zeros((d_s, d_s), dtype=np.complex128) for _ in range(Mp - Np)
        ]
        E_Np_cons = block_diagonal_effect(blocks_N[:N] + blocks_ext, Mp)
        sqrt_ENp_cons = block_diagonal_effect(
            [matrix_sqrt_psd(b) for b in (blocks_N[:N] + blocks_ext[:Np - N])]
            + [np.zeros((d_s, d_s), dtype=np.complex128) for _ in range(Mp - Np)],
            Mp,
        )
        Q_static, a_static = conditional_attention(E_Np_cons, rho_emb, sqrt_E=sqrt_ENp_cons)
        err_static = trace_distance(Q_static, J @ Q_N @ J.conj().T)

        # Dynamic token appending exact formula check
        vec_ext = np.zeros(Mp * d_s, dtype=np.complex128)
        for j in range(N, Np):
            vec_ext += np.kron(fourier_positional_vector(j, Mp), sems_all[j]) / math.sqrt(Np - N)
        a_ext = measurement_probability(E_Np_cons, pure_state_density(vec_ext))
        Q_dyn, _ = conditional_attention(E_Np_cons, rho_Xp, sqrt_E=sqrt_ENp_cons)
        err_dyn = trace_distance(Q_dyn, J @ Q_N @ J.conj().T)
        pred_dyn = tb.dynamic_extension_exact_deviation(N, Np, a_N, a_ext)

        # 2. Causal mask on j >= N (a_ext = 0)
        E_Np_causal = block_diagonal_effect(
            blocks_N[:N] + [np.zeros((d_s, d_s), dtype=np.complex128) for _ in range(Mp - N)], Mp
        )
        sqrt_ENp_causal = block_diagonal_effect(
            [matrix_sqrt_psd(b) for b in blocks_N[:N]] + [np.zeros((d_s, d_s), dtype=np.complex128) for _ in range(Mp - N)],
            Mp,
        )
        Q_causal, a_causal = conditional_attention(E_Np_causal, rho_Xp, sqrt_E=sqrt_ENp_causal)
        err_causal = trace_distance(Q_causal, J @ Q_N @ J.conj().T)

        # 3. Weak-only compatibility: J^H E_Np J = E_N yet [E_Np, P_J] != 0
        # Add symmetric off-diagonal block coupling mode 0 (inside J) and mode N (outside J)
        # Keep eigenvalues in [0, 1] by adding 0.5*B_off on (0, N) where E_N(0) has gap
        U_Mp = np.column_stack([fourier_positional_vector(j, Mp) for j in range(Mp)])
        p0, pN = U_Mp[:, 0], U_Mp[:, N]
        v_coup = 0.25 * (np.outer(p0, pN.conj()) + np.outer(pN, p0.conj()))
        # Ensure 0 <= E_weak <= I by adjusting block N diagonal weight to 0.5*I_s and coupling amplitude small
        E_weak = block_diagonal_effect(
            [0.5 * np.eye(d_s, dtype=np.complex128) for _ in range(Np)]
            + [np.zeros((d_s, d_s), dtype=np.complex128) for _ in range(Mp - Np)],
            Mp,
        )
        E_base_N = block_diagonal_effect(
            [0.5 * np.eye(d_s, dtype=np.complex128) for _ in range(N)]
            + [np.zeros((d_s, d_s), dtype=np.complex128) for _ in range(M - N)],
            M,
        )
        # Replace with coupling 0.4 on (0, N) -> diagonal entries 0.5, off-diag 0.4 => evals 0.9, 0.1 in [0,1]
        E_weak = E_weak + np.kron(0.4 * (np.outer(p0, pN.conj()) + np.outer(pN, p0.conj())), np.eye(d_s, dtype=np.complex128))
        validate_effect(E_weak, name="E_weak")
        Q_base_N, _ = conditional_attention(E_base_N, rho_X)
        Q_weak_static, _ = conditional_attention(E_weak, rho_emb)
        err_weak_static = trace_distance(Q_weak_static, J @ Q_base_N @ J.conj().T)

        # 4. Naive computational-basis zero-padding mismatch when Mp > M (mismatch of QFT grids)
        E_comp_pad = np.zeros((Mp * d_s, Mp * d_s), dtype=np.complex128)
        E_comp_pad[: M * d_s, : M * d_s] = E_N
        validate_effect(E_comp_pad, name="E_comp_pad")
        Q_incompat, _ = conditional_attention(E_comp_pad, rho_emb)
        err_incompat = trace_distance(Q_incompat, J @ Q_N @ J.conj().T)

        rows.append(
            {
                "N": N,
                "N_prime": Np,
                "M": M,
                "M_prime": Mp,
                "static_consistent_err": err_static,
                "static_weak_only_err": err_weak_static,
                "static_comp_pad_incompat_err": err_incompat,
                "dynamic_observed_err": err_dyn,
                "dynamic_predicted_err": pred_dyn,
                "dynamic_formula_diff": abs(err_dyn - pred_dyn),
                "dynamic_causal_err": err_causal,
                "a_N": a_N,
                "a_ext": a_ext,
                "a_causal": a_causal,
                "causal_dilution_ratio": a_causal / a_N,
            }
        )

    # Also verify exact CE-4 (N=1 -> N'=2)
    J12 = fourier_extension_isometry(1, 2, 1)
    p0_2, p1_2 = fourier_positional_vector(0, 2), fourier_positional_vector(1, 2)
    pp = (p0_2 + p1_2) / math.sqrt(2.0)
    E1 = 0.5 * np.outer(p0_2, p0_2.conj())
    E2 = np.outer(pp, pp.conj())
    rho1 = np.outer(p0_2, p0_2.conj())
    Q1_ce4, _ = conditional_attention(E1, rho1)
    Q2_ce4, _ = conditional_attention(E2, J12 @ rho1 @ J12.conj().T)
    ce4_err = trace_distance(Q2_ce4, J12 @ Q1_ce4 @ J12.conj().T)

    df = pd.DataFrame(rows)
    raw_path = WORKSPACE_DIR / "results" / "raw" / "exp05_context_extension.csv"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(raw_path, index=False)

    # Publication Figure 5
    configure_publication_matplotlib()
    fig, ax = plt.subplots(figsize=(5.8, 3.9))
    ax.plot(df["N_prime"], df["dynamic_observed_err"], "o", color=PALETTE["blue"], ms=6, label=r"Dynamic appending (observed)")
    ax.plot(df["N_prime"], df["dynamic_predicted_err"], "-", color=PALETTE["blue"], lw=1.5, label=r"Dynamic formula $2\sqrt{\frac{(N'-N)a_{\mathrm{ext}}}{Na_N + (N'-N)a_{\mathrm{ext}}}}$")
    ax.plot(df["N_prime"], df["static_weak_only_err"], "s--", color=PALETTE["orange"], lw=1.5, ms=4.5, label=r"Static weak-only ($[E_{N'},P_J]\neq 0$)")
    ax.plot(df["N_prime"], df["static_comp_pad_incompat_err"], "d-.", color=PALETTE["purple"], lw=1.4, ms=4.5, label=r"Naive computational zero-padding")
    ax.plot(df["N_prime"], df["dynamic_causal_err"], "^:", color=PALETTE["green"], lw=1.6, ms=4.5, label=r"Causal extension ($a_{\mathrm{ext}}=0$)")
    ax.set_xlabel(r"Extended context length $N'$ ($N=4$)")
    ax.set_ylabel(r"Extension distortion $\|\mathcal{Q}_{E_{N'}}(\cdot) - J\mathcal{Q}_{E_N}(\rho_X)J^\dagger\|_1$")
    ax.set_xticks(cfg["target_Ns"])
    ax.set_ylim(-0.08, 2.38)
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, fontsize=7.5, ncol=2, loc="upper left")
    fig_paths = save_figure_pair(fig, "fig05_context_extension_consistency", WORKSPACE_DIR / "figures")

    summary = {
        "experiment": "exp05_context_extension",
        "max_static_consistent_err": float(df["static_consistent_err"].max()),
        "max_dynamic_formula_diff": float(df["dynamic_formula_diff"].max()),
        "max_causal_err": float(df["dynamic_causal_err"].max()),
        "ce4_exact_sqrt2_err": ce4_err,
        "raw_csv": str(raw_path),
        "figures": fig_paths,
        "elapsed_sec": time.perf_counter() - t0,
    }
    write_json(WORKSPACE_DIR / "results" / "processed" / "exp05_summary.json", summary)
    return summary


if __name__ == "__main__":
    cfg = json.loads((IMPL_DIR / "configs" / "experiment_config.json").read_text())
    print(json.dumps(run(cfg), indent=2))
