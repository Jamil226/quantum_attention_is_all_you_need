"""Experiment 6: Quantum Noise Channel Robustness (Depolarizing, Phase Damping, Amplitude Damping)."""

from __future__ import annotations

import json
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
    apply_iid_single_qubit_channel,
    conditional_attention,
    configure_publication_matplotlib,
    contextual_dimensions,
    contextual_pure_state,
    global_depolarizing_channel,
    induced_positional_distribution,
    pure_state_density,
    save_figure_pair,
    semantic_marginal,
    semantic_state_from_angle,
    single_qubit_amplitude_damping_kraus,
    single_qubit_phase_damping_kraus,
    sparse_support_projector,
    theorem_bounds as tb,
    total_variation_distance,
    trace_distance,
    write_json,
)


def run(config: Dict) -> Dict:
    t0 = time.perf_counter()
    cfg = config["exp06_quantum_noise"]
    m = cfg["m"]
    k = cfg["k"]
    gammas = cfg["gammas"]

    rows = []
    for N in cfg["Ns"]:
        n, M, d_s, D = contextual_dimensions(N, m)
        L = n + m
        sems = [semantic_state_from_angle(0.31 * j + 0.15, 0.25 * j, d_s) for j in range(N)]
        rho_X = pure_state_density(contextual_pure_state(N, sems, M=M))
        E = sparse_support_projector(list(range(k)), M, d_s)
        Q_id, a_id = conditional_attention(E, rho_X, sqrt_E=E)
        p_id = induced_positional_distribution(Q_id, M, d_s)
        sig_id = semantic_marginal(Q_id, M, d_s)

        for gamma in gammas:
            channels = [
                ("depolarizing", global_depolarizing_channel(rho_X, gamma)),
                ("phase_damping", apply_iid_single_qubit_channel(rho_X, single_qubit_phase_damping_kraus(gamma), L)),
                ("amplitude_damping", apply_iid_single_qubit_channel(rho_X, single_qubit_amplitude_damping_kraus(gamma), L)),
            ]
            for ch_name, rho_noisy in channels:
                delta_rho_actual = trace_distance(rho_X, rho_noisy)
                Q_n, a_n = conditional_attention(E, rho_noisy, sqrt_E=E)
                p_n = induced_positional_distribution(Q_n, M, d_s)
                sig_n = semantic_marginal(Q_n, M, d_s)

                dist_q = trace_distance(Q_id, Q_n)
                dist_tv = total_variation_distance(p_id, p_n)
                dist_sig = trace_distance(sig_id, sig_n)
                a_star = max(a_id, a_n)
                delta_rho_bound, cor1_bound = tb.channel_distortion_bound(ch_name, gamma, a_star, N, m)
                thm1_actual_dr_bound = tb.thm1_general_stability_bound(delta_rho_actual, 0.0, a_star)

                rows.append(
                    {
                        "N": N,
                        "L_qubits": L,
                        "k": k,
                        "gamma": gamma,
                        "channel": ch_name,
                        "a_ideal": a_id,
                        "a_noisy": a_n,
                        "delta_rho_actual": delta_rho_actual,
                        "delta_rho_bound": delta_rho_bound,
                        "state_trace_dist": dist_q,
                        "positional_tv": dist_tv,
                        "semantic_trace_dist": dist_sig,
                        "cor1_upper_bound": cor1_bound,
                        "thm1_actual_dr_bound": thm1_actual_dr_bound,
                        "bound_violation": dist_q - cor1_bound,
                    }
                )

    df = pd.DataFrame(rows)
    raw_path = WORKSPACE_DIR / "results" / "raw" / "exp06_quantum_noise.csv"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(raw_path, index=False)

    # Publication Figure 6: Phase damping & amplitude damping vs Corollary 1 bounds at N=16 (L=5 qubits) & sufficient threshold across N
    configure_publication_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.9))

    s16 = df[df["N"] == 16]
    for ch, label, color, mk in [
        ("phase_damping", "Phase damping", PALETTE["blue"], "o"),
        ("amplitude_damping", "Amplitude damping", PALETTE["orange"], "^"),
        ("depolarizing", "Global depolarizing", PALETTE["green"], "s"),
    ]:
        sc = s16[s16["channel"] == ch].sort_values("gamma")
        ax1.loglog(sc["gamma"], sc["cor1_upper_bound"], "--", color=color, lw=1.3, label=f"{label} bound (Cor. 1)")
        ax1.loglog(sc["gamma"], sc["state_trace_dist"], "-", marker=mk, ms=4, color=color, lw=1.6, label=f"{label} observed")
    ax1.set_xlabel(r"Noise strength $\gamma$ ($N=16, k=1, L=5$ qubits)")
    ax1.set_ylabel(r"Conditional distortion $\|\mathcal{Q}_E(\rho_X) - \mathcal{Q}_E(\mathcal{N}(\rho_X))\|_1$")
    ax1.set_ylim(2e-5, 4.0)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.95, fontsize=6.9, ncol=1, loc="lower right")
    ax1.set_title("(a) Channel distortion vs. Corollary 1 bounds", fontsize=10)

    # Panel (b): Sufficient per-qubit robustness ceiling gamma_suff vs adversarial state-noise gamma across N (eps=0.05, k=1, m=1)
    N_grid = np.array([16, 32, 64, 128, 256, 512, 1024, 2048, 4096], dtype=float)
    L_grid = np.ceil(np.log2(N_grid)) + m
    eps = 0.05
    gamma_deph_suff = eps * (k / N_grid) / (2.0 * L_grid)
    gamma_amp_suff = eps * (k / N_grid) / ((1.0 + np.sqrt(2.0)) * L_grid)
    gamma_naive_log = eps / (2.0 * L_grid)
    ax2.loglog(N_grid, gamma_naive_log, ":", color=PALETTE["gray"], lw=1.5, label=r"Unpostselected ceiling $\epsilon / (2L)$")
    ax2.loglog(N_grid, gamma_deph_suff, "-", color=PALETTE["blue"], lw=1.7, label=r"Sufficient phase ceiling $\frac{\epsilon k}{2 N L}$")
    ax2.loglog(N_grid, gamma_amp_suff, "--", color=PALETTE["orange"], lw=1.7, label=r"Sufficient amp. ceiling $\frac{\epsilon k}{(1+\sqrt{2}) N L}$")
    ax2.set_xlabel(r"Context length $N$ ($k=1, \epsilon=0.05$)")
    ax2.set_ylabel(r"Sufficient per-qubit error tolerance $\gamma_{\mathrm{suff}}$")
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8, loc="lower left")
    ax2.set_title(r"(b) Analytical sufficient per-qubit noise ceiling", fontsize=10)

    fig.tight_layout()
    fig_paths = save_figure_pair(fig, "fig06_quantum_noise_robustness", WORKSPACE_DIR / "figures")

    summary = {
        "experiment": "exp06_quantum_noise",
        "max_cor1_bound_violation": float(df["bound_violation"].max()),
        "max_actual_dr_bound_violation": float((df["state_trace_dist"] - df["thm1_actual_dr_bound"]).max()),
        "N16_gamma0.01_phase_obs_vs_bound": {
            "observed": float(s16[(s16["channel"] == "phase_damping") & (s16["gamma"] == 0.01)]["state_trace_dist"].iloc[0]),
            "cor1_bound": float(s16[(s16["channel"] == "phase_damping") & (s16["gamma"] == 0.01)]["cor1_upper_bound"].iloc[0]),
        },
        "raw_csv": str(raw_path),
        "figures": fig_paths,
        "elapsed_sec": time.perf_counter() - t0,
    }
    write_json(WORKSPACE_DIR / "results" / "processed" / "exp06_summary.json", summary)
    return summary


if __name__ == "__main__":
    cfg = json.loads((IMPL_DIR / "configs" / "experiment_config.json").read_text())
    print(json.dumps(run(cfg), indent=2))
