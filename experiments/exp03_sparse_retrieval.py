"""Experiment 3: Sparse Retrieval, Postselection Probability, and Query Scaling (Matrix-Free)."""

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

from src import PALETTE, configure_publication_matplotlib, save_figure_pair, structured_sparse_eval, write_json


def run(config: Dict) -> Dict:
    t0 = time.perf_counter()
    cfg = config["exp03_sparse_retrieval"]
    Ns = cfg["context_lengths"]
    ks = cfg["fixed_k_values"]
    ratios = cfg["sparsity_ratios"]

    rows = []
    # Sweep (N, fixed k)
    for N in Ns:
        for k in ks:
            if k >= N:
                continue
            # Equality witness E = P_S (token_eigvals = 1) vs weighted E (eigvals = 0.5)
            for label, eig_val in [("E=P_S (equality)", 1.0), ("Sub-unit E (0.5 P_S)", 0.5)]:
                res = structured_sparse_eval(N, k, np.full(k, eig_val), delta_E=0.0, mode="general_leak")
                a = res["a"]
                rows.append(
                    {
                        "sweep": "fixed_k",
                        "N": N,
                        "k": k,
                        "k_over_N": k / N,
                        "regime": label,
                        "a": a,
                        "k_over_N_ceiling": k / N,
                        "expected_trials_1_over_a": 1.0 / a,
                        "analytical_T_amp_pi_4": (math.pi / 4.0) / math.sqrt(a),
                        "analytical_T_amp_inv_sqrt_a": 1.0 / math.sqrt(a),
                    }
                )

    # Sweep fixed sparsity ratio k/N across N
    for N in Ns:
        for r in ratios:
            k = max(1, min(N - 1, int(round(r * N))))
            res = structured_sparse_eval(N, k, np.ones(k), delta_E=0.0, mode="general_leak")
            a = res["a"]
            rows.append(
                {
                    "sweep": "fixed_ratio",
                    "N": N,
                    "k": k,
                    "k_over_N": k / N,
                    "regime": f"ratio~{r}",
                    "a": a,
                    "k_over_N_ceiling": k / N,
                    "expected_trials_1_over_a": 1.0 / a,
                    "analytical_T_amp_pi_4": (math.pi / 4.0) / math.sqrt(a),
                    "analytical_T_amp_inv_sqrt_a": 1.0 / math.sqrt(a),
                }
            )

    df = pd.DataFrame(rows)
    raw_path = WORKSPACE_DIR / "results" / "raw" / "exp03_sparse_retrieval.csv"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(raw_path, index=False)

    # Plot 2-panel figure: (a) E[R] = 1/a >= N/k vs analytical T_amp = (pi/4) a^{-1/2}, (b) a <= k/N equality & sub-unit
    configure_publication_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8))

    eq_df = df[(df["sweep"] == "fixed_k") & (df["regime"] == "E=P_S (equality)")]
    for idx, k in enumerate([1, 4, 16]):
        sk = eq_df[eq_df["k"] == k].sort_values("N")
        c = [PALETTE["blue"], PALETTE["orange"], PALETTE["green"]][idx]
        ax1.loglog(sk["N"], sk["a"], "o-", color=c, lw=1.5, ms=4, label=rf"$E=P_S,\, k={k}$ ($a=k/N$)")
    sub_df = df[(df["sweep"] == "fixed_k") & (df["regime"] == "Sub-unit E (0.5 P_S)") & (df["k"] == 4)].sort_values("N")
    ax1.loglog(sub_df["N"], sub_df["a"], "s--", color=PALETTE["purple"], lw=1.4, ms=3.5, label=r"$E=0.5\,P_S,\, k=4$ ($a<k/N$)")
    ax1.set_xlabel(r"Context length $N$")
    ax1.set_ylabel(r"Success probability $a_E(\rho_X)$")
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.0)
    ax1.set_title("(a) Sparse probability ceiling $a \\leq k/N$", fontsize=10)

    k4 = eq_df[eq_df["k"] == 4].sort_values("N")
    ax2.loglog(k4["N"], k4["expected_trials_1_over_a"], "o-", color=PALETTE["orange"], lw=1.6, ms=4, label=r"Repeated trials $\mathbb{E}[R] = 1/a = N/k$")
    ax2.loglog(k4["N"], k4["analytical_T_amp_pi_4"], "^--", color=PALETTE["blue"], lw=1.6, ms=4, label=r"Analytical oracle $T_{\mathrm{amp}} = \frac{\pi}{4}\sqrt{N/k}$")
    ax2.set_xlabel(r"Context length $N$ (fixed $k=4$)")
    ax2.set_ylabel(r"Measurement trials / oracle queries")
    ax2.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.0)
    ax2.set_title(r"(b) Trials $\mathbb{E}[R]$ vs. analytical queries ($k=4$)", fontsize=10)

    fig.tight_layout()
    fig_paths = save_figure_pair(fig, "fig03_sparse_retrieval_complexity", WORKSPACE_DIR / "figures")

    summary = {
        "experiment": "exp03_sparse_retrieval",
        "max_ceiling_violation_a_minus_kN": float((df["a"] - df["k_over_N_ceiling"]).max()),
        "max_equality_deviation_E_eq_PS": float((eq_df["a"] - eq_df["k_over_N"]).abs().max()),
        "N4096_k1_expected_trials": float(eq_df[(eq_df["N"] == 4096) & (eq_df["k"] == 1)]["expected_trials_1_over_a"].iloc[0]),
        "N4096_k1_analytical_T_amp": float(eq_df[(eq_df["N"] == 4096) & (eq_df["k"] == 1)]["analytical_T_amp_pi_4"].iloc[0]),
        "raw_csv": str(raw_path),
        "figures": fig_paths,
        "elapsed_sec": time.perf_counter() - t0,
    }
    write_json(WORKSPACE_DIR / "results" / "processed" / "exp03_summary.json", summary)
    return summary


if __name__ == "__main__":
    cfg = json.loads((IMPL_DIR / "configs" / "experiment_config.json").read_text())
    print(json.dumps(run(cfg), indent=2))
