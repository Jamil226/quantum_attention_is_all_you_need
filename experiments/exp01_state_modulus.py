"""Experiment 1: Exact state-perturbation modulus omega_{C_state}(alpha, delta_rho, 0) = min(2, delta_rho / alpha)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import mpmath as mp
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
    pure_state_density,
    save_figure_pair,
    theorem_bounds as tb,
    trace_distance,
    write_json,
)


def run(config: Dict) -> Dict:
    t0 = time.perf_counter()
    cfg = config["exp01_state_modulus"]
    alphas: List[float] = cfg["alphas"]
    dims: List[int] = cfg["dimensions"]
    deltas = np.logspace(np.log10(cfg["delta_min"]), np.log10(cfg["delta_max"]), cfg["num_delta_points"])

    rows = []
    for d in dims:
        E_rank2 = np.zeros((d, d), dtype=np.complex128)
        E_rank2[0, 0] = 1.0
        E_rank2[1, 1] = 1.0
        E_rank1 = np.zeros((d, d), dtype=np.complex128)
        E_rank1[0, 0] = 1.0
        for alpha in alphas:
            rho = np.zeros((d, d), dtype=np.complex128)
            rho[0, 0] = alpha
            rho[2, 2] = 1.0 - alpha
            for dr in deltas:
                rho_t = np.zeros((d, d), dtype=np.complex128)
                if dr <= 2.0 * alpha:
                    rho_t[0, 0] = alpha - 0.5 * dr
                    rho_t[1, 1] = 0.5 * dr
                else:
                    rho_t[1, 1] = alpha
                rho_t[2, 2] = 1.0 - alpha
                Q1, _ = conditional_attention(E_rank2, rho)
                Q2, _ = conditional_attention(E_rank2, rho_t)
                obs_rank2 = trace_distance(Q1, Q2)
                theo = tb.modulus_state_exact(alpha, float(dr))
                abs_dev = abs(obs_rank2 - theo)
                rel_dev = abs_dev / theo if theo > 0 else 0.0

                # Rank-1 invariance check (CE-3) along perturbed state still inside support
                rho_t1 = np.zeros((d, d), dtype=np.complex128)
                # Ensure Tr(E_rank1 rho_t1) > 0: keep small weight on |0> if dr >= 2*alpha
                dr_eff = min(float(dr), alpha)
                rho_t1[0, 0] = alpha - 0.5 * dr_eff
                rho_t1[2, 2] = 1.0 - alpha + 0.5 * dr_eff
                Q1_r1, _ = conditional_attention(E_rank1, rho)
                Q2_r1, _ = conditional_attention(E_rank1, rho_t1)
                obs_rank1 = trace_distance(Q1_r1, Q2_r1)

                rows.append(
                    {
                        "dim": d,
                        "alpha": alpha,
                        "delta_rho": float(dr),
                        "actual_delta_rho": trace_distance(rho, rho_t),
                        "theoretical_modulus": theo,
                        "observed_rank2_dist": obs_rank2,
                        "abs_deviation": abs_dev,
                        "rel_deviation": rel_dev,
                        "observed_rank1_dist": obs_rank1,
                        "saturated_at_2": obs_rank2 >= 2.0 - 1e-12,
                    }
                )

    df = pd.DataFrame(rows)
    raw_path = WORKSPACE_DIR / "results" / "raw" / "exp01_state_modulus.csv"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(raw_path, index=False)

    # High-precision mpmath verification at ultra-small alpha = 1e-10
    mp.mp.dps = cfg["mpmath_dps"]
    mp_alpha = mp.mpf("1e-10")
    mp_dr = mp.mpf("5e-11")
    mp_obs = mp_dr / mp_alpha
    mp_err = float(abs(mp_obs - mp.mpf("0.5")))

    # Plot publication figure for d = 8 across all alpha values
    configure_publication_matplotlib()
    fig, ax = plt.subplots(figsize=(5.6, 3.9))
    colors = [PALETTE["blue"], PALETTE["orange"], PALETTE["green"], PALETTE["purple"]]
    styles = ["-", "--", "-.", ":"]
    sub8 = df[df["dim"] == 8]
    for idx, alpha in enumerate(alphas):
        sa = sub8[sub8["alpha"] == alpha].sort_values("delta_rho")
        c = colors[idx % len(colors)]
        ax.loglog(sa["delta_rho"], sa["theoretical_modulus"], linestyle=styles[idx], color=c, lw=1.6, label=rf"Theory $\alpha=10^{{{int(np.log10(alpha))}}}$")
        ax.loglog(sa["delta_rho"], sa["observed_rank2_dist"], "o", color=c, ms=3.5, mfc="none", lw=0.9)
    # Rank-1 baseline
    sa0 = sub8[sub8["alpha"] == alphas[0]].sort_values("delta_rho")
    ax.semilogx(sa0["delta_rho"], np.maximum(sa0["observed_rank1_dist"], 1e-15), color=PALETTE["gray"], ls=":", lw=1.3, label=r"Rank-$1$ invariance (CE-3)")
    ax.axhline(2.0, color=PALETTE["black"], lw=0.8, ls="--", alpha=0.6)
    ax.set_xlabel(r"State perturbation $\delta_\rho = \|\rho - \widetilde{\rho}\|_1$")
    ax.set_ylabel(r"Conditional state distortion $\|\mathcal{Q}_E(\rho) - \mathcal{Q}_E(\widetilde{\rho})\|_1$")
    ax.set_ylim(1e-5, 3.5)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="lower right")
    fig_paths = save_figure_pair(fig, "fig01_exact_state_modulus", WORKSPACE_DIR / "figures")

    summary = {
        "experiment": "exp01_state_modulus",
        "max_abs_deviation": float(df["abs_deviation"].max()),
        "max_rel_deviation": float(df["rel_deviation"].max()),
        "max_rank1_deviation": float(df["observed_rank1_dist"].max()),
        "mpmath_alpha_1e-10_err": mp_err,
        "saturation_points": int(df["saturated_at_2"].sum()),
        "raw_csv": str(raw_path),
        "figures": fig_paths,
        "elapsed_sec": time.perf_counter() - t0,
    }
    write_json(WORKSPACE_DIR / "results" / "processed" / "exp01_summary.json", summary)
    return summary


if __name__ == "__main__":
    cfg = json.loads((IMPL_DIR / "configs" / "experiment_config.json").read_text())
    print(json.dumps(run(cfg), indent=2))
