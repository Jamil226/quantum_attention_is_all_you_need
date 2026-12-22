"""Experiment 4: Support-Preserving vs. Support-Leaking Perturbations (Priority)."""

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
    configure_publication_matplotlib,
    save_figure_pair,
    structured_sparse_eval,
    theorem_bounds as tb,
    write_json,
)


def run(config: Dict) -> Dict:
    t0 = time.perf_counter()
    cfg = config["exp04_support_leakage"]
    Ns = cfg["context_lengths"]
    k = cfg["fixed_k"]
    dEs = cfg["delta_E_values"]

    # Token eigenvalue profile matching CE-9 floor lambda_+ = 0.5 inside S
    eig_profile = np.array([1.0] + [0.5] * (k - 1))

    rows_N = []
    for dE in dEs:
        for N in Ns:
            for mode in ["general_leak", "projective_leak", "support_preserving"]:
                res = structured_sparse_eval(N, k, eig_profile, delta_E=dE, mode=mode)
                formula = (
                    tb.sparse_leakage_exact_formula(N, k, res["a"], dE, projective=(mode == "projective_leak"))
                    if mode != "support_preserving"
                    else np.nan
                )
                rows_N.append(
                    {
                        "sweep": "increasing_N",
                        "N": N,
                        "k": k,
                        "k_over_N": k / N,
                        "delta_E": dE,
                        "mode": mode,
                        "a": res["a"],
                        "a_tilde": res["a_tilde"],
                        "leak_prob": res["leak_prob"],
                        "state_trace_dist": res["state_trace_dist"],
                        "positional_tv": res["positional_tv"],
                        "leak_formula_pred": formula,
                    }
                )

    # Regime where k/N approaches 1 (Audit 4.2 verification!)
    N_rat = cfg["ratio_N"]
    rows_ratio = []
    dE_rat = 0.01
    for r in cfg["ratio_grid"]:
        k_r = max(2, min(N_rat - 1, int(round(r * N_rat))))
        eig_r = np.array([1.0] + [0.5] * (k_r - 1))
        for mode in ["general_leak", "projective_leak", "support_preserving"]:
            res = structured_sparse_eval(N_rat, k_r, eig_r, delta_E=dE_rat, mode=mode)
            rows_ratio.append(
                {
                    "sweep": "ratio_to_1",
                    "N": N_rat,
                    "k": k_r,
                    "k_over_N": k_r / N_rat,
                    "delta_E": dE_rat,
                    "mode": mode,
                    "a": res["a"],
                    "a_tilde": res["a_tilde"],
                    "leak_prob": res["leak_prob"],
                    "state_trace_dist": res["state_trace_dist"],
                    "positional_tv": res["positional_tv"],
                }
            )

    df_N = pd.DataFrame(rows_N)
    df_rat = pd.DataFrame(rows_ratio)
    raw_N_path = WORKSPACE_DIR / "results" / "raw" / "exp04_support_leakage_vs_N.csv"
    raw_R_path = WORKSPACE_DIR / "results" / "raw" / "exp04_support_leakage_ratio.csv"
    raw_N_path.parent.mkdir(parents=True, exist_ok=True)
    df_N.to_csv(raw_N_path, index=False)
    df_rat.to_csv(raw_R_path, index=False)

    # Publication Figure 4: two panels (a) distortion vs N at delta_E = 0.01, (b) suppression as k/N -> 1^-
    configure_publication_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.9))

    sub = df_N[df_N["delta_E"] == 0.01]
    for mode, label, color, ls, mk in [
        ("general_leak", r"General support-leaking ($O(\sqrt{\delta_E N/k})$)", PALETTE["orange"], "-", "o"),
        ("projective_leak", r"Projective support-leaking ($O(\delta_E\sqrt{N/k})$)", PALETTE["blue"], "--", "^"),
        ("support_preserving", r"Support-preserving ($\lambda_+=0.5$, $N$-invariant)", PALETTE["green"], "-", "s"),
    ]:
        sm = sub[sub["mode"] == mode].sort_values("N")
        ax1.loglog(sm["N"], sm["state_trace_dist"], linestyle=ls, marker=mk, ms=4, lw=1.6, color=color, label=label)
    # Also overlay general leakage positional TV
    sm_tv = sub[sub["mode"] == "general_leak"].sort_values("N")
    ax1.loglog(sm_tv["N"], sm_tv["positional_tv"], linestyle=":", marker="d", ms=3.5, lw=1.4, color=PALETTE["purple"], label=r"General leakage $D_{\mathrm{TV}}$ ($O(\delta_E N/k)$)")
    ax1.set_xlabel(r"Context length $N$ ($k=4, \delta_E=0.01$)")
    ax1.set_ylabel(r"Attention distortion")
    ax1.set_ylim(2.5e-4, 4.0)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.95, fontsize=7.5, loc="lower right")
    ax1.set_title(r"(a) Scaling with $N$ at fixed sparsity $k=4$", fontsize=10)

    for mode, label, color, ls, mk in [
        ("general_leak", r"General leakage $(1 - k/N)$ factor", PALETTE["orange"], "-", "o"),
        ("projective_leak", r"Projective leakage $(1 - k/N)$ factor", PALETTE["blue"], "--", "^"),
        ("support_preserving", r"Support-preserving ($CE$-9)", PALETTE["green"], "-", "s"),
    ]:
        sr = df_rat[df_rat["mode"] == mode].sort_values("k_over_N")
        ax2.semilogy(sr["k_over_N"], sr["state_trace_dist"], linestyle=ls, marker=mk, ms=4, lw=1.6, color=color, label=label)
    ax2.set_xlabel(r"Sparsity ratio $k / N$ ($N=1024, \delta_E=0.01$)")
    ax2.set_ylabel(r"Conditional state trace distance")
    ax2.set_ylim(3e-5, 3.5)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.95, fontsize=7.8, loc="lower left")
    ax2.set_title(r"(b) Leakage suppression as $k/N \to 1^-$", fontsize=10)

    fig.tight_layout()
    fig_paths = save_figure_pair(fig, "fig04_support_preserving_vs_leaking", WORKSPACE_DIR / "figures")

    # Quantify formula exactness and N-invariance
    leak_rows = df_N[df_N["mode"] != "support_preserving"]
    max_formula_diff = float((leak_rows["state_trace_dist"] - leak_rows["leak_formula_pred"]).abs().max())
    sp_01 = df_N[(df_N["mode"] == "support_preserving") & (df_N["delta_E"] == 0.01)]["state_trace_dist"]
    summary = {
        "experiment": "exp04_support_leakage",
        "max_leakage_formula_diff": max_formula_diff,
        "support_preserving_N_spread_dE_0.01": float(sp_01.max() - sp_01.min()),
        "general_leak_N4096_dE_0.01": float(sub[(sub["mode"] == "general_leak") & (sub["N"] == 4096)]["state_trace_dist"].iloc[0]),
        "general_leak_ratio_0.98": float(df_rat[(df_rat["mode"] == "general_leak") & (df_rat["k_over_N"] > 0.97)]["state_trace_dist"].iloc[0]),
        "raw_csv_N": str(raw_N_path),
        "raw_csv_ratio": str(raw_R_path),
        "figures": fig_paths,
        "elapsed_sec": time.perf_counter() - t0,
    }
    write_json(WORKSPACE_DIR / "results" / "processed" / "exp04_summary.json", summary)
    return summary


if __name__ == "__main__":
    cfg = json.loads((IMPL_DIR / "configs" / "experiment_config.json").read_text())
    print(json.dumps(run(cfg), indent=2))
