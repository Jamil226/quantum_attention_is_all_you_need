"""Experiment 8: Classical Positional Representation Coherence and Diophantine Recurrence."""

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

from src import PALETTE, configure_publication_matplotlib, fourier_positional_basis, save_figure_pair, write_json


def run(config: Dict) -> Dict:
    t0 = time.perf_counter()
    cfg = config["exp08_positional_limits"]
    max_delta = cfg["max_delta"]
    deltas = np.arange(1, max_delta + 1, dtype=np.float64)

    sd_rows = []
    for d in cfg["dims"]:
        r = np.arange(d // 2, dtype=np.float64)
        freqs = 10000.0 ** (-2.0 * r / d)
        sd_vals = np.mean(np.cos(np.outer(deltas, freqs)), axis=1)
        for delta, val in zip(deltas, sd_vals):
            sd_rows.append({"d": d, "delta": int(delta), "S_d": float(val)})

    # Welch bound & Gram coherence comparison (d = 16 vs N = 16..128)
    d_w = cfg["welch_d"]
    freqs_w = 10000.0 ** (-2.0 * np.arange(d_w // 2, dtype=np.float64) / d_w)
    welch_rows = []
    for N in cfg["welch_Ns"]:
        pos = np.arange(N, dtype=np.float64)[:, None]
        angles = pos * freqs_w[None, :]
        vecs = np.hstack([np.sin(angles), np.cos(angles)]) / math.sqrt(d_w / 2.0)
        G = vecs @ vecs.T
        off = np.abs(G - np.diag(np.diag(G)))
        mu_sin = float(np.max(off))
        mu_welch = math.sqrt((N - d_w) / (d_w * (N - 1))) if N > d_w else 0.0
        n_qft = max(1, math.ceil(math.log2(N)))
        M_qft = 1 << n_qft
        U_qft = fourier_positional_basis(M_qft)[:, :N]
        G_qft = U_qft.conj().T @ U_qft
        mu_qft = float(np.max(np.abs(G_qft - np.diag(np.diag(G_qft)))))
        welch_rows.append(
            {
                "N": N,
                "classical_dim_d": d_w,
                "sinusoidal_mu": mu_sin,
                "welch_lower_bound": mu_welch,
                "qft_qubits_n": n_qft,
                "qft_hilbert_dim_M": M_qft,
                "qft_mu": mu_qft,
                "sinusoidal_gram_fro_err": float(np.linalg.norm(G - np.eye(N), ord="fro")),
                "qft_gram_fro_err": float(np.linalg.norm(G_qft - np.eye(N), ord="fro")),
            }
        )

    df_sd = pd.DataFrame(sd_rows)
    df_welch = pd.DataFrame(welch_rows)
    raw_sd = WORKSPACE_DIR / "results" / "raw" / "exp08_diophantine_recurrence.csv"
    raw_w = WORKSPACE_DIR / "results" / "raw" / "exp08_welch_comparison.csv"
    raw_sd.parent.mkdir(parents=True, exist_ok=True)
    df_sd.to_csv(raw_sd, index=False)
    df_welch.to_csv(raw_w, index=False)

    configure_publication_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.7))

    s16 = df_sd[df_sd["d"] == 16]
    s64 = df_sd[df_sd["d"] == 64]
    ax1.plot(s16["delta"], s16["S_d"], "-", color=PALETTE["blue"], lw=1.1, label=r"$d=16$")
    ax1.plot(s64["delta"], s64["S_d"], "-", color=PALETTE["orange"], lw=1.1, alpha=0.85, label=r"$d=64$")
    ax1.set_xlabel(r"Positional offset $\Delta$")
    ax1.set_ylabel(r"Normalized inner product $S_d(\Delta)$")
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5)
    ax1.set_title("(a) Sinusoidal Diophantine recurrence", fontsize=10)

    ax2.plot(df_welch["N"], df_welch["sinusoidal_mu"], "o-", color=PALETTE["orange"], lw=1.6, ms=4, label=r"Sinusoidal $\mu(G)$ ($d=16$)")
    ax2.plot(df_welch["N"], df_welch["welch_lower_bound"], "--", color=PALETTE["black"], lw=1.4, label=r"Welch ceiling $\sqrt{\frac{N-d}{d(N-1)}}$")
    ax2.plot(df_welch["N"], df_welch["qft_mu"], "s-", color=PALETTE["blue"], lw=1.5, ms=4, label=r"QFT basis ($\dim M = 2^{\lceil\log_2 N\rceil}$)")
    ax2.set_xlabel(r"Context length $N$")
    ax2.set_ylabel(r"Mutual Gram coherence $\mu(G)$")
    ax2.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.0)
    ax2.set_title("(b) Coherence ceiling vs. ambient dimension", fontsize=10)

    fig.tight_layout()
    fig_paths = save_figure_pair(fig, "fig08_positional_limits", WORKSPACE_DIR / "figures")

    summary = {
        "experiment": "exp08_positional_limits",
        "max_S16_recurrence_delta_ge_100": float(s16[s16["delta"] >= 100]["S_d"].max()),
        "max_S64_recurrence_delta_ge_100": float(s64[s64["delta"] >= 100]["S_d"].max()),
        "welch_max_violation": float((df_welch["welch_lower_bound"] - df_welch["sinusoidal_mu"]).max()),
        "max_qft_mu": float(df_welch["qft_mu"].max()),
        "raw_csv_sd": str(raw_sd),
        "raw_csv_welch": str(raw_w),
        "figures": fig_paths,
        "elapsed_sec": time.perf_counter() - t0,
    }
    write_json(WORKSPACE_DIR / "results" / "processed" / "exp08_summary.json", summary)
    return summary


if __name__ == "__main__":
    cfg = json.loads((IMPL_DIR / "configs" / "experiment_config.json").read_text())
    print(json.dumps(run(cfg), indent=2))
