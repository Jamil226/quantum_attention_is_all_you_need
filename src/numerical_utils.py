"""Numerical utilities, tolerances, validation checks, and publication plot configuration."""

from __future__ import annotations

import json
import math
import platform
import sys
from pathlib import Path
from typing import Any, Dict

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# Explicitly documented double-precision numerical tolerances
HERMITIAN_TOL: float = 1e-10
EIG_PSD_TOL: float = 1e-10
TRACE_TOL: float = 1e-10
PROB_ZERO_TOL: float = 1e-15
ISOMETRY_TOL: float = 1e-10

# Okabe-Ito colorblind-safe palette
PALETTE = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "vermillion": "#E69F00",
    "black": "#111111",
    "gray": "#666666",
}


def hermitian_part(A: np.ndarray) -> np.ndarray:
    """Return (A + A^dagger) / 2."""
    A = np.asarray(A, dtype=np.complex128)
    return 0.5 * (A + A.conj().T)


def assert_hermitian(A: np.ndarray, tol: float = HERMITIAN_TOL, name: str = "operator") -> None:
    """Verify Hermitian symmetry within tolerance without silent symmetrization."""
    A = np.asarray(A, dtype=np.complex128)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"{name} must be a square 2D array, got shape {A.shape}.")
    asym = float(np.max(np.abs(A - A.conj().T))) if A.size > 0 else 0.0
    if asym > tol:
        raise ValueError(f"{name} is not Hermitian: max |A - A^H| = {asym:.3e} > {tol:.3e}.")


def configure_publication_matplotlib() -> None:
    """Configure Matplotlib for crisp journal figures (Times New Roman / serif, white bg)."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 10.0,
            "axes.labelsize": 10.5,
            "axes.titlesize": 10.5,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "axes.edgecolor": "#222222",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": ":",
            "grid.linewidth": 0.6,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_figure_pair(fig: mpl.figure.Figure, stem: str, figures_dir: Path) -> Dict[str, str]:
    """Save figure as vector PDF and 600 dpi PNG under figures/{pdf,png_600dpi}/."""
    pdf_dir = figures_dir / "pdf"
    png_dir = figures_dir / "png_600dpi"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    png_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = pdf_dir / f"{stem}.pdf"
    png_path = png_dir / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=600)
    plt.close(fig)
    return {"pdf": str(pdf_path), "png_600dpi": str(png_path)}


def environment_metadata() -> Dict[str, Any]:
    """Collect reproducible runtime metadata."""
    import matplotlib
    import mpmath
    import pandas
    import scipy
    import sympy

    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "sympy": sympy.__version__,
        "mpmath": mpmath.__version__,
        "matplotlib": matplotlib.__version__,
        "pandas": pandas.__version__,
    }


def write_json(path: Path, payload: Any) -> None:
    """Write JSON cleanly with UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)
