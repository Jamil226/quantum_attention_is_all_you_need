"""Matrix norms, square roots, distances, partial traces, and operator Schmidt rank."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from .numerical_utils import EIG_PSD_TOL, HERMITIAN_TOL, assert_hermitian, hermitian_part


def trace_norm(A: np.ndarray) -> float:
    """Compute Schatten 1-norm ||A||_1 = sum_i sigma_i(A)."""
    A = np.asarray(A, dtype=np.complex128)
    s = np.linalg.svd(A, compute_uv=False)
    return float(np.sum(s))


def operator_norm(A: np.ndarray) -> float:
    """Compute spectral operator norm ||A||_op = sigma_max(A)."""
    A = np.asarray(A, dtype=np.complex128)
    s = np.linalg.svd(A, compute_uv=False)
    return float(s[0]) if s.size > 0 else 0.0


def hilbert_schmidt_norm(A: np.ndarray) -> float:
    """Compute Schatten 2-norm ||A||_2 = sqrt(Tr(A^H A))."""
    A = np.asarray(A, dtype=np.complex128)
    return float(np.linalg.norm(A, ord="fro"))


def trace_distance(rho: np.ndarray, sigma: np.ndarray) -> float:
    """Return unhalved trace norm difference ||rho - sigma||_1 (in [0, 2] for states)."""
    return trace_norm(np.asarray(rho, dtype=np.complex128) - np.asarray(sigma, dtype=np.complex128))


def total_variation_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Return total variation distance D_TV(p, q) = 1/2 sum_j |p_j - q_j|."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if p.shape != q.shape:
        raise ValueError(f"Distribution shapes differ: {p.shape} vs {q.shape}.")
    return float(0.5 * np.sum(np.abs(p - q)))


def matrix_sqrt_psd(
    A: np.ndarray,
    psd_tol: float = EIG_PSD_TOL,
    herm_tol: float = HERMITIAN_TOL,
) -> np.ndarray:
    """Compute unique PSD square root via eigendecomposition; reject invalid negative eigenvalues."""
    assert_hermitian(A, tol=herm_tol, name="PSD input")
    H = hermitian_part(A)
    evals, evecs = np.linalg.eigh(H)
    min_eig = float(np.min(evals))
    if min_eig < -psd_tol:
        raise ValueError(f"Matrix is not PSD: min eigenvalue {min_eig:.3e} < -{psd_tol:.3e}.")
    evals_clean = np.where(evals < 0.0, 0.0, evals)
    return (evecs * np.sqrt(evals_clean)) @ evecs.conj().T


def partial_trace(
    rho: np.ndarray,
    dims: Tuple[int, int],
    trace_out: int = 0,
) -> np.ndarray:
    """Compute partial trace over subsystem 0 (P) or 1 (S) for bipartite (d_P, d_S) operator."""
    d_p, d_s = dims
    rho = np.asarray(rho, dtype=np.complex128)
    if rho.shape != (d_p * d_s, d_p * d_s):
        raise ValueError(f"Shape {rho.shape} incompatible with dims {dims}.")
    reshaped = rho.reshape(d_p, d_s, d_p, d_s)
    if trace_out == 0:
        return np.trace(reshaped, axis1=0, axis2=2)
    if trace_out == 1:
        return np.trace(reshaped, axis1=1, axis2=3)
    raise ValueError(f"trace_out must be 0 or 1, got {trace_out}.")


def operator_schmidt_rank(
    op: np.ndarray,
    dims: Tuple[int, int],
    sv_tol: float = 1e-10,
) -> Tuple[int, np.ndarray]:
    """Compute operator Schmidt rank and singular values across (d_P, d_S) bipartition."""
    d_p, d_s = dims
    op = np.asarray(op, dtype=np.complex128)
    if op.shape != (d_p * d_s, d_p * d_s):
        raise ValueError(f"Operator shape {op.shape} incompatible with dims {dims}.")
    # Reshape op[(i,a),(j,b)] -> T[(i,j),(a,b)]
    realigned = op.reshape(d_p, d_s, d_p, d_s).transpose(0, 2, 1, 3).reshape(d_p * d_p, d_s * d_s)
    sv = np.linalg.svd(realigned, compute_uv=False)
    rank = int(np.sum(sv > sv_tol * max(1.0, float(sv[0]) if sv.size > 0 else 1.0)))
    return rank, sv
