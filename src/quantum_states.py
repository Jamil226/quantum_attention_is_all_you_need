"""Quantum density operators, semantic feature states, and contextual states."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .contextual_spaces import contextual_dimensions, fourier_positional_basis
from .numerical_utils import EIG_PSD_TOL, HERMITIAN_TOL, TRACE_TOL, assert_hermitian, hermitian_part


def validate_density_matrix(
    rho: np.ndarray,
    psd_tol: float = EIG_PSD_TOL,
    herm_tol: float = HERMITIAN_TOL,
    trace_tol: float = TRACE_TOL,
    name: str = "rho",
) -> None:
    """Strictly validate rho >= 0 and Tr(rho) = 1 without silent eigenvalue clipping."""
    assert_hermitian(rho, tol=herm_tol, name=name)
    H = hermitian_part(rho)
    tr = float(np.real(np.trace(H)))
    if abs(tr - 1.0) > trace_tol:
        raise ValueError(f"{name} trace must be 1, got {tr:.12f} (diff {abs(tr - 1.0):.3e}).")
    evals = np.linalg.eigvalsh(H)
    min_eig = float(np.min(evals))
    if min_eig < -psd_tol:
        raise ValueError(f"{name} is not PSD: min eigenvalue {min_eig:.3e} < -{psd_tol:.3e}.")


def pure_state_density(psi: np.ndarray, validate: bool = True) -> np.ndarray:
    """Convert normalized vector |psi> into density matrix |psi><psi|."""
    psi = np.asarray(psi, dtype=np.complex128).reshape(-1)
    norm = float(np.linalg.norm(psi))
    if abs(norm - 1.0) > TRACE_TOL:
        raise ValueError(f"State vector must be normalized (||psi||_2 = {norm:.12f}).")
    rho = np.outer(psi, psi.conj())
    if validate:
        validate_density_matrix(rho)
    return rho


def random_density_matrix(
    dim: int,
    rng: np.random.Generator,
    rank: int | None = None,
) -> np.ndarray:
    """Generate a reproducible Wishart-ensemble density matrix rho in D(C^dim)."""
    r = dim if rank is None else rank
    if not (1 <= r <= dim):
        raise ValueError(f"Rank r={r} must satisfy 1 <= r <= dim={dim}.")
    G = rng.normal(size=(dim, r)) + 1.0j * rng.normal(size=(dim, r))
    M = G @ G.conj().T
    tr = float(np.real(np.trace(M)))
    if tr <= 0.0:
        raise RuntimeError("Degenerate Wishart draw with zero trace.")
    rho = M / tr
    validate_density_matrix(rho)
    return rho


def random_pure_state(dim: int, rng: np.random.Generator) -> np.ndarray:
    """Generate a Haar-random normalized state vector |psi> in C^dim."""
    v = rng.normal(size=dim) + 1.0j * rng.normal(size=dim)
    v /= np.linalg.norm(v)
    return v


def semantic_state_from_angle(theta: float, phase: float = 0.0, d_s: int = 2) -> np.ndarray:
    """Construct normalized semantic state cos(theta)|0> + exp(i*phase)*sin(theta)|1> in C^{d_S}."""
    if d_s < 2:
        raise ValueError(f"Require d_s >= 2, got {d_s}.")
    vec = np.zeros(d_s, dtype=np.complex128)
    vec[0] = math.cos(theta)
    vec[1] = np.exp(1.0j * phase) * math.sin(theta)
    return vec


def contextual_pure_state(
    N: int,
    semantic_vectors: Sequence[np.ndarray],
    M: int | None = None,
) -> np.ndarray:
    """
    Construct |Psi_X> = (1/sqrt(N)) sum_{j=0}^{N-1} |P_j^{(M)}> tensor |phi_j> in C^{M*d_S}.
    """
    if len(semantic_vectors) != N:
        raise ValueError(f"Expected {N} semantic vectors, got {len(semantic_vectors)}.")
    if N < 1:
        raise ValueError("N must be >= 1.")
    d_s = len(semantic_vectors[0])
    if M is None:
        _, M, _, _ = contextual_dimensions(N, max(1, math.ceil(math.log2(d_s))))
    U = fourier_positional_basis(M)
    pos_block = U[:, :N]
    sem_mat = np.column_stack([np.asarray(v, dtype=np.complex128).reshape(d_s) for v in semantic_vectors])
    for j in range(N):
        nrm = float(np.linalg.norm(sem_mat[:, j]))
        if abs(nrm - 1.0) > TRACE_TOL:
            raise ValueError(f"Semantic vector {j} is not normalized (norm={nrm:.12f}).")
    # Sum_{j} (pos_block[:,j] tensor sem_mat[:,j]) / sqrt(N)
    psi_mat = (pos_block @ sem_mat.T) / math.sqrt(N)
    return psi_mat.reshape(M * d_s)


def weighted_contextual_state(
    weights: Sequence[float],
    semantic_vectors: Sequence[np.ndarray],
    M: int | None = None,
) -> np.ndarray:
    """Construct weighted |Psi_{X,w}> = sum_{j=0}^{N-1} sqrt(w_j) |P_j^{(M)}> tensor |phi_j>."""
    w = np.asarray(weights, dtype=np.float64)
    N = len(w)
    if np.any(w < -TRACE_TOL) or abs(float(np.sum(w)) - 1.0) > TRACE_TOL:
        raise ValueError("Weights must be nonnegative and sum to 1.")
    w = np.maximum(w, 0.0)
    if len(semantic_vectors) != N:
        raise ValueError("Mismatch between weights and semantic vectors length.")
    d_s = len(semantic_vectors[0])
    if M is None:
        n = max(1, math.ceil(math.log2(N)))
        M = 1 << n
    U = fourier_positional_basis(M)
    pos_block = U[:, :N] * np.sqrt(w)[None, :]
    sem_mat = np.column_stack([np.asarray(v, dtype=np.complex128).reshape(d_s) for v in semantic_vectors])
    psi_mat = pos_block @ sem_mat.T
    return psi_mat.reshape(M * d_s)
