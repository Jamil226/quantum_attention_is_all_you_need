"""Positive semidefinite quantum attention effects, projectors, and block-diagonal operators."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .contextual_spaces import fourier_positional_basis
from .numerical_utils import EIG_PSD_TOL, HERMITIAN_TOL, assert_hermitian, hermitian_part


def validate_effect(
    E: np.ndarray,
    psd_tol: float = EIG_PSD_TOL,
    herm_tol: float = HERMITIAN_TOL,
    name: str = "E",
) -> None:
    """Strictly verify 0 <= E <= I without silent eigenvalue clipping."""
    assert_hermitian(E, tol=herm_tol, name=name)
    H = hermitian_part(E)
    evals = np.linalg.eigvalsh(H)
    min_eig = float(np.min(evals))
    max_eig = float(np.max(evals))
    if min_eig < -psd_tol:
        raise ValueError(f"{name} is not PSD: min eig {min_eig:.3e} < -{psd_tol:.3e}.")
    if max_eig > 1.0 + psd_tol:
        raise ValueError(f"{name} exceeds I: max eig {max_eig:.3e} > 1 + {psd_tol:.3e}.")


def random_effect(
    dim: int,
    rng: np.random.Generator,
    rank: int | None = None,
    eig_floor: float = 0.0,
    eig_ceil: float = 1.0,
) -> np.ndarray:
    """Generate a valid effect 0 <= E <= I with controllable rank and spectral bounds."""
    if not (0.0 <= eig_floor <= eig_ceil <= 1.0):
        raise ValueError("Require 0 <= eig_floor <= eig_ceil <= 1.")
    r = dim if rank is None else rank
    Q, _ = np.linalg.qr(rng.normal(size=(dim, dim)) + 1.0j * rng.normal(size=(dim, dim)))
    evals = np.zeros(dim, dtype=np.float64)
    if r > 0:
        evals[:r] = rng.uniform(eig_floor, eig_ceil, size=r)
    E = (Q * evals) @ Q.conj().T
    E = hermitian_part(E)
    validate_effect(E)
    return E


def random_projector(dim: int, rank: int, rng: np.random.Generator) -> np.ndarray:
    """Generate a Haar-random orthogonal projector of exact rank in C^dim."""
    if not (0 <= rank <= dim):
        raise ValueError(f"Projector rank {rank} out of [0, {dim}].")
    if rank == 0:
        return np.zeros((dim, dim), dtype=np.complex128)
    Q, _ = np.linalg.qr(rng.normal(size=(dim, dim)) + 1.0j * rng.normal(size=(dim, dim)))
    P = hermitian_part(Q[:, :rank] @ Q[:, :rank].conj().T)
    validate_effect(P)
    return P


def block_diagonal_effect(B_blocks: Sequence[np.ndarray], M: int) -> np.ndarray:
    """Construct E_diag = sum_{j=0}^{M-1} |P_j^{(M)}><P_j^{(M)}| tensor B_j."""
    if len(B_blocks) != M:
        raise ValueError(f"Expected {M} blocks, got {len(B_blocks)}.")
    U = fourier_positional_basis(M)
    d_s = B_blocks[0].shape[0]
    E = np.zeros((M * d_s, M * d_s), dtype=np.complex128)
    for j, B in enumerate(B_blocks):
        validate_effect(B, name=f"B_{j}")
        pj = U[:, j]
        E += np.kron(np.outer(pj, pj.conj()), hermitian_part(B))
    E = hermitian_part(E)
    validate_effect(E)
    return E


def scalar_diagonal_effect(weights: Sequence[float], M: int, d_s: int) -> np.ndarray:
    """Construct E_scalar = sum_j w_j |P_j><P_j| tensor I_{d_S}."""
    if len(weights) != M:
        raise ValueError(f"Expected {M} weights, got {len(weights)}.")
    I_s = np.eye(d_s, dtype=np.complex128)
    blocks = []
    for w in weights:
        if not (0.0 <= w <= 1.0):
            raise ValueError(f"Scalar effect weight {w} outside [0, 1].")
        blocks.append(w * I_s)
    return block_diagonal_effect(blocks, M)


def symmetric_swap_projector(M: int, d_s: int) -> np.ndarray:
    """
    Construct the coherent symmetric-subspace orthogonal projector E_SYM^{(r)}
    from Theorem IV / Audit 4.5, with r = min(M, d_S) >= 2 and OSR = min(M^2, d_S^2).
    """
    r = min(M, d_s)
    if r < 2:
        raise ValueError("Require min(M, d_S) >= 2.")
    U = fourier_positional_basis(M)
    P_pos_r = U[:, :r] @ U[:, :r].conj().T
    I_sem_r = np.zeros((d_s, d_s), dtype=np.complex128)
    I_sem_r[:r, :r] = np.eye(r, dtype=np.complex128)
    flip = np.zeros((M * d_s, M * d_s), dtype=np.complex128)
    for j in range(r):
        pj = U[:, j]
        sj = np.zeros(d_s, dtype=np.complex128)
        sj[j] = 1.0
        for k in range(r):
            pk = U[:, k]
            sk = np.zeros(d_s, dtype=np.complex128)
            sk[k] = 1.0
            flip += np.kron(np.outer(pj, pk.conj()), np.outer(sk, sj.conj()))
    E = hermitian_part(0.5 * (np.kron(P_pos_r, I_sem_r) + flip))
    validate_effect(E, name="E_SYM")
    return E
