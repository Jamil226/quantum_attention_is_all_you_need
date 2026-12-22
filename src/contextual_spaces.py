"""Contextual Hilbert spaces, QFT positional bases, sparse projectors, and isometric embeddings."""

from __future__ import annotations

import math
from typing import Iterable, Tuple

import numpy as np

from .numerical_utils import ISOMETRY_TOL


def contextual_dimensions(N: int, m: int) -> Tuple[int, int, int, int]:
    """Return (n, M, d_S, M*d_S) with n = max(1, ceil(log2 N)), M = 2^n, d_S = 2^m."""
    if N < 1:
        raise ValueError(f"Context length N must be >= 1, got {N}.")
    if m < 1:
        raise ValueError(f"Semantic qubit count m must be >= 1, got {m}.")
    n = max(1, math.ceil(math.log2(N)))
    M = 1 << n
    d_s = 1 << m
    return n, M, d_s, M * d_s


def fourier_positional_basis(M: int) -> np.ndarray:
    """Return unitary matrix U whose columns |P_j^{(M)}> satisfy <r|P_j> = exp(2*pi*i*j*r/M)/sqrt(M)."""
    if M < 1:
        raise ValueError(f"Dimension M must be >= 1, got {M}.")
    r = np.arange(M, dtype=np.float64)[:, None]
    j = np.arange(M, dtype=np.float64)[None, :]
    return np.exp(2.0j * np.pi * (r @ j) / M) / math.sqrt(M)


def fourier_positional_vector(j: int, M: int) -> np.ndarray:
    """Return single Fourier positional state |P_j^{(M)}> in C^M."""
    if not (0 <= j < M):
        raise ValueError(f"Index j={j} out of range [0, {M - 1}].")
    r = np.arange(M, dtype=np.float64)
    return np.exp(2.0j * np.pi * j * r / M) / math.sqrt(M)


def positional_projector(j: int, M: int, d_s: int) -> np.ndarray:
    """Return Pi_j = |P_j^{(M)}><P_j^{(M)}| tensor I_{d_S}."""
    p_j = fourier_positional_vector(j, M)
    proj_p = np.outer(p_j, p_j.conj())
    return np.kron(proj_p, np.eye(d_s, dtype=np.complex128))


def sparse_support_projector(S: Iterable[int], M: int, d_s: int) -> np.ndarray:
    """Return P_S = sum_{j in S} Pi_j on H_{C,M}."""
    indices = list(S)
    if len(set(indices)) != len(indices):
        raise ValueError("Support index set S contains duplicate entries.")
    U = fourier_positional_basis(M)
    P_pos = np.zeros((M, M), dtype=np.complex128)
    for j in indices:
        if not (0 <= j < M):
            raise ValueError(f"Support index {j} out of bounds [0, {M - 1}].")
        v = U[:, j]
        P_pos += np.outer(v, v.conj())
    return np.kron(P_pos, np.eye(d_s, dtype=np.complex128))


def active_subspace_isometry(N: int, M: int, d_s: int) -> np.ndarray:
    """Return V_N: H_{C,N}^{act} -> H_{C,M} mapping |j>|s> -> |P_j^{(M)}>|s> for j < N."""
    if not (1 <= N <= M):
        raise ValueError(f"Require 1 <= N <= M, got N={N}, M={M}.")
    U = fourier_positional_basis(M)
    return np.kron(U[:, :N], np.eye(d_s, dtype=np.complex128))


def fourier_extension_isometry(N: int, N_prime: int, d_s: int) -> np.ndarray:
    """
    Construct J_{N,N'}: C^{N*d_S} -> C^{N'*d_S} (in the Fourier active bases of M, M')
    or full ambient embedding H_{C,M} -> H_{C,M'} when acting on active vectors:
    here returns J: H_{C,M} -> H_{C,M'} restricted to H_{C,N}^{act} -> H_{C,N'}^{act} as
    matrix J_act in C^{(M'*d_S) x (M*d_S)} mapping |P_j^{(M)}>|s> -> |P_j^{(M')}>|s> for 0<=j<N,
    or exact active-coordinate matrix V_{N,N'} in C^{N' d_S x N d_S}.
    """
    if not (1 <= N <= N_prime):
        raise ValueError(f"Require 1 <= N <= N', got N={N}, N'={N_prime}.")
    _, M, _, _ = contextual_dimensions(N, 1)
    _, M_prime, _, _ = contextual_dimensions(N_prime, 1)
    U_M = fourier_positional_basis(M)
    U_Mp = fourier_positional_basis(M_prime)
    # J_P maps |P_j^{(M)}> -> |P_j^{(M')}> for j = 0,...,N-1 on active subspace H_{C,N}^{act}
    J_P = U_Mp[:, :N] @ U_M[:, :N].conj().T
    J = np.kron(J_P, np.eye(d_s, dtype=np.complex128))
    # Verify isometry on H_{C,N}^{act}
    V_N = active_subspace_isometry(N, M, d_s)
    gram = V_N.conj().T @ J.conj().T @ J @ V_N
    err = float(np.max(np.abs(gram - np.eye(N * d_s))))
    if err > ISOMETRY_TOL:
        raise RuntimeError(f"Fourier extension isometry validation failed: err={err:.3e}.")
    return J


def active_to_active_isometry(N: int, N_prime: int, d_s: int) -> np.ndarray:
    """
    Exact isometry J: H_{C,N}^{act} -> H_{C,N'}^{act} embedded inside H_{C,M'}
    given in full ambient coordinates as V_{N'}^H? Returns ambient map J_emb in C^{(M'*d_S) x (N*d_S)}
    with J_emb^H J_emb = I_{N d_S} where input basis is {|P_j^{(M)}>|s>}_{j<N} -> simply I_{N} padded in QFT basis.
    """
    _, M_prime, _, _ = contextual_dimensions(N_prime, 1)
    U_Mp = fourier_positional_basis(M_prime)
    return np.kron(U_Mp[:, :N], np.eye(d_s, dtype=np.complex128))
