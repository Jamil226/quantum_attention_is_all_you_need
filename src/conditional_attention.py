"""Conditional quantum attention mapping, induced outputs, and matrix-free sparse evaluation."""

from __future__ import annotations

import math
from typing import Dict, Sequence, Tuple

import numpy as np

from .contextual_spaces import positional_projector
from .numerical_utils import PROB_ZERO_TOL, hermitian_part
from .operator_norms import matrix_sqrt_psd, partial_trace
from .quantum_effects import validate_effect
from .quantum_states import validate_density_matrix


def measurement_probability(
    E: np.ndarray,
    rho: np.ndarray,
    validate: bool = True,
) -> float:
    """Compute a_E(rho) = Tr(E rho) in [0, 1]."""
    if validate:
        validate_effect(E)
        validate_density_matrix(rho)
    val = float(np.real(np.trace(E @ rho)))
    return val


def unnormalized_luders(
    E: np.ndarray,
    rho: np.ndarray,
    sqrt_E: np.ndarray | None = None,
    validate: bool = True,
) -> np.ndarray:
    """Compute linear CP trace-nonincreasing map Phi_E(rho) = sqrt(E) rho sqrt(E)."""
    if validate:
        validate_effect(E)
        validate_density_matrix(rho)
    sE = matrix_sqrt_psd(E) if sqrt_E is None else sqrt_E
    return hermitian_part(sE @ rho @ sE)


def conditional_attention(
    E: np.ndarray,
    rho: np.ndarray,
    sqrt_E: np.ndarray | None = None,
    prob_tol: float = PROB_ZERO_TOL,
    validate: bool = True,
) -> Tuple[np.ndarray, float]:
    """
    Compute Q_E(rho) = sqrt(E) rho sqrt(E) / Tr(E rho) and success probability a = Tr(E rho).
    Strictly rejects undefined evaluation when Tr(E rho) <= prob_tol.
    """
    a = measurement_probability(E, rho, validate=validate)
    if a <= prob_tol:
        raise ValueError(f"Conditional attention undefined: Tr(E rho) = {a:.3e} <= {prob_tol:.3e}.")
    phi = unnormalized_luders(E, rho, sqrt_E=sqrt_E, validate=False)
    Q = hermitian_part(phi / a)
    if validate:
        validate_density_matrix(Q, name="Q_E(rho)")
    return Q, a


def induced_positional_distribution(
    Q_rho: np.ndarray,
    M: int,
    d_s: int,
) -> np.ndarray:
    """Compute positional attention probabilities p(j) = Tr(Pi_j Q_E(rho)) for j=0..M-1."""
    probs = np.empty(M, dtype=np.float64)
    for j in range(M):
        Pi_j = positional_projector(j, M, d_s)
        probs[j] = float(np.real(np.trace(Pi_j @ Q_rho)))
    return probs


def semantic_marginal(Q_rho: np.ndarray, M: int, d_s: int) -> np.ndarray:
    """Compute semantic retrieval output sigma = Tr_P(Q_E(rho))."""
    sig = hermitian_part(partial_trace(Q_rho, (M, d_s), trace_out=0))
    validate_density_matrix(sig, name="sigma")
    return sig


def structured_sparse_eval(
    N: int,
    k: int,
    token_eigvals: Sequence[float] | np.ndarray,
    delta_E: float = 0.0,
    mode: str = "general_leak",
) -> Dict[str, float]:
    """
    Matrix-free exact analytical/structured evaluation for uniform contextual state |Psi_X>
    with strictly k-sparse block effect B_j on S = {0,...,k-1} without dense (N d_S)^2 allocation.
    Supports:
      - 'general_leak': E_tilde = E + delta_E |u_perp><u_perp| (Part IV general)
      - 'projective_leak': rank>=2 projector E=P_S rotated by arcsin(delta_E) onto |u_perp>
      - 'support_preserving': E diagonal inside S perturbed by delta_E on slot 1 (CE-9 / match kernel)
    """
    if not (1 <= k < N):
        raise ValueError(f"Require 1 <= k < N, got k={k}, N={N}.")
    lam = np.asarray(token_eigvals, dtype=np.float64)
    if lam.shape != (k,) or np.any(lam < 0.0) or np.any(lam > 1.0):
        raise ValueError("token_eigvals must have length k with entries in [0, 1].")
    a = float(np.sum(lam) / N)
    if a <= PROB_ZERO_TOL:
        raise ValueError("Zero unperturbed measurement probability.")
    leak_frac = 1.0 - k / N

    if mode == "general_leak":
        leak_prob = delta_E * leak_frac
        a_tilde = a + leak_prob
        tr_dist = 2.0 * math.sqrt(leak_prob / a_tilde) if a_tilde > 0 else 0.0
        tv_dist = leak_prob / a_tilde if a_tilde > 0 else 0.0
        sem_dist = tr_dist  # |u_perp> orthogonal in P_S^perp has orthogonal or separable overlap ceiling
        return {
            "N": float(N),
            "k": float(k),
            "a": a,
            "a_tilde": a_tilde,
            "leak_prob": leak_prob,
            "state_trace_dist": tr_dist,
            "positional_tv": tv_dist,
            "semantic_trace_dist_ub": sem_dist,
        }
    if mode == "projective_leak":
        if k < 2:
            raise ValueError("Projective leakage construction requires k >= 2.")
        leak_prob = (delta_E ** 2) * leak_frac
        a_tilde = a + leak_prob
        tr_dist = 2.0 * math.sqrt(leak_prob / a_tilde) if a_tilde > 0 else 0.0
        tv_dist = leak_prob / a_tilde if a_tilde > 0 else 0.0
        return {
            "N": float(N),
            "k": float(k),
            "a": a,
            "a_tilde": a_tilde,
            "leak_prob": leak_prob,
            "state_trace_dist": tr_dist,
            "positional_tv": tv_dist,
        }
    if mode == "support_preserving":
        if k < 2:
            raise ValueError("Support-preserving CE-9 requires k >= 2.")
        # Exact overlap computation directly in k-dimensional active signal basis!
        lam_tilde = lam.copy()
        idx = 1 if lam[1] + delta_E <= 1.0 else int(np.argmin(lam))
        lam_tilde[idx] = min(1.0, lam[idx] + delta_E)
        a_tilde = float(np.sum(lam_tilde) / N)
        overlap = float(np.sum(np.sqrt(lam * lam_tilde)) / N)
        cos2 = min(1.0, (overlap ** 2) / (a * a_tilde))
        tr_dist = 2.0 * math.sqrt(max(0.0, 1.0 - cos2))
        p_vec = lam / np.sum(lam)
        p_tilde_vec = lam_tilde / np.sum(lam_tilde)
        tv_dist = float(0.5 * np.sum(np.abs(p_vec - p_tilde_vec)))
        return {
            "N": float(N),
            "k": float(k),
            "a": a,
            "a_tilde": a_tilde,
            "leak_prob": 0.0,
            "state_trace_dist": tr_dist,
            "positional_tv": tv_dist,
        }
    raise ValueError(f"Unknown mode '{mode}'.")
