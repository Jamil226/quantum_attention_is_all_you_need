"""Controlled state and effect perturbations preserving physical validity."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

from .numerical_utils import PROB_ZERO_TOL, hermitian_part
from .operator_norms import operator_norm, trace_norm
from .quantum_effects import validate_effect
from .quantum_states import pure_state_density, validate_density_matrix


def halmos_projective_extremizer(alpha: float, delta_E: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct explicit C^4 Halmos two-block projective extremizer (P, P_tilde, rho)
    from Theorem 5.9(3), achieving exact equality with omega_{C_proj}(alpha, 0, delta_E).
    """
    if not (0.0 < alpha <= 1.0) or not (0.0 <= delta_E <= 1.0):
        raise ValueError(f"Require alpha in (0, 1] and delta_E in [0, 1], got ({alpha}, {delta_E}).")
    d_crit = math.sqrt(2.0 * alpha) if alpha <= 0.5 else 2.0 * math.sqrt(max(0.0, alpha * (1.0 - alpha)))
    d_eff = min(delta_E, d_crit)
    theta = math.asin(min(1.0, d_eff))
    basis = np.eye(4, dtype=np.complex128)
    e0, e1, e2, e3 = basis[:, 0], basis[:, 1], basis[:, 2], basis[:, 3]
    th_vec = math.cos(theta) * e0 + math.sin(theta) * e1
    th2_vec = math.cos(theta) * e2 + math.sin(theta) * e3
    P = hermitian_part(np.outer(e0, e0.conj()) + np.outer(e2, e2.conj()))
    P_tilde = hermitian_part(np.outer(th_vec, th_vec.conj()) + np.outer(th2_vec, th2_vec.conj()))
    psi_plus = math.cos(theta / 2.0) * e0 + math.sin(theta / 2.0) * e1
    psi_minus = -math.sin(theta / 2.0) * e2 + math.cos(theta / 2.0) * e3
    if abs(theta - 0.5 * math.pi) < 1e-15:
        p = 0.5
    else:
        p = (alpha - (math.sin(theta / 2.0) ** 2)) / math.cos(theta)
    p = min(1.0, max(0.0, p))
    psi = math.sqrt(p) * psi_plus + math.sqrt(max(0.0, 1.0 - p)) * psi_minus
    rho = pure_state_density(psi)
    validate_effect(P, name="P_halmos")
    validate_effect(P_tilde, name="P_tilde_halmos")
    validate_density_matrix(rho, name="rho_halmos")
    return P, P_tilde, rho


def general_sym_c4_witness(alpha: float, delta_E: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct the symmetric C^4 general-effect witness (E, E_tilde, rho) from Theorem 5.9(2)
    valid for alpha in [delta_E / 2, 1] and delta_E in [0, 1].
    """
    if alpha < delta_E / 2.0 or not (0.0 < alpha <= 1.0) or not (0.0 <= delta_E <= 1.0):
        raise ValueError(f"Require delta_E/2 <= alpha <= 1 and delta_E in [0, 1], got ({alpha}, {delta_E}).")
    basis = np.eye(4, dtype=np.complex128)
    e0, e1, e2, e3 = basis[:, 0], basis[:, 1], basis[:, 2], basis[:, 3]
    E = hermitian_part(np.outer(e0, e0.conj()) + np.outer(e2, e2.conj()) + delta_E * np.outer(e3, e3.conj()))
    E_tilde = hermitian_part(np.outer(e0, e0.conj()) + delta_E * np.outer(e1, e1.conj()) + np.outer(e2, e2.conj()))
    denom = 1.0 - 0.5 * delta_E
    c = 1.0 if denom <= 0.0 else min(1.0, max(0.0, (alpha - 0.5 * delta_E) / denom))
    psi = (
        math.sqrt(c) * e0 + math.sqrt(max(0.0, 1.0 - c)) * e1
        + math.sqrt(c) * e2 - math.sqrt(max(0.0, 1.0 - c)) * e3
    ) / math.sqrt(2.0)
    rho = pure_state_density(psi)
    validate_effect(E, name="E_sym")
    validate_effect(E_tilde, name="E_tilde_sym")
    validate_density_matrix(rho, name="rho_sym")
    return E, E_tilde, rho


def controlled_state_perturbation(
    rho: np.ndarray,
    target_state: np.ndarray,
    delta_rho: float,
    validate: bool = True,
) -> np.ndarray:
    """
    Convex mixture rho_tilde = (1 - s)*rho + s*target_state scaled so ||rho - rho_tilde||_1 <= delta_rho.
    Exact equality holds when rho and target_state have orthogonal supports and s = delta_rho/2.
    """
    if not (0.0 <= delta_rho <= 2.0):
        raise ValueError(f"delta_rho must lie in [0, 2], got {delta_rho}.")
    dist = trace_norm(rho - target_state)
    s = 0.0 if dist <= PROB_ZERO_TOL else min(1.0, delta_rho / dist)
    rho_tilde = hermitian_part((1.0 - s) * rho + s * target_state)
    if validate:
        validate_density_matrix(rho_tilde, name="rho_tilde")
    return rho_tilde


def controlled_effect_perturbation(
    E: np.ndarray,
    H_dir: np.ndarray,
    delta_E: float,
    validate: bool = True,
) -> np.ndarray:
    """Add Hermitian direction scaled to operator norm <= delta_E while enforcing 0 <= E_tilde <= I."""
    if delta_E < 0.0:
        raise ValueError("delta_E must be >= 0.")
    H_dir = hermitian_part(H_dir)
    nrm = operator_norm(H_dir)
    if nrm <= PROB_ZERO_TOL or delta_E == 0.0:
        return E.copy()
    step = (delta_E / nrm) * H_dir
    E_tilde = hermitian_part(E + step)
    if validate:
        validate_effect(E_tilde, name="E_tilde")
    return E_tilde


def rank2_projective_unitary_perturbation(
    P: np.ndarray,
    vec_in_range: np.ndarray,
    vec_perp: np.ndarray,
    delta_E: float,
) -> np.ndarray:
    """
    Projective rotation P_tilde = P - |v><v| + |v'><v'| with |v'> = cos(alpha)|v> + sin(alpha)|u>,
    sin(alpha) = delta_E, ||P - P_tilde||_op = delta_E (exact).
    """
    if not (0.0 <= delta_E <= 1.0):
        raise ValueError("Require 0 <= delta_E <= 1.")
    v = np.asarray(vec_in_range, dtype=np.complex128).reshape(-1)
    u = np.asarray(vec_perp, dtype=np.complex128).reshape(-1)
    v /= np.linalg.norm(v)
    u /= np.linalg.norm(u)
    alpha = math.asin(delta_E)
    v_prime = math.cos(alpha) * v + math.sin(alpha) * u
    P_tilde = hermitian_part(P - np.outer(v, v.conj()) + np.outer(v_prime, v_prime.conj()))
    validate_effect(P_tilde, name="P_tilde")
    return P_tilde


def random_unitary_conjugation_projector(
    P: np.ndarray,
    delta_E: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float]:
    """Generate rotated orthogonal projector U P U^H with ||P - U P U^H||_op <= delta_E."""
    d = P.shape[0]
    G = rng.normal(size=(d, d)) + 1.0j * rng.normal(size=(d, d))
    H = hermitian_part(G)
    evals, evecs = np.linalg.eigh(H)
    t_scale = math.asin(min(1.0, delta_E)) / max(float(np.max(np.abs(evals))), 1e-12)
    U = (evecs * np.exp(1.0j * t_scale * evals)) @ evecs.conj().T
    P_tilde = hermitian_part(U @ P @ U.conj().T)
    actual_dE = operator_norm(P - P_tilde)
    if actual_dE > delta_E + 1e-10:
        # Linearly shrink rotation angle once to guarantee <= delta_E strictly
        ratio = (delta_E * 0.999) / actual_dE
        U = (evecs * np.exp(1.0j * (t_scale * ratio) * evals)) @ evecs.conj().T
        P_tilde = hermitian_part(U @ P @ U.conj().T)
        actual_dE = operator_norm(P - P_tilde)
    validate_effect(P_tilde, name="P_tilde")
    return P_tilde, actual_dE
