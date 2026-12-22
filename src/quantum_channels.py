"""CPTP quantum noise channels (depolarizing, phase damping, amplitude damping)."""

from __future__ import annotations

import math
from typing import List

import numpy as np

from .numerical_utils import HERMITIAN_TOL, hermitian_part
from .quantum_states import validate_density_matrix


def verify_cptp_kraus(kraus_ops: List[np.ndarray], tol: float = HERMITIAN_TOL) -> float:
    """Verify sum_r K_r^H K_r = I and return max norm residual."""
    d = kraus_ops[0].shape[0]
    acc = np.zeros((d, d), dtype=np.complex128)
    for K in kraus_ops:
        acc += K.conj().T @ K
    resid = float(np.max(np.abs(acc - np.eye(d, dtype=np.complex128))))
    if resid > tol:
        raise ValueError(f"Kraus completeness failed: max |sum K^H K - I| = {resid:.3e} > {tol:.3e}.")
    return resid


def apply_kraus_channel(rho: np.ndarray, kraus_ops: List[np.ndarray], validate: bool = True) -> np.ndarray:
    """Apply Phi(rho) = sum_r K_r rho K_r^H after verifying trace preservation."""
    if validate:
        validate_density_matrix(rho, name="rho_in")
        verify_cptp_kraus(kraus_ops)
    out = np.zeros_like(rho, dtype=np.complex128)
    for K in kraus_ops:
        out += K @ rho @ K.conj().T
    out = hermitian_part(out)
    if validate:
        validate_density_matrix(out, name="rho_out")
    return out


def single_qubit_phase_damping_kraus(gamma: float) -> List[np.ndarray]:
    """Single-qubit dephasing channel Z_gamma(sigma) = (1-gamma) sigma + gamma Z sigma Z."""
    if not (0.0 <= gamma <= 0.5):
        raise ValueError(f"Phase damping gamma must lie in [0, 0.5], got {gamma}.")
    I2 = np.eye(2, dtype=np.complex128)
    Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    return [math.sqrt(1.0 - gamma) * I2, math.sqrt(gamma) * Z]


def single_qubit_amplitude_damping_kraus(gamma: float) -> List[np.ndarray]:
    """Single-qubit amplitude damping Kraus operators K_0, K_1."""
    if not (0.0 <= gamma <= 1.0):
        raise ValueError(f"Amplitude damping gamma must lie in [0, 1], got {gamma}.")
    K0 = np.array([[1.0, 0.0], [0.0, math.sqrt(1.0 - gamma)]], dtype=np.complex128)
    K1 = np.array([[0.0, math.sqrt(gamma)], [0.0, 0.0]], dtype=np.complex128)
    return [K0, K1]


def apply_single_qubit_kraus_at_wire(
    rho: np.ndarray,
    kraus_ops: List[np.ndarray],
    target_qubit: int,
    num_qubits: int,
) -> np.ndarray:
    """Apply a single-qubit Kraus map on wire target_qubit of an num_qubits state without full Kron."""
    dim = 1 << num_qubits
    if rho.shape != (dim, dim):
        raise ValueError(f"State shape {rho.shape} incompatible with {num_qubits} qubits.")
    # Reshape rho to (left, 2, right, left, 2, right)
    left = 1 << target_qubit
    right = 1 << (num_qubits - target_qubit - 1)
    r6 = rho.reshape(left, 2, right, left, 2, right)
    out6 = np.zeros_like(r6, dtype=np.complex128)
    for K in kraus_ops:
        # Reshape indices: (i=left, a=2, j=right, k=left, b=2, l=right)
        tmp = np.einsum("pa,iajkbl,qb->ipjkql", K, r6, K.conj())
        out6 += tmp
    return hermitian_part(out6.reshape(dim, dim))


def apply_iid_single_qubit_channel(
    rho: np.ndarray,
    kraus_ops: List[np.ndarray],
    num_qubits: int,
    validate: bool = True,
) -> np.ndarray:
    """Apply N^{tensor L}(rho) sequentially wire by wire (O(L * D^2) tensor contractions)."""
    if validate:
        validate_density_matrix(rho, name="rho_in")
        verify_cptp_kraus(kraus_ops)
    cur = rho.copy()
    for q in range(num_qubits):
        cur = apply_single_qubit_kraus_at_wire(cur, kraus_ops, q, num_qubits)
    cur = hermitian_part(cur)
    if validate:
        validate_density_matrix(cur, name="rho_out")
    return cur


def global_depolarizing_channel(rho: np.ndarray, q: float, validate: bool = True) -> np.ndarray:
    """Apply N_{dep,q}(rho) = (1-q) rho + q I/D."""
    if not (0.0 <= q <= 1.0):
        raise ValueError(f"Depolarizing strength q must lie in [0, 1], got {q}.")
    if validate:
        validate_density_matrix(rho, name="rho_in")
    D = rho.shape[0]
    out = hermitian_part((1.0 - q) * rho + (q / D) * np.eye(D, dtype=np.complex128))
    if validate:
        validate_density_matrix(out, name="rho_out")
    return out
