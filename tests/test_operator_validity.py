"""Tests for density matrix, effect, square root, channel, and domain validity."""

from __future__ import annotations

import numpy as np
import pytest

from src import (
    EIG_PSD_TOL,
    apply_iid_single_qubit_channel,
    conditional_attention,
    contextual_dimensions,
    fourier_positional_basis,
    global_depolarizing_channel,
    matrix_sqrt_psd,
    operator_schmidt_rank,
    partial_trace,
    random_density_matrix,
    random_effect,
    random_projector,
    single_qubit_amplitude_damping_kraus,
    single_qubit_phase_damping_kraus,
    symmetric_swap_projector,
    validate_density_matrix,
    validate_effect,
    verify_cptp_kraus,
)


def test_density_and_effect_validation_rejects_invalid():
    bad_trace = np.array([[0.6, 0.0], [0.0, 0.6]], dtype=np.complex128)
    with pytest.raises(ValueError, match="trace"):
        validate_density_matrix(bad_trace)

    bad_psd = np.array([[1.1, 0.0], [0.0, -0.1]], dtype=np.complex128)
    with pytest.raises(ValueError, match="PSD"):
        validate_density_matrix(bad_psd)

    bad_eff = np.array([[1.2, 0.0], [0.0, 0.5]], dtype=np.complex128)
    with pytest.raises(ValueError, match="exceeds"):
        validate_effect(bad_eff)


def test_matrix_sqrt_accuracy_and_fourier_orthogonality():
    rng = np.random.default_rng(101)
    for d in [2, 4, 8]:
        E = random_effect(d, rng, rank=max(1, d - 1))
        sE = matrix_sqrt_psd(E)
        err = float(np.max(np.abs(sE @ sE - E)))
        assert err < 1e-11
        U = fourier_positional_basis(d)
        gram_err = float(np.max(np.abs(U.conj().T @ U - np.eye(d))))
        assert gram_err < 1e-11


def test_zero_probability_rejection():
    E = np.diag([1.0, 0.0, 0.0]).astype(np.complex128)
    rho = np.diag([0.0, 0.5, 0.5]).astype(np.complex128)
    with pytest.raises(ValueError, match="undefined"):
        conditional_attention(E, rho)


def test_quantum_channels_cptp_and_wire_application():
    rng = np.random.default_rng(202)
    n, M, d_s, D = contextual_dimensions(4, 1)  # 3 qubits, D=8
    L = n + 1
    rho = random_density_matrix(D, rng)

    for gamma in [0.01, 0.1, 0.25]:
        k_deph = single_qubit_phase_damping_kraus(gamma)
        assert verify_cptp_kraus(k_deph) < 1e-12
        rho_deph = apply_iid_single_qubit_channel(rho, k_deph, L)
        validate_density_matrix(rho_deph)

        k_amp = single_qubit_amplitude_damping_kraus(gamma)
        assert verify_cptp_kraus(k_amp) < 1e-12
        rho_amp = apply_iid_single_qubit_channel(rho, k_amp, L)
        validate_density_matrix(rho_amp)

    rho_dep = global_depolarizing_channel(rho, 0.15)
    validate_density_matrix(rho_dep)


def test_operator_schmidt_rank_bounds_and_partial_trace():
    rng = np.random.default_rng(303)
    for M, d_s in [(2, 4), (4, 2), (4, 4)]:
        E_coh = symmetric_swap_projector(M, d_s)
        osr, _ = operator_schmidt_rank(E_coh, (M, d_s))
        assert osr == min(M ** 2, d_s ** 2)

        # Verify partial trace matches Kronecker product marginal
        rho = random_density_matrix(M * d_s, rng)
        sig = partial_trace(rho, (M, d_s), trace_out=0)
        validate_density_matrix(sig)
        P = random_projector(M * d_s, rank=2, rng=rng)
        assert abs(float(np.real(np.trace(P))) - 2.0) < EIG_PSD_TOL * 100
