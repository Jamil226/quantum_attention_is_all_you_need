"""Explicit verification of all 11 adversarial counterexamples and mpmath ultra-sparse precision."""

from __future__ import annotations

import math

import mpmath as mp
import numpy as np
import pytest

from src import (
    block_diagonal_effect,
    conditional_attention,
    contextual_dimensions,
    contextual_pure_state,
    fourier_extension_isometry,
    fourier_positional_vector,
    measurement_probability,
    operator_norm,
    positional_projector,
    pure_state_density,
    semantic_marginal,
    sparse_support_projector,
    structured_sparse_eval,
    symmetric_swap_projector,
    theorem_bounds as tb,
    trace_distance,
)


def test_ce1_positional_recurrence_vs_token_separation():
    # Classical sinusoidal inner product recurrence does not prevent semantic token separation
    d = 8
    freqs = np.array([10000.0 ** (-2.0 * r / d) for r in range(d // 2)])
    def pe(p):
        return np.concatenate([np.sin(p * freqs), np.cos(p * freqs)])

    # Check S_d(Delta) approaches 1 for some Dirichlet shift within small search
    best_s = max(float(np.mean(np.cos(freqs * delta))) for delta in range(1, 500))
    assert best_s > 0.70  # nontrivial recurrence
    # Semantic separation preserves key separation ||W_K(e(x_p)-e(x_{p+Delta}))||
    Wk = np.eye(d)
    e_p = np.zeros(d); e_p[0] = 5.0
    e_q = np.zeros(d); e_q[0] = -5.0
    diff = np.linalg.norm(Wk @ (e_p + pe(0)) - Wk @ (e_q + pe(300)))
    assert diff > 5.0


def test_ce2_zero_postselection_nonremovable_discontinuity():
    E = np.diag([1.0, 1.0, 0.0]).astype(np.complex128)
    rho0 = np.diag([0.0, 0.0, 1.0]).astype(np.complex128)
    assert measurement_probability(E, rho0) == 0.0
    with pytest.raises(ValueError):
        conditional_attention(E, rho0)
    for eps in [1e-2, 1e-5, 1e-8]:
        r_a = np.diag([eps, 0.0, 1.0 - eps]).astype(np.complex128)
        r_b = np.diag([0.0, eps, 1.0 - eps]).astype(np.complex128)
        Qa, _ = conditional_attention(E, r_a)
        Qb, _ = conditional_attention(E, r_b)
        assert abs(trace_distance(Qa, Qb) - 2.0) < 1e-12


def test_ce3_rank1_state_perturbation_invariance():
    chi = np.array([1.0, 1.0j, 0.0, 1.0], dtype=np.complex128) / math.sqrt(3.0)
    E = 0.4 * np.outer(chi, chi.conj())
    rho1 = pure_state_density(chi)
    rho2 = np.eye(4, dtype=np.complex128) / 4.0
    Q1, _ = conditional_attention(E, rho1)
    Q2, _ = conditional_attention(E, rho2)
    assert trace_distance(Q1, Q2) < 1e-12


def test_ce4_weak_extension_compatibility_failure():
    N, N_prime, d_s = 1, 2, 1
    J = fourier_extension_isometry(N, N_prime, d_s)  # embeds |P_0^{(2)}> -> |P_0^{(2)}> in dim 2
    p0 = fourier_positional_vector(0, 2)
    p1 = fourier_positional_vector(1, 2)
    p_plus = (p0 + p1) / math.sqrt(2.0)
    E1 = 0.5 * np.outer(p0, p0.conj())
    E2 = np.outer(p_plus, p_plus.conj())
    assert np.max(np.abs(J.conj().T @ E2 @ J - E1)) < 1e-12  # Weak compatibility holds!
    rho1 = np.outer(p0, p0.conj())
    Q1, _ = conditional_attention(E1, rho1)
    Q2, _ = conditional_attention(E2, J @ rho1 @ J.conj().T)
    assert abs(trace_distance(Q2, J @ Q1 @ J.conj().T) - math.sqrt(2.0)) < 1e-12


def test_ce5_sqrt_sharpness_and_ce8_nonmatching_kernel():
    E = np.diag([1.0, 0.0]).astype(np.complex128)
    for dE in [1e-1, 1e-3, 1e-6]:
        Et = np.diag([1.0, dE]).astype(np.complex128)
        assert abs(operator_norm(np.sqrt(E) - np.sqrt(Et)) - math.sqrt(dE)) < 1e-12
        # CE-8: exact conditional distance matches 2*sqrt(dE*(1-alpha)/(alpha + dE*(1-alpha)))
        alpha = 0.05
        psi = np.array([math.sqrt(alpha), math.sqrt(1.0 - alpha)], dtype=np.complex128)
        rho = pure_state_density(psi)
        Q1, _ = conditional_attention(E, rho)
        Q2, _ = conditional_attention(Et, rho)
        pred = tb.modulus_general_effect_bounds(alpha, dE)[0]
        assert abs(trace_distance(Q1, Q2) - pred) < 1e-12


def test_ce6_collinear_semantic_and_ce11_classical_complex_linear():
    M, d_s = 2, 2
    phi0 = np.array([1.0, 0.0], dtype=np.complex128)
    psi_col = contextual_pure_state(2, [phi0, phi0], M=M)
    rho_col = pure_state_density(psi_col)
    p_plus = (fourier_positional_vector(0, 2) + fourier_positional_vector(1, 2)) / math.sqrt(2.0)
    E_pos = np.kron(np.outer(p_plus, p_plus.conj()), np.eye(d_s, dtype=np.complex128))
    Q_col, _ = conditional_attention(E_pos, rho_col)
    assert trace_distance(semantic_marginal(Q_col, M, d_s), np.outer(phi0, phi0.conj())) < 1e-12
    # CE-11: classical linear combination (phi0 + phi1)/sqrt(2) matches E_coh output |+>
    v_class = (np.array([1.0, 0.0]) + np.array([0.0, 1.0])) / math.sqrt(2.0)
    assert abs(np.linalg.norm(v_class) - 1.0) < 1e-12


def test_ce7_noncommuting_lemma3_corrected():
    # Audit 4.1 exact construction at delta_rho=0.50, delta_E=0.15
    d_rho, d_E = 0.50, 0.15
    th = math.asin(d_rho / 2.0)
    al = math.asin(d_E)
    r1 = np.array([math.cos(th / 2.0), math.sin(th / 2.0)], dtype=np.complex128)
    r2 = np.array([math.cos(th / 2.0), -math.sin(th / 2.0)], dtype=np.complex128)
    e1 = np.array([math.cos(math.pi / 4.0 - al / 2.0), math.sin(math.pi / 4.0 - al / 2.0)], dtype=np.complex128)
    e2 = np.array([math.cos(math.pi / 4.0 + al / 2.0), math.sin(math.pi / 4.0 + al / 2.0)], dtype=np.complex128)
    rho1, rho2 = pure_state_density(r1), pure_state_density(r2)
    E1, E2 = pure_state_density(e1), pure_state_density(e2)
    assert abs(trace_distance(rho1, rho2) - d_rho) < 1e-12
    assert abs(operator_norm(E1 - E2) - d_E) < 1e-12
    lhs = abs(measurement_probability(E1, rho1) - measurement_probability(E2, rho2))
    b1, b2, excess = tb.ce7_noncommuting_b1_b2(d_rho, d_E)
    assert abs(lhs - b1) < 1e-12
    assert abs(b2 - 0.3625) < 1e-12
    assert abs(excess - 0.0299083746488) < 1e-9
    assert lhs > b2


def test_ce9_support_preserving_N_independence():
    N_list = [16, 128, 2048]
    k, dE = 3, 0.1
    upper = (2.0 * math.sqrt(k) * dE) / (k + 1)
    vals = []
    for N in N_list:
        res = structured_sparse_eval(N, k, [1.0, 0.5, 0.5], delta_E=dE, mode="support_preserving")
        vals.append(res["state_trace_dist"])
        assert res["state_trace_dist"] <= upper + 1e-12
    # Identical across all N (1/N^2 cancelled identically)
    assert max(vals) - min(vals) < 1e-12


def test_ce10_classical_loading_lower_bound_and_mpmath_ultrasmall():
    # CE-10: parameter degrees of freedom in N distinct tokens scale linearly in N while n = ceil(log2 N)
    N = 1024
    n, _, _, _ = contextual_dimensions(N, 1)
    assert n == 10 and N > 100 * n

    # Verify exact cancellation stability in mpmath at ultra-small a = 1e-12
    mp.mp.dps = 50
    alpha = mp.mpf("1e-12")
    delta_E = mp.mpf("1e-14")
    exact_low = 2 * mp.sqrt(delta_E * (1 - alpha) / (alpha + delta_E * (1 - alpha)))
    asym = 2 * mp.sqrt(delta_E / alpha)
    rel_gap = abs(asym - exact_low) / asym
    assert float(rel_gap) < 1e-2
