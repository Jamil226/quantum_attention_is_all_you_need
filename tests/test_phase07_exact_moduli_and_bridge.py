"""Phase VII automated verification tests: exact projective modulus, general-effect witnesses, boundaries, and Proposition 4.6 bridge."""

from __future__ import annotations

import math

import mpmath as mp
import numpy as np
import pytest

from src import (
    active_subspace_isometry,
    conditional_attention,
    contextual_pure_state,
    fourier_positional_basis,
    general_sym_c4_witness,
    halmos_projective_extremizer,
    induced_positional_distribution,
    measurement_probability,
    operator_norm,
    positional_projector,
    pure_state_density,
    random_density_matrix,
    random_projector,
    random_unitary_conjugation_projector,
    scalar_diagonal_effect,
    semantic_marginal,
    theorem_bounds as tb,
    total_variation_distance,
    trace_distance,
    validate_effect,
)


def _assert_projector(P: np.ndarray, tol: float = 1e-11) -> None:
    validate_effect(P)
    assert np.linalg.norm(P @ P - P, ord=2) <= tol


def test_halmos_exact_projective_modulus_grid_and_saturation(inequality_recorder) -> None:
    """Verify Theorem 5.9(3) exact equality across alpha <= 1/2 (cap 2) and alpha > 1/2 (gentle cap)."""
    alphas = [1e-4, 0.05, 0.25, 0.499, 0.5, 0.501, 0.75, 0.95, 1.0]
    deltas = [0.0, 1e-4, 0.1, 0.4, 0.7, 0.9, 1.0]
    max_dev = 0.0
    for alpha in alphas:
        for dE in deltas:
            P, Pt, rho = halmos_projective_extremizer(alpha, dE)
            _assert_projector(P)
            _assert_projector(Pt)
            a1 = measurement_probability(P, rho)
            a2 = measurement_probability(Pt, rho)
            assert a1 >= alpha - 1e-12
            assert a2 >= alpha - 1e-12
            assert operator_norm(P - Pt) <= dE + 1e-12
            # Exact projective sqrt_E = P matches theory to ~1e-14; generic eigendecomposition has O(sqrt(eps)) nullspace jitter
            Q1_exact, _ = conditional_attention(P, rho, sqrt_E=P)
            Q2_exact, _ = conditional_attention(Pt, rho, sqrt_E=Pt)
            obs = trace_distance(Q1_exact, Q2_exact)
            exact = tb.modulus_projective_exact(alpha, dE)
            dev = abs(obs - exact)
            max_dev = max(max_dev, dev)
            assert dev <= 1e-13, f"alpha={alpha}, dE={dE}: obs={obs}, exact={exact}"
            Q1_gen, _ = conditional_attention(P, rho)
            Q2_gen, _ = conditional_attention(Pt, rho)
            assert abs(trace_distance(Q1_gen, Q2_gen) - exact) <= 1e-7

    # Verify both saturation caps explicitly
    assert abs(tb.modulus_projective_exact(0.25, 0.8) - 2.0) <= 1e-12
    assert abs(tb.modulus_projective_exact(0.5, 1.0) - 2.0) <= 1e-12
    assert abs(tb.modulus_projective_exact(0.75, 0.95) - 4.0 * math.sqrt(0.75 * 0.25)) <= 1e-12
    assert tb.modulus_projective_exact(1.0, 0.5) == 0.0
    inequality_recorder("thm5_9_3_halmos_max_dev", max_dev, 1e-11, 1e-12, max_dev <= 1e-11)


def test_projective_modulus_50digit_boundary_and_continuity(inequality_recorder) -> None:
    """Check 50-digit mpmath continuity across alpha = 1/2 and alpha -> 0+ asymptotics."""
    mp.mp.dps = 50

    def mp_proj_exact(al: mp.mpf, dE: mp.mpf) -> mp.mpf:
        d_crit = mp.sqrt(2 * al) if al <= mp.mpf("0.5") else 2 * mp.sqrt(al * (1 - al))
        d_eff = min(dE, d_crit)
        return (2 * d_eff / mp.sqrt(al)) * mp.sqrt(1 - (d_eff ** 2) / (4 * al))

    dE_test = mp.mpf("0.7")
    v_left = mp_proj_exact(mp.mpf("0.5") - mp.mpf("1e-20"), dE_test)
    v_mid = mp_proj_exact(mp.mpf("0.5"), dE_test)
    v_right = mp_proj_exact(mp.mpf("0.5") + mp.mpf("1e-20"), dE_test)
    cont_jump = float(max(abs(v_left - v_mid), abs(v_right - v_mid)))
    assert cont_jump <= 1e-18

    # High-precision alpha -> 0+ check below double precision floor
    al_tiny = mp.mpf("1e-16")
    dE_tiny = mp.mpf("1e-10")
    val_tiny = mp_proj_exact(al_tiny, dE_tiny)
    asympt = 2 * dE_tiny / mp.sqrt(al_tiny)
    ratio = float(val_tiny / asympt)
    assert abs(ratio - 1.0) <= 1e-4
    inequality_recorder("thm5_9_3_mpmath_cont_jump", cont_jump, 1e-18, 1e-20, cont_jump <= 1e-18)


def test_general_effect_strengthened_bounds_and_sym_c4(inequality_recorder) -> None:
    """Verify Theorem 5.9(2): max{w_sing, w_sym} <= cos_ub <= 2*sqrt(delta_E/alpha) and C^4 witness."""
    max_gap = 0.0
    max_sym_dev = 0.0
    for alpha in [1e-3, 0.05, 0.25, 0.5, 0.8, 1.0]:
        for dE in [0.0, 1e-4, 0.05, 0.2, 0.5, 1.0]:
            w_sing, up_raw = tb.modulus_general_effect_bounds(alpha, dE)
            w_sym = tb.modulus_general_sym_c4_witness(alpha, dE)
            cos_ub = tb.modulus_general_cosine_ub(alpha, dE)
            assert cos_ub <= up_raw + 1e-12
            assert max(w_sing, w_sym) <= cos_ub + 1e-12
            max_gap = max(max_gap, max(w_sing, w_sym) - cos_ub)
            if alpha >= 0.5 * dE:
                E, Et, rho = general_sym_c4_witness(alpha, dE)
                assert operator_norm(E - Et) <= dE + 1e-12
                Q1, _ = conditional_attention(E, rho)
                Q2, _ = conditional_attention(Et, rho)
                obs = trace_distance(Q1, Q2)
                dev = abs(obs - w_sym)
                max_sym_dev = max(max_sym_dev, dev)
                assert dev <= 1e-11
    inequality_recorder("thm5_9_2_sym_c4_dev", max_sym_dev, 1e-11, 1e-12, max_sym_dev <= 1e-11)
    assert max_gap <= 1e-12


def test_joint_projective_bound_and_rank_deficient_edges(inequality_recorder) -> None:
    """Verify Theorem 5.8(2) joint projective bound and rank-deficient reducing-subspace boundary."""
    rng = np.random.default_rng(7007)
    max_viol = -1.0
    for _ in range(120):
        P = random_projector(4, int(rng.integers(1, 4)), rng)
        dE = float(rng.uniform(0.0, 0.4))
        Pt, act_dE = random_unitary_conjugation_projector(P, dE, rng)
        rho = random_density_matrix(4, rng)
        rho_t = random_density_matrix(4, rng)
        s = float(rng.uniform(0.0, 0.5))
        rho_t = (1.0 - s) * rho + s * rho_t
        a1 = measurement_probability(P, rho)
        a2 = measurement_probability(Pt, rho_t)
        if min(a1, a2) < 1e-4:
            continue
        Q1, _ = conditional_attention(P, rho)
        Q2, _ = conditional_attention(Pt, rho_t)
        obs = trace_distance(Q1, Q2)
        d_rho = trace_distance(rho, rho_t) * 2.0
        ub = tb.joint_projective_bound(d_rho, act_dE, max(a1, a2))
        max_viol = max(max_viol, obs - ub)
        assert obs <= ub + 1e-11

    # Rank-0 and rank-deficient reducing subspace checks
    zero_eff = np.zeros((4, 4), dtype=np.complex128)
    rho0 = random_density_matrix(4, rng)
    with pytest.raises(ValueError, match="undefined"):
        conditional_attention(zero_eff, rho0)

    J = active_subspace_isometry(2, 4, 2)
    PJ = J @ J.conj().T
    E_rankdef = np.zeros((8, 8), dtype=np.complex128)
    # Place non-zero block inside ker(E_N) complement via rank-1 inside ran(J) + rank-1 in ker(PJ)
    u_in = J[:, 0:1]
    E_rankdef += 0.4 * (u_in @ u_in.conj().T)
    assert operator_norm(E_rankdef @ PJ - PJ @ E_rankdef) <= 1e-12
    inequality_recorder("thm5_8_2_joint_proj_max_viol", max_viol, 1e-11, 1e-12, max_viol <= 1e-11)


def test_proposition_4_6_softmax_and_constructive_value_recovery(inequality_recorder) -> None:
    """Verify Proposition 4.6 exact softmax weights and constructive semantic vs joint value reconstruction."""
    rng = np.random.default_rng(7046)
    N, d_k, d_v = 4, 3, 2
    M = 4
    Q_i = rng.normal(size=(d_k,))
    K = rng.normal(size=(N, d_k))
    V = rng.normal(size=(N, d_v))
    logits = (K @ Q_i) / math.sqrt(d_k)
    s_bar = float(np.max(logits))
    weights = np.exp(logits - s_bar)
    classical_probs = weights / np.sum(weights)
    classical_row = classical_probs @ V

    # Case A: Orthonormal semantic vectors (d_S >= N = 4) using purely semantic observables O_r
    U_sem = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))[0]
    sem_vecs_ortho = [U_sem[:, j] for j in range(N)]
    psi_X_ortho = contextual_pure_state(N, sem_vecs_ortho, M=M)
    rho_X_ortho = pure_state_density(psi_X_ortho)
    E_soft_A = scalar_diagonal_effect(weights.tolist(), M, 4)

    Q_out_A, a_A = conditional_attention(E_soft_A, rho_X_ortho)
    assert abs(a_A - float(np.mean(weights))) <= 1e-12
    p_A = induced_positional_distribution(Q_out_A, M, 4)
    tv_err = total_variation_distance(p_A[:N], classical_probs)
    assert tv_err <= 1e-12
    sigma_A = semantic_marginal(Q_out_A, M, 4)
    row_A = np.zeros(d_v)
    for r in range(d_v):
        O_r = sum(V[j, r] * np.outer(sem_vecs_ortho[j], sem_vecs_ortho[j].conj()) for j in range(N))
        row_A[r] = float(np.real(np.trace(O_r @ sigma_A)))
    sem_err = float(np.max(np.abs(row_A - classical_row)))
    assert sem_err <= 1e-12

    # Case B: Colliding tokens on d_S = 1 using joint observable O_tilde_r = sum_j Pi_j tensor V_{jr} I_S
    sem_vecs_colliding = [np.array([1.0 + 0j]) for _ in range(N)]
    psi_X_B = contextual_pure_state(N, sem_vecs_colliding, M=M)
    rho_X_B = pure_state_density(psi_X_B)
    E_soft_B = scalar_diagonal_effect(weights.tolist(), M, 1)
    Q_out_B, _ = conditional_attention(E_soft_B, rho_X_B)
    U_qft = fourier_positional_basis(M)
    row_B = np.zeros(d_v)
    for r in range(d_v):
        O_tilde_r = sum(V[j, r] * np.outer(U_qft[:, j], U_qft[:, j].conj()) for j in range(N))
        row_B[r] = float(np.real(np.trace(O_tilde_r @ Q_out_B)))
    joint_err = float(np.max(np.abs(row_B - classical_row)))
    assert joint_err <= 1e-12
    inequality_recorder("prop4_6_value_recovery_err", max(sem_err, joint_err, tv_err), 1e-12, 1e-13, max(sem_err, joint_err, tv_err) <= 1e-12)
