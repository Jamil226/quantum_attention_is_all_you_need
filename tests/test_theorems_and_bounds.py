"""Randomized property and analytical tests for all Phase III/IV theorems and lemmas."""

from __future__ import annotations

import math

import numpy as np

from src import (
    apply_iid_single_qubit_channel,
    block_diagonal_effect,
    conditional_attention,
    contextual_dimensions,
    contextual_pure_state,
    fourier_extension_isometry,
    global_depolarizing_channel,
    induced_positional_distribution,
    matrix_sqrt_psd,
    measurement_probability,
    operator_norm,
    operator_schmidt_rank,
    pure_state_density,
    random_density_matrix,
    random_effect,
    random_projector,
    random_unitary_conjugation_projector,
    semantic_marginal,
    semantic_state_from_angle,
    single_qubit_amplitude_damping_kraus,
    single_qubit_phase_damping_kraus,
    sparse_support_projector,
    symmetric_swap_projector,
    theorem_bounds as tb,
    total_variation_distance,
    trace_distance,
    trace_norm,
)


def test_lemma2_and_lemma3_randomized(inequality_recorder):
    rng = np.random.default_rng(11)
    tol = 1e-11
    max_v2 = -1.0
    max_v3 = -1.0
    worst2 = (0.0, 0.0)
    worst3 = (0.0, 0.0)

    for d in [2, 4, 6]:
        for _ in range(80):
            rho = random_density_matrix(d, rng)
            rho_t = random_density_matrix(d, rng)
            E = random_effect(d, rng)
            E_t = random_effect(d, rng)
            a = measurement_probability(E, rho)
            a_t = measurement_probability(E_t, rho_t)
            dr = trace_distance(rho, rho_t)
            dE = operator_norm(E - E_t)

            rhs3 = tb.lemma3_prob_perturbation_bound(dr, dE)
            lhs3 = abs(a - a_t)
            if lhs3 - rhs3 > max_v3:
                max_v3 = lhs3 - rhs3
                worst3 = (lhs3, rhs3)
            assert lhs3 <= rhs3 + tol

            if a > 1e-8 and a_t > 1e-8:
                A = matrix_sqrt_psd(E) @ rho @ matrix_sqrt_psd(E)
                B = matrix_sqrt_psd(E_t) @ rho_t @ matrix_sqrt_psd(E_t)
                lhs2 = trace_distance(A / a, B / a_t)
                rhs2 = tb.lemma2_normalization_bound(trace_norm(A - B), abs(a - a_t), max(a, a_t))
                if lhs2 - rhs2 > max_v2:
                    max_v2 = lhs2 - rhs2
                    worst2 = (lhs2, rhs2)
                assert lhs2 <= rhs2 + tol

    inequality_recorder("Lemma 2 (Normalization)", worst2[0], worst2[1], tol, True)
    inequality_recorder("Lemma 3 (Measurement prob.)", worst3[0], worst3[1], tol, True)


def test_theorem1_six_classes_and_purified_projective(inequality_recorder):
    rng = np.random.default_rng(22)
    tol = 1e-11
    max_gen_v, max_proj_joint_v, max_proj_fixed_v = -1.0, -1.0, -1.0
    max_floor_v, max_mk_v, max_tv_v = -1.0, -1.0, -1.0
    pairs = {}

    for M, d_s in [(2, 2), (4, 2)]:
        dim = M * d_s
        for _ in range(60):
            rho = random_density_matrix(dim, rng)
            rho_t = random_density_matrix(dim, rng)
            dr = trace_distance(rho, rho_t)

            # 1. General
            E = random_effect(dim, rng)
            Et = random_effect(dim, rng)
            dE = operator_norm(E - Et)
            Q, a = conditional_attention(E, rho)
            Qt, at = conditional_attention(Et, rho_t)
            lhs = trace_distance(Q, Qt)
            rhs = tb.thm1_general_stability_bound(dr, dE, max(a, at))
            assert lhs <= rhs + tol
            if lhs - rhs > max_gen_v:
                max_gen_v = lhs - rhs
                pairs["thm1_gen"] = (lhs, rhs)

            # Fixed-rho purified general
            Qt_f, at_f = conditional_attention(Et, rho)
            lhs_f = trace_distance(Q, Qt_f)
            rhs_f = tb.thm1_general_stability_bound(0.0, dE, max(a, at_f), fixed_state_purified=True)
            assert lhs_f <= rhs_f + tol

            # 2. Projective (joint & fixed)
            P = random_projector(dim, rank=max(1, dim // 2), rng=rng)
            Pt, actual_dE = random_unitary_conjugation_projector(P, rng.uniform(0.01, 0.3), rng)
            ap = measurement_probability(P, rho)
            apt = measurement_probability(Pt, rho_t)
            apt_f = measurement_probability(Pt, rho)
            if ap > 1e-8 and apt > 1e-8:
                Qp, _ = conditional_attention(P, rho)
                Qpt, _ = conditional_attention(Pt, rho_t)
                lhs_pj = trace_distance(Qp, Qpt)
                rhs_pj = tb.thm1_projective_stability_bound(dr, actual_dE, max(ap, apt))
                assert lhs_pj <= rhs_pj + tol
                if lhs_pj - rhs_pj > max_proj_joint_v:
                    max_proj_joint_v = lhs_pj - rhs_pj
                    pairs["thm1_proj_joint"] = (lhs_pj, rhs_pj)
            if ap > 1e-8 and apt_f > 1e-8:
                Qp, _ = conditional_attention(P, rho)
                Qpt_f, _ = conditional_attention(Pt, rho)
                lhs_pf = trace_distance(Qp, Qpt_f)
                rhs_pf = tb.thm1_projective_stability_bound(0.0, actual_dE, max(ap, apt_f), fixed_state_purified=True)
                assert lhs_pf <= rhs_pf + tol
                if lhs_pf - rhs_pf > max_proj_fixed_v:
                    max_proj_fixed_v = lhs_pf - rhs_pf
                    pairs["thm1_proj_fixed"] = (lhs_pf, rhs_pf)

            # 3. Spectrally floored
            Ef = random_effect(dim, rng, eig_floor=0.2, eig_ceil=0.9)
            Eft = random_effect(dim, rng, eig_floor=0.25, eig_ceil=0.95)
            Qf, af = conditional_attention(Ef, rho)
            Qft, aft = conditional_attention(Eft, rho_t)
            lhs_fl = trace_distance(Qf, Qft)
            rhs_fl = tb.thm1_floored_stability_bound(dr, operator_norm(Ef - Eft), max(af, aft), 0.2, 0.25)
            assert lhs_fl <= rhs_fl + tol
            if lhs_fl - rhs_fl > max_floor_v:
                max_floor_v = lhs_fl - rhs_fl
                pairs["thm1_floor"] = (lhs_fl, rhs_fl)

            # 4. Matching kernels (on rank dim//2 common subspace)
            U_k, _ = np.linalg.qr(rng.normal(size=(dim, dim)) + 1.0j * rng.normal(size=(dim, dim)))
            r_sub = dim // 2
            B1 = random_effect(r_sub, rng, eig_floor=0.3, eig_ceil=0.95)
            B2 = random_effect(r_sub, rng, eig_floor=0.3, eig_ceil=0.95)
            Em = U_k[:, :r_sub] @ B1 @ U_k[:, :r_sub].conj().T
            Emt = U_k[:, :r_sub] @ B2 @ U_k[:, :r_sub].conj().T
            am = measurement_probability(Em, rho)
            amt = measurement_probability(Emt, rho_t)
            if am > 1e-8 and amt > 1e-8:
                Qm, _ = conditional_attention(Em, rho)
                Qmt, _ = conditional_attention(Emt, rho_t)
                lhs_mk = trace_distance(Qm, Qmt)
                rhs_mk = tb.thm1_matching_kernel_bound(dr, operator_norm(Em - Emt), max(am, amt), 0.3)
                assert lhs_mk <= rhs_mk + tol
                if lhs_mk - rhs_mk > max_mk_v:
                    max_mk_v = lhs_mk - rhs_mk
                    pairs["thm1_mk"] = (lhs_mk, rhs_mk)

            # 5 & 6. Block-diagonal TV and coherent output contractivity
            Ed1 = block_diagonal_effect([random_effect(d_s, rng) for _ in range(M)], M)
            Ed2 = block_diagonal_effect([random_effect(d_s, rng) for _ in range(M)], M)
            Qd1, ad1 = conditional_attention(Ed1, rho)
            Qd2, ad2 = conditional_attention(Ed2, rho_t)
            p1 = induced_positional_distribution(Qd1, M, d_s)
            p2 = induced_positional_distribution(Qd2, M, d_s)
            dtv = total_variation_distance(p1, p2)
            rhs_tv = tb.thm1_block_diagonal_tv_bound(dr, operator_norm(Ed1 - Ed2), max(ad1, ad2))
            assert dtv <= rhs_tv + tol
            assert dtv <= 0.5 * trace_distance(Qd1, Qd2) + tol
            sig1 = semantic_marginal(Qd1, M, d_s)
            sig2 = semantic_marginal(Qd2, M, d_s)
            assert trace_distance(sig1, sig2) <= trace_distance(Qd1, Qd2) + tol
            if dtv - rhs_tv > max_tv_v:
                max_tv_v = dtv - rhs_tv
                pairs["thm1_tv"] = (dtv, rhs_tv)

    for key, label in [
        ("thm1_gen", "Thm 1(1) General"),
        ("thm1_proj_joint", "Thm 1(2) Projective joint"),
        ("thm1_proj_fixed", "Thm 1(2) Projective fixed-rho (const 2)"),
        ("thm1_floor", "Thm 1(3) Floored"),
        ("thm1_mk", "Thm 1(4) Matching kernel"),
        ("thm1_tv", "Thm 1(5) Block-diag TV"),
    ]:
        inequality_recorder(label, pairs[key][0], pairs[key][1], tol, True)


def test_theorem2_sparse_and_modulus_witnesses(inequality_recorder):
    # Exact sparse probability equality at E = P_S and exact modulus equality on C^3
    N, k, d_s = 8, 2, 2
    sems = [semantic_state_from_angle(0.2 * j, 0.3 * j, d_s) for j in range(N)]
    psi_X = contextual_pure_state(N, sems)
    rho_X = pure_state_density(psi_X)
    P_S = sparse_support_projector([0, 3], N, d_s)
    a_ps = measurement_probability(P_S, rho_X)
    assert abs(a_ps - k / N) < 1e-12

    # State modulus exact equality witness on C^3
    E3 = np.diag([1.0, 1.0, 0.0]).astype(np.complex128)
    for alpha in [0.1, 0.01, 0.001]:
        rho = np.diag([alpha, 0.0, 1.0 - alpha]).astype(np.complex128)
        for delta_rho in [0.5 * alpha, alpha, 2.0 * alpha, 3.0 * alpha]:
            if delta_rho > 2.0:
                continue
            if delta_rho <= 2.0 * alpha:
                rho_t = np.diag([alpha - 0.5 * delta_rho, 0.5 * delta_rho, 1.0 - alpha]).astype(np.complex128)
            else:
                rho_t = np.diag([0.0, alpha, 1.0 - alpha]).astype(np.complex128)
            Q1, _ = conditional_attention(E3, rho)
            Q2, _ = conditional_attention(E3, rho_t)
            obs = trace_distance(Q1, Q2)
            exact = tb.modulus_state_exact(alpha, delta_rho)
            assert abs(obs - exact) < 1e-12
    inequality_recorder("Thm (Modulus State exact)", obs, exact, 1e-12, True)


def test_theorem3_context_extension_consistency_and_dynamic():
    N, N_prime, d_s = 3, 6, 2
    _, M, _, _ = contextual_dimensions(N, 1)
    _, Mp, _, _ = contextual_dimensions(N_prime, 1)
    J = fourier_extension_isometry(N, N_prime, d_s)  # (Mp*d_s) x (M*d_s)
    # Note P_J is built cleanly on active subspace H_{C,N}^{act} -> H_{C,N'}^{act}
    # Construct causal block-diagonal E_{N'} that commutes with P_J and restricts to E_N
    sems = [semantic_state_from_angle(0.4 * j, 0.1 * j, d_s) for j in range(N_prime)]
    psi_X = contextual_pure_state(N, sems[:N], M=M)
    psi_Xp = contextual_pure_state(N_prime, sems, M=Mp)
    rho_X = pure_state_density(psi_X)
    rho_Xp = pure_state_density(psi_Xp)

    rng = np.random.default_rng(404)
    blocks_N = [random_effect(d_s, rng) for _ in range(N)] + [np.zeros((d_s, d_s), dtype=np.complex128) for _ in range(M - N)]
    blocks_ext = [random_effect(d_s, rng) for _ in range(N_prime - N)] + [np.zeros((d_s, d_s), dtype=np.complex128) for _ in range(Mp - N_prime)]
    E_N = block_diagonal_effect(blocks_N, M)
    E_Np = block_diagonal_effect(blocks_N[:N] + blocks_ext, Mp)

    # Static isometric consistency
    rho_emb = J @ rho_X @ J.conj().T
    Q_N, a_N = conditional_attention(E_N, rho_X)
    Q_emb, a_emb = conditional_attention(E_Np, rho_emb)
    assert abs(a_N - a_emb) < 1e-12
    assert trace_distance(Q_emb, J @ Q_N @ J.conj().T) < 1e-11

    # Dynamic token appending formula verification
    psi_ext = contextual_pure_state(N_prime, [np.zeros(d_s) if j < N else sems[j] for j in range(N_prime)], M=Mp) if False else None
    # Build orthogonal extension vector |Psi_ext> in positions N..N'-1
    from src import fourier_positional_vector

    vec_ext = np.zeros(Mp * d_s, dtype=np.complex128)
    for j in range(N, N_prime):
        vec_ext += np.kron(fourier_positional_vector(j, Mp), sems[j]) / math.sqrt(N_prime - N)
    a_ext = measurement_probability(E_Np, pure_state_density(vec_ext))

    Q_dyn, _ = conditional_attention(E_Np, rho_Xp)
    obs_dyn = trace_distance(Q_dyn, J @ Q_N @ J.conj().T)
    pred_dyn = tb.dynamic_extension_exact_deviation(N, N_prime, a_N, a_ext)
    assert abs(obs_dyn - pred_dyn) < 1e-11

    # Causal mask (blocks j >= N are 0) gives exact zero dynamic distortion and N/N' dilution.
    # Note: in float64, generic eigh on singular E_causal leaves O(eps_mach) ~ 1e-16 zero-eigenvalue noise
    # whose square root is O(1e-8); blockwise exact sqrt eliminates this to < 1e-12.
    E_causal = block_diagonal_effect(blocks_N[:N] + [np.zeros((d_s, d_s), dtype=np.complex128) for _ in range(Mp - N)], Mp)
    Q_causal, a_causal = conditional_attention(E_causal, rho_Xp)
    assert abs(a_causal - (N / N_prime) * a_N) < 1e-12
    assert trace_distance(Q_causal, J @ Q_N @ J.conj().T) < 1e-7
    sqrt_E_causal_exact = block_diagonal_effect(
        [matrix_sqrt_psd(b) for b in blocks_N[:N]] + [np.zeros((d_s, d_s), dtype=np.complex128) for _ in range(Mp - N)],
        Mp,
    )
    Q_causal_exact, _ = conditional_attention(E_causal, rho_Xp, sqrt_E=sqrt_E_causal_exact)
    assert trace_distance(Q_causal_exact, J @ Q_N @ J.conj().T) < 1e-12


def test_theorem4_coherent_phase_sensitivity_and_schmidt_rank():
    # Verify phase invariance for arbitrary E_diag vs trace distance 2 for E_coh
    M, d_s = 2, 2
    rng = np.random.default_rng(505)
    phi0 = np.array([1.0, 0.0], dtype=np.complex128)
    phi1_0 = np.array([0.0, 1.0], dtype=np.complex128)
    phi1_pi = -phi1_0
    rho0 = pure_state_density(contextual_pure_state(2, [phi0, phi1_0], M=M))
    rho1 = pure_state_density(contextual_pure_state(2, [phi0, phi1_pi], M=M))

    E_diag = block_diagonal_effect([random_effect(d_s, rng, eig_floor=0.2) for _ in range(M)], M)
    osr_d, _ = operator_schmidt_rank(E_diag, (M, d_s))
    assert osr_d <= min(M, d_s ** 2)
    Q_d0, _ = conditional_attention(E_diag, rho0)
    Q_d1, _ = conditional_attention(E_diag, rho1)
    assert trace_distance(semantic_marginal(Q_d0, M, d_s), semantic_marginal(Q_d1, M, d_s)) < 1e-12

    from src import fourier_positional_vector

    p_plus = (fourier_positional_vector(0, 2) + fourier_positional_vector(1, 2)) / math.sqrt(2.0)
    E_coh = np.kron(np.outer(p_plus, p_plus.conj()), np.eye(d_s, dtype=np.complex128))
    Q_c0, _ = conditional_attention(E_coh, rho0)
    Q_c1, _ = conditional_attention(E_coh, rho1)
    assert abs(trace_distance(semantic_marginal(Q_c0, M, d_s), semantic_marginal(Q_c1, M, d_s)) - 2.0) < 1e-12


def test_corollary1_channels(inequality_recorder):
    rng = np.random.default_rng(606)
    tol = 1e-11
    n, M, d_s, D = contextual_dimensions(4, 1)  # L = 3 qubits
    rho = pure_state_density(contextual_pure_state(4, [semantic_state_from_angle(0.2 * j, 0.0, d_s) for j in range(4)], M=M))
    E = random_effect(D, rng, eig_floor=0.25)

    Q_id, a_id = conditional_attention(E, rho)
    for name, fn, param in [
        ("depolarizing", lambda r: global_depolarizing_channel(r, 0.08), 0.08),
        ("phase_damping", lambda r: apply_iid_single_qubit_channel(r, single_qubit_phase_damping_kraus(0.03), 3), 0.03),
        ("amplitude_damping", lambda r: apply_iid_single_qubit_channel(r, single_qubit_amplitude_damping_kraus(0.03), 3), 0.03),
    ]:
        rho_n = fn(rho)
        Q_n, a_n = conditional_attention(E, rho_n)
        lhs = trace_distance(Q_id, Q_n)
        _, rhs = tb.channel_distortion_bound(name, param, max(a_id, a_n), 4, 1)
        assert lhs <= rhs + tol
        inequality_recorder(f"Cor 1 ({name})", lhs, rhs, tol, True)
