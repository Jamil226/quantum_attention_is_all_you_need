"""Analytical upper and lower bounds from Phase III/IV Lemmas, Theorems, and Corollaries."""

from __future__ import annotations

import math


def lemma2_normalization_bound(norm_diff: float, tr_diff: float, a_star: float) -> float:
    """Lemma 2: min(2, (||A-B||_1 + |Tr A - Tr B|) / a_*)."""
    return min(2.0, (norm_diff + tr_diff) / a_star)


def lemma3_prob_perturbation_bound(delta_rho: float, delta_E: float) -> float:
    """Lemma 3: min(1, delta_rho/2 + delta_E)."""
    return min(1.0, 0.5 * delta_rho + delta_E)


def ce7_noncommuting_b1_b2(delta_rho: float, delta_E: float) -> tuple[float, float, float]:
    """Audit 4.1 / CE-7: exact b_1 = sin(asin(delta_rho/2)+asin(delta_E)), diagonal b_2, and excess."""
    b1 = math.sin(math.asin(delta_rho / 2.0) + math.asin(delta_E))
    b2 = (delta_rho / 2.0) * (1.0 - delta_E) + delta_E
    return b1, b2, b1 - b2


def thm1_general_stability_bound(
    delta_rho: float,
    delta_E: float,
    a_star: float,
    fixed_state_purified: bool = False,
) -> float:
    """Theorem 1(1): joint stability bound (or sharp 2*sqrt(delta_E/a_*) when delta_rho=0)."""
    if delta_rho == 0.0 and fixed_state_purified:
        return min(2.0, 2.0 * math.sqrt(delta_E / a_star))
    x = delta_E / a_star
    val = delta_rho / a_star + (1.0 + math.sqrt(1.0 + x)) * math.sqrt(x) + x
    return min(2.0, val)


def thm1_projective_stability_bound(
    delta_rho: float,
    delta_E: float,
    a_star: float,
    fixed_state_purified: bool = False,
) -> float:
    """Theorem 1(2): joint projective bound, or Audit 4.7 fixed-state bound 2*delta_E/sqrt(a_*)."""
    if delta_rho == 0.0 and fixed_state_purified:
        return min(2.0, 2.0 * delta_E / math.sqrt(a_star))
    return min(2.0, delta_rho / a_star + 4.0 * delta_E / math.sqrt(a_star) + 2.0 * (delta_E ** 2) / a_star)


def thm1_floored_stability_bound(
    delta_rho: float,
    delta_E: float,
    a_star: float,
    lambda_min: float,
    lambda_min_tilde: float,
) -> float:
    """Theorem 1(3): spectrally floored upper bound."""
    denom = math.sqrt(lambda_min) + math.sqrt(lambda_min_tilde)
    if denom <= 0.0:
        raise ValueError("Require lambda_min + lambda_min_tilde > 0.")
    x = delta_E / a_star
    val = (delta_rho + delta_E) / a_star + (1.0 + math.sqrt(1.0 + x)) * (delta_E / (denom * math.sqrt(a_star)))
    return min(2.0, val)


def thm1_matching_kernel_bound(
    delta_rho: float,
    delta_E: float,
    a_star: float,
    lambda_plus: float,
) -> float:
    """Theorem 1(4): matching-kernel upper bound."""
    if lambda_plus <= 0.0:
        raise ValueError("Require lambda_plus > 0.")
    x = delta_E / a_star
    val = (
        delta_rho / a_star
        + delta_E / lambda_plus
        + (1.0 + math.sqrt(1.0 + x)) * (delta_E / (2.0 * math.sqrt(a_star * lambda_plus)))
    )
    return min(2.0, val)


def thm1_block_diagonal_tv_bound(delta_rho: float, delta_E: float, a_star: float) -> float:
    """Theorem 1(5): positional TV bound for E in E_diag."""
    return min(1.0, (0.5 * delta_rho + delta_E) / a_star)


def modulus_state_exact(alpha: float, delta_rho: float) -> float:
    """Theorem (Modulus): exact omega_{C_state}(alpha, delta_rho, 0) = min(2, delta_rho / alpha)."""
    return min(2.0, delta_rho / alpha)


def modulus_general_effect_bounds(alpha: float, delta_E: float) -> tuple[float, float]:
    """Modulus Theorem (2): (lower witness, upper bound 2*sqrt(delta_E/alpha))."""
    num = delta_E * (1.0 - alpha)
    low = 2.0 * math.sqrt(num / (alpha + num))
    up = min(2.0, 2.0 * math.sqrt(delta_E / alpha))
    return low, up


def modulus_projective_effect_bounds(alpha: float, delta_E: float) -> tuple[float, float]:
    """Modulus Theorem (3) legacy Phase IV rank-2 witness vs purified linear bound 2*delta_E/sqrt(alpha)."""
    num = (delta_E ** 2) * (1.0 - alpha)
    low = 2.0 * math.sqrt(num / (alpha + num))
    up = min(2.0, 2.0 * delta_E / math.sqrt(alpha))
    return low, up


def modulus_projective_exact(alpha: float, delta_E: float) -> float:
    """Theorem 5.9(3): exact omega_{C_proj}(alpha, 0, delta_E) across (0, 1] x [0, 1]."""
    if not (0.0 < alpha <= 1.0) or not (0.0 <= delta_E <= 1.0):
        raise ValueError(f"Require alpha in (0, 1] and delta_E in [0, 1], got ({alpha}, {delta_E}).")
    d_crit = math.sqrt(2.0 * alpha) if alpha <= 0.5 else 2.0 * math.sqrt(max(0.0, alpha * (1.0 - alpha)))
    d_eff = min(delta_E, d_crit)
    if d_eff == 0.0:
        return 0.0
    rad = max(0.0, 1.0 - (d_eff ** 2) / (4.0 * alpha))
    return (2.0 * d_eff / math.sqrt(alpha)) * math.sqrt(rad)


def modulus_general_cosine_ub(alpha: float, delta_E: float) -> float:
    """Theorem 5.9(2): tightened general-effect upper bound using x_eff = min(delta_E, x_crit)."""
    if not (0.0 < alpha <= 1.0) or not (0.0 <= delta_E <= 1.0):
        raise ValueError(f"Require alpha in (0, 1] and delta_E in [0, 1], got ({alpha}, {delta_E}).")
    x_crit = 2.0 * alpha if alpha <= 0.5 else 4.0 * max(0.0, alpha * (1.0 - alpha))
    x_eff = min(delta_E, x_crit)
    if x_eff == 0.0:
        return 0.0
    rad = max(0.0, 1.0 - x_eff / (4.0 * alpha))
    return (2.0 * math.sqrt(x_eff) / math.sqrt(alpha)) * math.sqrt(rad)


def modulus_general_sym_c4_witness(alpha: float, delta_E: float) -> float:
    """Theorem 5.9(2): symmetric 4D witness w_sym for alpha >= delta_E / 2 (else 0)."""
    if alpha < delta_E / 2.0 or alpha >= 1.0:
        return 0.0
    if delta_E == 0.0:
        return 0.0
    ratio = (alpha - 0.5 * delta_E) / (alpha * (1.0 - 0.5 * delta_E))
    return 2.0 * math.sqrt(max(0.0, 1.0 - ratio ** 2))


def joint_projective_bound(delta_rho: float, delta_E: float, a_star: float) -> float:
    """Theorem 5.8(2): joint projective perturbation bound delta_rho/a_* + 4*delta_E/sqrt(a_*) + 2*delta_E^2/a_*."""
    return thm1_projective_stability_bound(delta_rho, delta_E, a_star, fixed_state_purified=False)


def sparse_leakage_exact_formula(N: int, k: int, a: float, delta_E: float, projective: bool = False) -> float:
    """Theorem II Part IV exact leakage formula 2*sqrt(x*(1-k/N)/(a + x*(1-k/N)))."""
    x = delta_E ** 2 if projective else delta_E
    term = x * (1.0 - k / N)
    return 2.0 * math.sqrt(term / (a + term))


def dynamic_extension_exact_deviation(N: int, N_prime: int, a_N: float, a_ext: float) -> float:
    """Theorem III Part II dynamic token-appending trace distance."""
    denom = N * a_N + (N_prime - N) * a_ext
    if denom <= 0.0:
        raise ValueError("Denominator N*a_N + (N'-N)*a_ext must be positive.")
    return 2.0 * math.sqrt(((N_prime - N) * a_ext) / denom)


def channel_distortion_bound(
    channel: str,
    param: float,
    a_star: float,
    N: int,
    m: int,
) -> tuple[float, float]:
    """
    Corollary 1: return (delta_rho_channel_bound, attention_trace_dist_bound).
    """
    n = max(1, math.ceil(math.log2(N)))
    L = n + m
    D = (1 << n) * (1 << m)
    if channel == "depolarizing":
        delta_rho = 2.0 * param * (1.0 - 1.0 / D)
    elif channel == "phase_damping":
        delta_rho = 2.0 * L * param
    elif channel == "amplitude_damping":
        delta_rho = L * (param + math.sqrt(param ** 2 + (1.0 - math.sqrt(1.0 - param)) ** 2))
    else:
        raise ValueError(f"Unknown channel '{channel}'.")
    return delta_rho, min(2.0, delta_rho / a_star)
