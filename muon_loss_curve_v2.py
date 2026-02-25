#!/usr/bin/env python3
"""Muon loss curve v2 — dynamic v4 scalar tracking.

Instead of precomputing drift/variance coefficients on a geometric grid of
sigma_D^2 values, this version:

1. Solves v4 once at the initial risk level to get fully-converged scalars
   (sigma_z, sigma_t_z, s1t_z) on the contour.
2. At each step of the risk recursion, applies a small number of Newton
   warm-start updates to track the scalars as risk decreases.
3. Computes (mu_coeff, nu_coeff) from the dynamically-updated scalars.
4. Records the max v4 residual at each step and plots it in panel 6.

Usage:
    source /opt/e-py/bin/activate
    python muon-clean/muon_loss_curve_v2.py --phi x --d 50 --B 100 --n-steps 30 --no-sim
    python muon-clean/muon_loss_curve_v2.py --phi x --d 100 --B 200 --n-steps 300 --no-sim
"""

import os
import argparse
import time
import numpy as np
from scipy.special import wofz
from tqdm import tqdm

# JAX_ENABLE_X64 and device count must be set before importing JAX.
os.environ.setdefault('JAX_ENABLE_X64', '1')

# Early scan for --n-devices so we can tell XLA how many CPU devices to expose
# before JAX initialises (argparse runs too late for this).
import sys as _sys
_n_devices_early = os.cpu_count() or 1
for _i, _a in enumerate(_sys.argv):
    if _a == '--n-devices' and _i + 1 < len(_sys.argv):
        _n_devices_early = int(_sys.argv[_i + 1])
    elif _a.startswith('--n-devices='):
        _n_devices_early = int(_a.split('=', 1)[1])
os.environ.setdefault('XLA_FLAGS',
                      f'--xla_force_host_platform_device_count={_n_devices_early}')

_mpl_cfg = os.path.join("/tmp", "mplconfig")
os.makedirs(_mpl_cfg, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", _mpl_cfg)

import jax
jax.config.update("jax_enable_x64", True)
USE_GPU = (jax.default_backend() == 'gpu')
N_DEVICES = jax.device_count()

import jax.numpy as jnp
import jax.random as jrandom
shard_map = jax.shard_map
from jax.sharding import Mesh, PartitionSpec as P
import numpy as _np_dev  # used only for mesh construction

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 14,
    'legend.fontsize': 10,
    'figure.dpi': 150,
})
import matplotlib.pyplot as plt

os.makedirs("Dyson_plots", exist_ok=True)

# Module-level flags (set from CLI before calling precompute)
_CONTOUR_DIAG = False
_CONTOUR_DIAG_PRINTED = False

# ── CLI ──
parser = argparse.ArgumentParser(
    description="Muon loss curve v2: dynamic v4 scalar tracking")
parser.add_argument("--d", type=int, default=100, help="dimension")
parser.add_argument("--B", type=int, default=200, help="batch size")
parser.add_argument("--seed", type=int, default=42, help="random seed")
parser.add_argument("--n-contour", type=int, default=256,
                    help="contour quadrature points")
parser.add_argument("--phi", choices=["x", "ns", "invsqrt"], default="x",
                    help="phi function: x, ns (Newton-Schulz), invsqrt")
parser.add_argument("--ns-iters", type=int, default=5,
                    help="Newton-Schulz iterations (for --phi ns)")
parser.add_argument("--eps", type=float, default=0.01,
                    help="regularization for invsqrt: phi=z/(z+eps)^{3/2}")
parser.add_argument("--eta", type=float, default=0.01,
                    help="contour height (imaginary part) for half-ellipse")
parser.add_argument("--contour-xmin", type=float, default=0.0,
                    help="left endpoint x_min for contour half-ellipse")
parser.add_argument("--contour-xmax", type=float, default=None,
                    help="optional right endpoint x_max override for contour")
parser.add_argument("--sigma-D-sq-init", type=float, default=1.0,
                    help="initial sigma_D^2")
parser.add_argument("--lr", type=float, default=None,
                    help="learning rate (None = auto)")
parser.add_argument("--n-steps", type=int, default=300,
                    help="number of recursion steps")
parser.add_argument("--n-newton-update", type=int, default=3,
                    help="Newton warm-start steps per risk recursion step (v2 only)")
parser.add_argument("--no-vertex", action="store_true",
                    help="deprecated; ignored")
parser.add_argument("--num-runs", type=int, default=20,
                    help="simulation runs to average")
parser.add_argument("--no-sim", action="store_true",
                    help="skip simulation (theory only)")
parser.add_argument("--contour-diag", action="store_true",
                    help="print contour diagnostic info")
parser.add_argument("--ik-n-omega", type=int, default=4001,
                    help="frequency points for Gaussian I_k quadrature")
parser.add_argument("--ik-omega-max", type=float, default=None,
                    help="frequency cutoff for Gaussian I_k quadrature")
parser.add_argument("--time-steps", action="store_true",
                    help="print per-component timing breakdown for the risk recursion")
parser.add_argument("--n-devices", type=int, default=None,
                    help="CPU devices for shard_map parallelism (default: all available)")
args = parser.parse_args()
_CONTOUR_DIAG = args.contour_diag

# ── Parameters ──
d = args.d
B = args.B
seed = args.seed

rng_global = np.random.RandomState(seed)
lam = np.sort(rng_global.uniform(0.5, 2.0, d))[::-1]
mu = lam.copy()  # equal covariance

s_mu = float(np.sum(mu))
s_lam = float(np.sum(lam))
c_inf = s_mu * s_lam / B**2

# ── Newton-Schulz coefficients (quintic, from Muon paper) ──
NS_A, NS_B, NS_C = 3.4445, -4.7750, 2.0315


def zeropower_via_newtonschulz_jax(G, ns_steps, eps=1e-7):
    """JAX port of muon.py's Newton-Schulz zeroth-power function.

    Normalizes G by its Frobenius norm (PyTorch's X.norm() on 2D = Frobenius),
    then applies ns_steps quintic NS iterations.
    Returns orthogonalized matrix with singular values approximately in [0.5, 1.5].
    """
    transposed = G.shape[0] > G.shape[1]
    if transposed:
        G = G.T
    X = G / (jnp.linalg.norm(G) + eps)   # Frobenius norm normalization
    for _ in range(ns_steps):
        A = X @ X.T
        X = NS_A * X + (NS_B * A + NS_C * A @ A) @ X
    if transposed:
        X = X.T
    return X


# ── Fully-tensorized (W × Z) accumulator for the double-contour integral ──
# Each call handles a local chunk of W w-points (all Z z-points, no vmap).
# The computation is expressed as (W, Z, D) tensor ops whose final reduction
# is a single fused einsum "wz,wzi,wzj->ij" — lowered by XLA to a GEMM.
# Closes over module-level mu, lam, B (treated as XLA constants).
def _accumulate_block_local(
    # Per-w arrays, shape (W_local,) on each device:
    w, dw, sigma_w, sigma_t_w, s1t_w, s1_w, nu_w2,
    i2_nuw, i4_nuw, i6_nuw, phi_w,
    # z-side arrays (replicated, shape (Z,) or (Z, D)):
    z_arr, nu_z2, sigma_z, sigma_t_z, s1t_z, s1_z,
    i2_nuz, i4_nuz, i6_nuz,
    omega_star, e_z, weight_z,
    denom_lam_z, denom_in_z,
    gamma_in,
):
    """Fully-tensorized (W_local × Z) block. Returns local (d_out, d_in).
    Call via shard_map so each device handles a W-slice; lax.psum aggregates."""
    lam_j = jnp.asarray(lam)   # (D,) XLA constant
    mu_j  = jnp.asarray(mu)    # (D,) XLA constant

    def _sdiv(num, den):
        return num / jnp.where(jnp.abs(den) < 1e-14, den + 1e-14, den)

    # ── w-only quantities ──────────────────────────────────────────────────
    dw_fac          = 1.0 + lam_j[None, :] * (sigma_w[:, None] * i2_nuw[:, None])  # (W, D)
    sum_l2_over_dw  = jnp.sum(lam_j[None, :]**2 / dw_fac, axis=-1) / B            # (W,)
    bar_delta_avg   = sigma_w * i2_nuw * sum_l2_over_dw                             # (W,)
    bar_upsilon_avg = sigma_w * bar_delta_avg - sigma_w * gamma_in                  # (W,)
    e_w             = 1.0 - s1t_w * sigma_w                                         # (W,)

    # ── (W, Z, D) cross quantities ─────────────────────────────────────────
    # psi_e_nuz: (W, Z, D); psi_e_nuw: (W, D) [no Z dependence]
    psi_e_nuz = (
        -lam_j[None, None, :] * i2_nuw[:, None, None] * i2_nuz[None, :, None]
        + w[:, None, None] * sigma_t_w[:, None, None] * dw_fac[:, None, :] * i4_nuz[None, :, None]
    )
    psi_e_nuw = (
        -lam_j[None, :] * i2_nuw[:, None] ** 2
        + w[:, None] * sigma_t_w[:, None] * dw_fac * i4_nuw[:, None]
    )  # (W, D)

    # psi_c_nuz: (Z, 1) [no W]; psi_c_nuw: (W, Z, 1)
    psi_c_nuz = sigma_z[:, None] * i4_nuz[:, None]                      # (Z, 1)
    psi_c_nuw = sigma_z[None, :, None] * i4_nuw[:, None, None]          # (W, Z, 1)

    # ell1_pref: (W, Z, D)
    ell1_pref = _sdiv(
        sigma_w[:, None, None],
        (nu_z2[None, :, None] - nu_w2[:, None, None]) * dw_fac[:, None, :],
    )
    ell1_e = ell1_pref * (
        nu_z2[None, :, None] * psi_e_nuz
        - nu_w2[:, None, None] * psi_e_nuw[:, None, :]
    )  # (W, Z, D)
    ell1_c = ell1_pref * (
        nu_z2[None, :, None] * psi_c_nuz[None, :, :]
        - nu_w2[:, None, None] * psi_c_nuw
    )  # (W, Z, D)

    phi_e   = i2_nuz[None, :, None] + ell1_e   # (W, Z, D)
    phi_c   = ell1_c                            # (W, Z, D)

    # gamma_e, gamma_c, kappa: (W, Z)
    gamma_e = jnp.sum(lam_j**2 * phi_e / denom_lam_z[None, :, :], axis=-1) / B
    gamma_c = jnp.sum(lam_j**2 * phi_c / denom_lam_z[None, :, :], axis=-1) / B
    kappa   = _sdiv(gamma_e, 1.0 - gamma_c)

    # (W, Z) scalar fields
    d_w_fac     = 1.0 + omega_star[None, :] * sigma_w[:, None] * i2_nuw[:, None]
    bar_delta   = _sdiv(
        s1t_w[:, None] + z_arr[None, :] * sigma_t_z[None, :] * i2_nuw[:, None],
        d_w_fac,
    )
    bar_upsilon = _sdiv(e_z[None, :] - e_w[:, None], d_w_fac)

    wz_st = w[:, None] * z_arr[None, :] * sigma_t_w[:, None] * sigma_t_z[None, :]
    lam_e_nuz = -omega_star[None, :] * bar_delta * i2_nuz[None, :] + wz_st * i4_nuz[None, :]
    lam_e_nuw = -omega_star[None, :] * bar_delta * i2_nuw[:, None] + wz_st * i4_nuw[:, None]
    sz_om_bu  = sigma_z[None, :] * omega_star[None, :] * bar_upsilon
    lam_c_nuz = -sz_om_bu * i4_nuz[None, :]
    lam_c_nuw = -sz_om_bu * i4_nuw[:, None]

    dnu        = nu_z2[None, :] - nu_w2[:, None]                        # (W, Z)
    ell_star_e = _sdiv(nu_z2[None, :] * lam_e_nuz - nu_w2[:, None] * lam_e_nuw, dnu)
    ell_star_c = _sdiv(nu_z2[None, :] * lam_c_nuz - nu_w2[:, None] * lam_c_nuw, dnu)
    l_coef     = ell_star_e + kappa * ell_star_c                        # (W, Z)

    # d_wk: (W, D); d_zk: (Z, D); sigma_wz: (W, Z)
    d_wk     = s1t_w[:, None] * mu_j[None, :] - w[:, None]             # (W, D)
    d_zk     = s1t_z[:, None] * mu_j[None, :] - z_arr[:, None]         # (Z, D)
    sigma_wz = jnp.sum(mu_j**2 / (d_wk[:, None, :] * d_zk[None, :, :]), axis=-1) / B  # (W, Z)

    # e0, c0: (W, Z, D)
    e0 = _sdiv(
        mu_j,
        d_wk[:, None, :] * d_zk[None, :, :]
        * (1.0 - l_coef[:, :, None] * sigma_wz[:, :, None]),
    )
    c0 = kappa[:, :, None] * e0

    # p3: (W, Z, D)
    common = (
        e0 * (nu_w2[:, None, None] * gamma_in)
        - sigma_z[None, :, None] * c0 * bar_upsilon_avg[:, None, None]
    )
    bar_lambda3_nuz = (
        -e0 * bar_delta_avg[:, None, None] * i4_nuz[None, :, None]
        + common * i6_nuz[None, :, None]
    )
    bar_lambda3_nuw = (
        -e0 * bar_delta_avg[:, None, None] * i4_nuw[:, None, None]
        + common * i6_nuw[:, None, None]
    )
    p3 = (
        (gamma_in - sigma_z[None, :] * kappa)[:, :, None] * e0 * i4_nuz[None, :, None]
        + _sdiv(
            nu_z2[None, :, None] * bar_lambda3_nuz - nu_w2[:, None, None] * bar_lambda3_nuw,
            nu_z2[None, :, None] - nu_w2[:, None, None],
        )
    )

    # bracket_i: (W, Z, D_out); pref_j: (W, Z, D_in)
    d_wk_in   = s1_w[:, None] * lam_j[None, :] - w[:, None]            # (W, D_in)
    pref_j    = _sdiv(
        -w[:, None, None] * lam_j[None, None, :],
        B * denom_in_z[None, :, :] * d_wk_in[:, None, :],
    )
    bracket_i = (
        _sdiv(s1t_z, sigma_t_z)[None, :, None] * e0
        + (z_arr[None, :] * sigma_w[:, None])[:, :, None] * p3
    )

    # Reduce to a single GEMM: (D_out, W*Z) @ (W*Z, D_in).
    # Absorb the (W, Z) weight into bracket_i, then flatten W*Z into a batch dim.
    wz_weight     = (phi_w * dw)[:, None] * weight_z[None, :]           # (W, Z)
    bracket_flat  = (bracket_i * wz_weight[:, :, None]).reshape(-1, bracket_i.shape[-1])
    pref_flat     = pref_j.reshape(-1, pref_j.shape[-1])
    local_sum     = bracket_flat.T @ pref_flat                           # (D_out, D_in)

    # All-reduce across the 'w' mesh axis so every device holds the full sum.
    return jax.lax.psum(local_sum, axis_name='w')


# shard_map: split the W dimension across N_DEVICES CPU cores.
# Each device runs _accumulate_block_local on its local W-slice; lax.psum
# inside the function aggregates to the full (d_out, d_in) result.
_mesh = Mesh(_np_dev.array(jax.devices()), ('w',))
_accumulate_block_sharded = jax.jit(
    shard_map(
        _accumulate_block_local,
        mesh=_mesh,
        in_specs=(P('w'),) * 11 + (P(),) * 15,  # w-side sharded; z-side replicated
        out_specs=P(),                            # output replicated (same on all devices)
    )
)


def eval_phi_ns(z, alpha_sq, ns_iters):
    """Evaluate NS phi_k(z) with normalization alpha^2 (complex z)."""
    alpha = np.sqrt(alpha_sq)
    phi = np.full_like(z, 1.0 / alpha, dtype=complex)
    for _ in range(ns_iters):
        mphi2 = z * phi * phi
        phi = phi * (NS_A + NS_B * mphi2 + NS_C * z * mphi2 * phi * phi)
    return phi


def eval_phi_ns_real(x, alpha_sq, ns_iters):
    """Same as eval_phi_ns but for real arguments."""
    alpha = np.sqrt(alpha_sq)
    phi = np.full_like(x, 1.0 / alpha)
    for _ in range(ns_iters):
        mphi2 = x * phi * phi
        phi = phi * (NS_A + NS_B * mphi2 + NS_C * x * mphi2 * phi * phi)
    return phi


# ══════════════════════════════════════════════════════════════
# Updated v4/v5 scalar solver on complex contour
# ══════════════════════════════════════════════════════════════

def erfcx_complex(xi):
    """Complex erfcx via Faddeeva."""
    return wofz(1j * xi)


def solve_v4_complex(z_arr, R_val, n_descent=120, n_newton=6):
    """Solve the v4 fixed-point system at complex contour points.

    Unknowns:
      sigma(z)     = (1/B) Tr(E[R(z)] Sigma_out)
      sigma_t(z)   = (1/B) Tr(E[R_tilde(z)] Sigma_in)
      s1t(z)       = s_tilde_1(z)
    with coupling s1(z) = s1t(z) * sigma(z) / sigma_t(z).
    """
    n_z = len(z_arr)
    re = np.real(z_arr)
    im_target = np.maximum(np.abs(np.imag(z_arr)), 1e-12)

    eta0 = 1e4
    etas = np.logspace(np.log10(eta0), np.log10(np.min(im_target)), n_descent)

    z0 = re + 1j * eta0
    sigma = -np.sum(mu) / (B * z0)
    sigma_t = -np.sum(lam) / (B * z0)
    s1t = np.ones(n_z, dtype=complex)

    for desc_eta in etas:
        z = re + 1j * np.maximum(desc_eta, im_target)
        for _ in range(n_newton):
            c_hat = s1t * sigma / sigma_t

            denom_out = s1t[:, None] * mu[None, :] - z[:, None]
            denom_in = c_hat[:, None] * lam[None, :] - z[:, None]

            rhs1 = np.sum(mu[None, :] / denom_out, axis=1) / B
            rhs2 = np.sum(lam[None, :] / denom_in, axis=1) / B

            xi = 1.0 / (2.0 * np.sqrt(-z * sigma * sigma_t * R_val))
            erfcx_val = erfcx_complex(xi)
            f_val = 1.0 - np.sqrt(np.pi) * xi * erfcx_val

            F1 = sigma - rhs1
            F2 = sigma_t - rhs2
            F3 = s1t * sigma - f_val

            A_out = np.sum(mu[None, :]**2 / denom_out**2, axis=1) / B
            A_in_c = np.sum(lam[None, :]**2 / denom_in**2, axis=1) / B

            fp = -np.sqrt(np.pi) * (1.0 + 2.0 * xi**2) * erfcx_val + 2.0 * xi

            J = np.zeros((n_z, 3, 3), dtype=complex)
            J[:, 0, 0] = 1.0
            J[:, 0, 1] = 0.0
            J[:, 0, 2] = A_out

            J[:, 1, 0] = A_in_c * s1t / sigma_t
            J[:, 1, 1] = 1.0 - A_in_c * c_hat / sigma_t
            J[:, 1, 2] = A_in_c * sigma / sigma_t

            J[:, 2, 0] = s1t + fp * xi / (2.0 * sigma)
            J[:, 2, 1] = fp * xi / (2.0 * sigma_t)
            J[:, 2, 2] = sigma

            F_vec = np.stack([F1, F2, F3], axis=1)[:, :, None]
            delta = np.linalg.solve(J, -F_vec)[:, :, 0]

            sigma += delta[:, 0]
            sigma_t += delta[:, 1]
            s1t += delta[:, 2]

    m = (len(mu) / B - s1t * sigma) / (-z_arr)
    return m, sigma, sigma_t, s1t


def newton_step_v4(sigma, sigma_t, s1t, z_arr, R_val, n_steps=3):
    """Warm-start Newton updates for the v4 fixed-point system at a new R_val.

    Takes already-converged (or nearly-converged) scalars and applies
    n_steps Newton iterations to re-satisfy F1, F2, F3 at the new R_val.
    Same math as the inner loop of solve_v4_complex but without descent.

    Returns: updated (sigma, sigma_t, s1t), each shape (n_contour,) complex.
    """
    for _ in range(n_steps):
        c_hat = s1t * sigma / sigma_t
        denom_out = s1t[:, None] * mu[None, :] - z_arr[:, None]
        denom_in  = c_hat[:, None] * lam[None, :] - z_arr[:, None]
        rhs1 = np.sum(mu[None, :] / denom_out, axis=1) / B
        rhs2 = np.sum(lam[None, :] / denom_in,  axis=1) / B
        xi        = 1.0 / (2.0 * np.sqrt(-z_arr * sigma * sigma_t * R_val))
        erfcx_val = erfcx_complex(xi)
        f_val     = 1.0 - np.sqrt(np.pi) * xi * erfcx_val
        F1 = sigma       - rhs1
        F2 = sigma_t     - rhs2
        F3 = s1t * sigma - f_val
        A_out  = np.sum(mu[None,  :]**2 / denom_out**2, axis=1) / B
        A_in_c = np.sum(lam[None, :]**2 / denom_in**2,  axis=1) / B
        fp = -np.sqrt(np.pi) * (1.0 + 2.0 * xi**2) * erfcx_val + 2.0 * xi
        J = np.zeros((len(z_arr), 3, 3), dtype=complex)
        J[:, 0, 0] = 1.0
        J[:, 0, 2] = A_out
        J[:, 1, 0] = A_in_c * s1t / sigma_t
        J[:, 1, 1] = 1.0 - A_in_c * c_hat / sigma_t
        J[:, 1, 2] = A_in_c * sigma / sigma_t
        J[:, 2, 0] = s1t + fp * xi / (2.0 * sigma)
        J[:, 2, 1] = fp * xi / (2.0 * sigma_t)
        J[:, 2, 2] = sigma
        F_vec = np.stack([F1, F2, F3], axis=1)[:, :, None]
        delta = np.linalg.solve(J, -F_vec)[:, :, 0]
        sigma   += delta[:, 0]
        sigma_t += delta[:, 1]
        s1t     += delta[:, 2]
    return sigma, sigma_t, s1t


def _v4_residual(sigma, sigma_t, s1t, z_arr, R_val):
    """Max(|F1|,|F2|,|F3|) residual for the v4 system."""
    c_hat = s1t * sigma / sigma_t
    denom_out = s1t[:, None] * mu[None, :] - z_arr[:, None]
    denom_in = c_hat[:, None] * lam[None, :] - z_arr[:, None]

    rhs1 = np.sum(mu[None, :] / denom_out, axis=1) / B
    rhs2 = np.sum(lam[None, :] / denom_in, axis=1) / B
    xi = 1.0 / (2.0 * np.sqrt(-z_arr * sigma * sigma_t * R_val))
    f_val = 1.0 - np.sqrt(np.pi) * xi * erfcx_complex(xi)

    F1 = np.abs(sigma - rhs1)
    F2 = np.abs(sigma_t - rhs2)
    F3 = np.abs(s1t * sigma - f_val)
    return np.maximum(np.maximum(F1, F2), F3)


def _safe_div(num, den, eps=1e-14):
    """Elementwise safe complex division."""
    den_safe = np.where(np.abs(den) < eps, den + eps, den)
    return num / den_safe


def gaussian_ik(nu2, k, R_val, n_omega=4001, omega_max=None):
    """
    Gaussian Fourier integral:
      I_k(nu) = (1/2pi) * integral[ xi^k * Dhat(xi) / (1 - nu^2 xi^2) ] dxi,
    with Dhat(xi)=sqrt(pi/R)*exp(-xi^2/(4R)).
    """
    r_safe = max(float(R_val), 1e-12)
    if omega_max is None:
        omega_max = max(10.0, 8.0 * np.sqrt(r_safe))
    xi = np.linspace(-float(omega_max), float(omega_max), int(n_omega))
    hat_d = np.sqrt(np.pi / r_safe) * np.exp(-(xi * xi) / (4.0 * r_safe))
    den = 1.0 - nu2[:, None] * (xi[None, :] * xi[None, :])
    integrand = (xi[None, :] ** int(k)) * hat_d[None, :] / den
    return (1.0 / (2.0 * np.pi)) * np.trapezoid(integrand, xi, axis=1)


# ══════════════════════════════════════════════════════════════
# Contour and phi helpers
# ══════════════════════════════════════════════════════════════

def contour_xmax_from_rho2(rho2_grid, x_max_override=None):
    """Right endpoint used to size the contour from rho2-grid."""
    if x_max_override is not None:
        return float(x_max_override)
    return max(10.0, 3.0 * c_inf * np.max(rho2_grid) + 1.0)


def contour_bounds_from_rho2(rho2_grid, x_min=0.0, x_max_override=None):
    """Effective contour bounds after sanity check."""
    x_max = contour_xmax_from_rho2(rho2_grid, x_max_override=x_max_override)
    x_min_eff = float(x_min)
    if x_min_eff >= x_max:
        x_min_eff = x_max - 1e-6
    return x_min_eff, x_max


def build_contour(rho2_grid, n_contour, eta_val, x_min=0.0, x_max_override=None):
    """Build half-ellipse contour enclosing the support for M."""
    x_min_eff, x_max = contour_bounds_from_rho2(
        rho2_grid, x_min=x_min, x_max_override=x_max_override)
    center = (x_min_eff + x_max) / 2.0
    a = (x_max - x_min_eff) / 2.0
    b_height = eta_val

    theta = (np.arange(n_contour) + 0.5) * np.pi / n_contour
    z_vals = center + a * np.cos(theta) + 1j * b_height * np.sin(theta)
    dz = (-a * np.sin(theta) + 1j * b_height * np.cos(theta)) * (np.pi / n_contour)
    return z_vals, dz


def eval_phi_z(z_vals, rho2_grid, phi_name, eps, ns_iters):
    """Evaluate phi(z) for each grid point. Returns (n_grid, n_contour)."""
    n_batch = len(rho2_grid)
    n_contour = len(z_vals)
    gamma = d / B

    if phi_name == "x":
        return np.broadcast_to(z_vals[None, :], (n_batch, n_contour)).copy()
    elif phi_name == "invsqrt":
        return np.broadcast_to(
            (z_vals / (z_vals + eps) ** 1.5)[None, :],
            (n_batch, n_contour)).copy()
    elif phi_name == "ns":
        # Frobenius scale: E[||G||_F^2] = (s_mu * s_lam / B) * rho2 = c_inf * B * rho2
        alpha_sq_batch = (s_mu * s_lam / B) * np.maximum(rho2_grid, 1e-14)
        reg = z_vals / (z_vals + eps)
        phi_z = np.empty((n_batch, n_contour), dtype=complex)
        for i in range(n_batch):
            phi_z[i] = eval_phi_ns(z_vals, alpha_sq_batch[i], ns_iters) * reg
        return phi_z


# ══════════════════════════════════════════════════════════════
# Per-risk-level coefficient computation from pre-solved scalars
# ══════════════════════════════════════════════════════════════

def compute_single_coefficients(
    sigma_z, sigma_t_z, s1t_z,
    z_vals, dz_vals, w_vals, dw_vals,
    phi_z_g, phi_w_g,
    R_eff,
    ik_n_omega=4001, ik_omega_max=None,
    timers=None,
):
    """Compute (mu_coeff, nu_coeff) for one risk level from pre-solved v4 scalars.

    Extracted from the g-loop body of compute_all_scalars. Takes already-solved
    scalars (sigma_z, sigma_t_z, s1t_z) and the contour, and returns the
    drift and variance coefficients for that risk level.

    timers: if a dict is passed, elapsed seconds are accumulated under keys
            'drift', 'gaussian_ik', 'accumulate_w_block'.

    Returns: mu_coeff_g (d_out, d_in), nu_coeff_g (d_out, d_in),
             contour_ratio_g (scalar).
    """
    d_out = len(mu)
    d_in = len(lam)
    n_contour = len(z_vals)

    s1_z = s1t_z * sigma_z / sigma_t_z

    # c_hatR(z) closure from Step 5.
    u = z_vals * sigma_z * sigma_t_z
    xi = 1.0 / (2.0 * np.sqrt(-R_eff * u))
    a1 = np.sqrt(np.pi) * xi * erfcx_complex(xi)
    c_hatr = 1.0 + xi**2 - 0.5 * (3.0 + 2.0 * xi**2) * a1
    drift_pref = z_vals * (3.0 * s1t_z * sigma_z - 1.0 - 2.0 * c_hatr)

    # Step-6 drift coefficient:
    # mu_coeff_ij = -(1/pi) Im ∮ phi(z) * drift_pref(z)
    #               * mu_i/(s1t*mu_i-z) * lam_j/(s1*lam_j-z) dz.
    _t0 = time.perf_counter()
    denom_out = s1t_z[:, None] * mu[None, :] - z_vals[:, None]   # (nc, d_out)
    denom_in = s1_z[:, None] * lam[None, :] - z_vals[:, None]     # (nc, d_in)
    left = mu[None, :] / denom_out
    right = lam[None, :] / denom_in
    integ_drift = (
        phi_z_g[:, None, None]
        * drift_pref[:, None, None]
        * left[:, :, None]
        * right[:, None, :]
        * dz_vals[:, None, None]
    )
    mu_coeff_g = -(1.0 / np.pi) * np.imag(np.sum(integ_drift, axis=0))
    if timers is not None:
        timers['drift'] = timers.get('drift', 0.0) + (time.perf_counter() - _t0)

    # Step-7 corrected variance kernel on a true double contour:
    #   nu_ij = (1/(2πi)^2) ∮_w ∮_z phi(w)phi(z) V_ij(w,z) dz dw.
    #
    # Reuse z-side v4 scalars and infer w-side by conjugate symmetry
    # (solver enforces Im(z)>0 internally).
    sigma_w_all = np.conj(sigma_z[::-1])
    sigma_t_w_all = np.conj(sigma_t_z[::-1])
    s1t_w_all = np.conj(s1t_z[::-1])
    s1_w_all = np.conj(s1_z[::-1])

    nu_z2 = z_vals * sigma_z * sigma_t_z
    nu_w2_all = w_vals * sigma_w_all * sigma_t_w_all
    _t0 = time.perf_counter()
    i2_nuz = gaussian_ik(nu_z2, 2, R_eff, n_omega=ik_n_omega, omega_max=ik_omega_max)
    i4_nuz = gaussian_ik(nu_z2, 4, R_eff, n_omega=ik_n_omega, omega_max=ik_omega_max)
    i6_nuz = gaussian_ik(nu_z2, 6, R_eff, n_omega=ik_n_omega, omega_max=ik_omega_max)
    i2_nuw_all = gaussian_ik(nu_w2_all, 2, R_eff, n_omega=ik_n_omega, omega_max=ik_omega_max)
    i4_nuw_all = gaussian_ik(nu_w2_all, 4, R_eff, n_omega=ik_n_omega, omega_max=ik_omega_max)
    i6_nuw_all = gaussian_ik(nu_w2_all, 6, R_eff, n_omega=ik_n_omega, omega_max=ik_omega_max)
    if timers is not None:
        timers['gaussian_ik'] = timers.get('gaussian_ik', 0.0) + (time.perf_counter() - _t0)

    lam_row = lam[None, :]
    gamma_in = np.sum(lam) / B
    omega_star = _safe_div(-np.ones_like(sigma_z), sigma_z * i2_nuz)
    e_z = 1.0 - s1t_z * sigma_z
    denom_lam_z = 1.0 + lam_row * (sigma_z[:, None] * i2_nuz[:, None])
    denom_in_z = s1_z[:, None] * lam[None, :] - z_vals[:, None]
    weight_z = phi_z_g * dz_vals

    def _accumulate_w_block(w_grid, dw_grid, phi_w_grid,
                            sigma_w_grid, sigma_t_w_grid, s1t_w_grid, s1_w_grid,
                            nu_w2_grid, i2_nuw_grid, i4_nuw_grid, i6_nuw_grid):
        """Convert to JAX, pad to N_DEVICES, call sharded tensorized kernel."""
        # z-side (replicated on all devices)
        z_j   = jnp.asarray(z_vals);     nuz2_j = jnp.asarray(nu_z2)
        sz_j  = jnp.asarray(sigma_z);    stz_j  = jnp.asarray(sigma_t_z)
        s1tz_j= jnp.asarray(s1t_z);      s1z_j  = jnp.asarray(s1_z)
        i2z_j = jnp.asarray(i2_nuz);     i4z_j  = jnp.asarray(i4_nuz)
        i6z_j = jnp.asarray(i6_nuz);     om_j   = jnp.asarray(omega_star)
        ez_j  = jnp.asarray(e_z);        wz_j   = jnp.asarray(weight_z)
        dlz_j = jnp.asarray(denom_lam_z);diz_j  = jnp.asarray(denom_in_z)
        gin_j = float(gamma_in)

        # w-side arrays (will be sharded along W)
        w_j   = jnp.asarray(w_grid);     dw_j  = jnp.asarray(dw_grid)
        phw_j = jnp.asarray(phi_w_grid); sw_j  = jnp.asarray(sigma_w_grid)
        stw_j = jnp.asarray(sigma_t_w_grid); s1tw_j= jnp.asarray(s1t_w_grid)
        s1w_j = jnp.asarray(s1_w_grid);  nw2_j = jnp.asarray(nu_w2_grid)
        i2w_j = jnp.asarray(i2_nuw_grid);i4w_j = jnp.asarray(i4_nuw_grid)
        i6w_j = jnp.asarray(i6_nuw_grid)

        # Pad so n_w is divisible by N_DEVICES. Padded entries have dw=0 → zero contribution.
        n_w      = w_j.shape[0]
        n_padded = ((n_w + N_DEVICES - 1) // N_DEVICES) * N_DEVICES
        if n_padded > n_w:
            pad = n_padded - n_w
            def _pad_rep(a):
                return jnp.concatenate([a, jnp.broadcast_to(a[-1:], (pad,))])
            w_j    = _pad_rep(w_j);   sw_j   = _pad_rep(sw_j);   stw_j  = _pad_rep(stw_j)
            s1tw_j = _pad_rep(s1tw_j);s1w_j  = _pad_rep(s1w_j);  nw2_j  = _pad_rep(nw2_j)
            i2w_j  = _pad_rep(i2w_j); i4w_j  = _pad_rep(i4w_j);  i6w_j  = _pad_rep(i6w_j)
            phw_j  = _pad_rep(phw_j)
            dw_j   = jnp.concatenate([dw_j, jnp.zeros(pad, dtype=dw_j.dtype)])

        block = _accumulate_block_sharded(
            w_j, dw_j, sw_j, stw_j, s1tw_j, s1w_j, nw2_j,
            i2w_j, i4w_j, i6w_j, phw_j,
            z_j, nuz2_j, sz_j, stz_j, s1tz_j, s1z_j,
            i2z_j, i4z_j, i6z_j, om_j, ez_j, wz_j, dlz_j, diz_j, gin_j,
        )
        return np.asarray(block)

    # Full double-contour reconstruction from upper-half-plane solves:
    # ∮∮ = 2 Re( ∫_{w in lower,z in upper} + ∫_{w in upper,z in upper} ).
    _t0 = time.perf_counter()
    block_lu = _accumulate_w_block(
        w_vals, dw_vals, phi_w_g,
        sigma_w_all, sigma_t_w_all, s1t_w_all, s1_w_all,
        nu_w2_all, i2_nuw_all, i4_nuw_all, i6_nuw_all,
    )
    block_uu = _accumulate_w_block(
        z_vals, dz_vals, phi_z_g,
        sigma_z, sigma_t_z, s1t_z, s1_z,
        nu_z2, i2_nuz, i4_nuz, i6_nuz,
    )
    if timers is not None:
        timers['accumulate_w_block'] = timers.get('accumulate_w_block', 0.0) + (time.perf_counter() - _t0)

    norm_fac        = (2j * np.pi) ** 2
    nu_coeff_g      = np.real(2.0 * np.real((block_lu + block_uu) / norm_fac))
    contour_ratio_g = 0.0   # diagnostic dropped (not used after initialisation)

    return mu_coeff_g, nu_coeff_g, contour_ratio_g


# ══════════════════════════════════════════════════════════════
# All-scalars computation on rho2 = sigma_D^2 grid (kept for reference)
# ══════════════════════════════════════════════════════════════

def compute_all_scalars(rho2_grid, phi_name, eps, ns_iters, n_contour,
                        eta_val, ik_n_omega=4001, ik_omega_max=None,
                        contour_xmin=0.0, contour_xmax=None):
    """Compute updated drift/variance coefficients on the sigma_D^2 grid.

    Uses Step-6 drift DE and the corrected Step-7 variance kernel
    (eqn:v6-variance-kernel-corrected) with shared v4 fixed-point scalars
    along the contour.
    """
    n_grid = len(rho2_grid)

    # Build upper contour (z) and lower contour (w) with positive orientation.
    z_vals, dz_vals = build_contour(
        rho2_grid, n_contour, eta_val, x_min=contour_xmin, x_max_override=contour_xmax)
    w_vals = np.conj(z_vals[::-1])
    dw_vals = -np.conj(dz_vals[::-1])
    # Enforce upper/lower half-plane split and mirror orientation.
    if not np.all(np.imag(z_vals) > 0):
        raise ValueError("z-contour must lie in the upper half-plane")
    if not np.all(np.imag(w_vals) < 0):
        raise ValueError("w-contour must lie in the lower half-plane")

    # Evaluate phi on both contours for each grid point.
    phi_z = eval_phi_z(z_vals, rho2_grid, phi_name, eps, ns_iters)
    phi_w = eval_phi_z(w_vals, rho2_grid, phi_name, eps, ns_iters)

    d_out = len(mu)
    d_in = len(lam)
    mu_coeff = np.zeros((n_grid, d_out, d_in))
    nu_coeff = np.zeros((n_grid, d_out, d_in))
    rho2 = np.asarray(rho2_grid, dtype=float)
    contour_ratio = np.zeros(n_grid)
    v4_max_res = 0.0
    v4_mean_acc = 0.0

    for g in range(n_grid):
        R_eff = max(rho2[g], 1e-14) / 2.0  # rho2 ≈ 2R

        # Solve v4 system at contour points.
        _, sigma_z, sigma_t_z, s1t_z = solve_v4_complex(z_vals, R_eff)

        # Residual diagnostics.
        res = _v4_residual(sigma_z, sigma_t_z, s1t_z, z_vals, R_eff)
        v4_max_res = max(v4_max_res, float(np.max(res)))
        v4_mean_acc += float(np.mean(res))

        mu_coeff_g, nu_coeff_g, contour_ratio_g = compute_single_coefficients(
            sigma_z, sigma_t_z, s1t_z,
            z_vals, dz_vals, w_vals, dw_vals,
            phi_z[g], phi_w[g],
            R_eff,
            ik_n_omega=ik_n_omega, ik_omega_max=ik_omega_max,
        )
        mu_coeff[g] = mu_coeff_g
        nu_coeff[g] = nu_coeff_g
        contour_ratio[g] = contour_ratio_g

    v4_mean_res = v4_mean_acc / max(n_grid, 1)

    if _CONTOUR_DIAG:
        g = 0
        print(f"\n  [contour-diag] Grid point 0: sigma_D^2 ~ {rho2[g]:.4f}")
        print(f"    nu_00 = {nu_coeff[g, 0, 0]:.6e}, n_contour = {n_contour}")
        print(f"    contour ratio = {contour_ratio[g]:.6e} "
              f"(cf 1/n_contour = {1.0/n_contour:.6e})")
        print(f"    v4 residual: max={v4_max_res:.2e}, mean={v4_mean_res:.2e}")

    return {
        'mu_coeff': np.real(mu_coeff),
        'nu_coeff': np.maximum(np.real(nu_coeff), 0.0),
        'rho2': rho2,
        'v4_max_res': v4_max_res,
        'v4_mean_res': v4_mean_res,
        'contour_ratio': contour_ratio,
    }


# ══════════════════════════════════════════════════════════════
# JAX simulation
# ══════════════════════════════════════════════════════════════

def run_simulation(phi_name, eps, ns_iters, lr_val, n_steps, num_runs,
                   rng_seed, sigma_D_sq_init):
    """Run JAX simulation of Muon-variant dynamics.

    Returns:
      sim_mean, sim_std: risk statistics, shape (n_steps+1,)
      lmax_mean, lmax_std, lmax_max: statistics of lambda_max(GG^T), shape (n_steps,)
      desc_mean, desc_std: empirical <Delta_t, Gtilde_{t+1}>_F, shape (n_steps,)
      var_mean, var_std: empirical ||Gtilde_{t+1}||_F^2, shape (n_steps,)
    """
    lam_j = jnp.array(lam)
    mu_j = jnp.array(mu)
    sqrt_lam_j = jnp.sqrt(lam_j)
    sqrt_mu_j = jnp.sqrt(mu_j)
    mu_lam_outer = mu_j[:, None] * lam_j[None, :]

    # Initialize W so that R(0) = sigma_D_sq_init / 2
    # R = sum mu_i lam_j * 0.5 * W_ij^2, so with W_ij ~ N(0, sigma_W),
    # E[R] = 0.5 * sigma_W^2 * sum(mu_i * lam_j) = 0.5 * sigma_W^2 * s_mu * s_lam
    # => sigma_W = sqrt(sigma_D_sq_init / (s_mu * s_lam))
    sigma_W = np.sqrt(sigma_D_sq_init / (s_mu * s_lam))

    def run_single(key_sim):
        k_init, k_train = jrandom.split(key_sim)
        W = jrandom.normal(k_init, (d, d)) * sigma_W

        def step(W_now, key_step):
            k1, k2 = jrandom.split(key_step)
            x_in = jrandom.normal(k1, (B, d)) * sqrt_lam_j[None, :]
            x_out = jrandom.normal(k2, (B, d)) * sqrt_mu_j[None, :]
            residual = jnp.einsum('bi,ij,bj->b', x_out, W_now, x_in)
            G = jnp.einsum('b,bi,bj->ij', residual, x_out, x_in) / B
            GGt = G @ G.T
            lmax = jnp.max(jnp.linalg.eigvalsh(GGt))

            # Apply phi to G
            if phi_name == "x":
                # phi(M) = M, so Gtilde = M @ G = (G G^T) G — no SVD needed
                Gtilde = (G @ G.T) @ G
            elif phi_name == "ns":
                # Matches muon.py exactly: Frobenius-norm normalization + NS iterations
                Gtilde = zeropower_via_newtonschulz_jax(G, ns_iters)
            else:  # invsqrt
                U, S, Vt = jnp.linalg.svd(G, full_matrices=False)
                S2 = S ** 2
                # phi(s) = s/(s+eps)^{3/2}, so phi(S^2)*S = S^3/(S^2+eps)^{3/2}
                coeffs = S ** 3 / (S2 + eps) ** 1.5
                Gtilde = (U * coeffs[None, :]) @ Vt
            # Robustness guard: if a batch update is non-finite, skip it.
            Gtilde = jnp.nan_to_num(Gtilde, nan=0.0, posinf=0.0, neginf=0.0)
            desc_scalar = jnp.sum(W_now * Gtilde)
            var_scalar = jnp.sum(Gtilde * Gtilde)
            W_candidate = W_now - lr_val * Gtilde
            finite_update = jnp.all(jnp.isfinite(W_candidate))
            W_next = jnp.where(finite_update, W_candidate, W_now)
            R_next = jnp.sum(mu_lam_outer * 0.5 * W_next ** 2)
            return W_next, (R_next, lmax, desc_scalar, var_scalar)

        R0 = jnp.sum(mu_lam_outer * 0.5 * W ** 2)
        _, (risks, lmax_hist, desc_hist, var_hist) = jax.lax.scan(
            step, W, jrandom.split(k_train, n_steps))
        return jnp.concatenate([jnp.array([R0]), risks]), lmax_hist, desc_hist, var_hist

    master_key = jrandom.PRNGKey(rng_seed)
    keys = jrandom.split(master_key, num_runs)
    run_single_jit = jax.jit(run_single)
    if USE_GPU:
        # Sequential runs on GPU to avoid cuSolver handle issues with vmap+eigh
        all_runs = [run_single_jit(keys[i]) for i in range(num_runs)]
        all_risks = jnp.stack([r for r, _, _, _ in all_runs], axis=0)
        all_lmax = jnp.stack([l for _, l, _, _ in all_runs], axis=0)
        all_desc = jnp.stack([d for _, _, d, _ in all_runs], axis=0)
        all_var = jnp.stack([v for _, _, _, v in all_runs], axis=0)
    else:
        all_risks, all_lmax, all_desc, all_var = jax.jit(jax.vmap(run_single))(keys)
    sim_mean = jnp.mean(all_risks, axis=0)
    sim_std = jnp.std(all_risks, axis=0)
    if n_steps > 0:
        lmax_mean = jnp.mean(all_lmax, axis=0)
        lmax_std = jnp.std(all_lmax, axis=0)
        lmax_max = jnp.max(all_lmax, axis=0)
        desc_mean = jnp.mean(all_desc, axis=0)
        desc_std = jnp.std(all_desc, axis=0)
        var_mean = jnp.mean(all_var, axis=0)
        var_std = jnp.std(all_var, axis=0)
    else:
        lmax_mean = jnp.zeros((0,), dtype=sim_mean.dtype)
        lmax_std = jnp.zeros((0,), dtype=sim_mean.dtype)
        lmax_max = jnp.zeros((0,), dtype=sim_mean.dtype)
        desc_mean = jnp.zeros((0,), dtype=sim_mean.dtype)
        desc_std = jnp.zeros((0,), dtype=sim_mean.dtype)
        var_mean = jnp.zeros((0,), dtype=sim_mean.dtype)
        var_std = jnp.zeros((0,), dtype=sim_mean.dtype)
    return (
        np.asarray(sim_mean),
        np.asarray(sim_std),
        np.asarray(lmax_mean),
        np.asarray(lmax_std),
        np.asarray(lmax_max),
        np.asarray(desc_mean),
        np.asarray(desc_std),
        np.asarray(var_mean),
        np.asarray(var_std),
    )


# ══════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    phi_name = args.phi
    ns_iters = args.ns_iters
    eps = args.eps
    if args.no_vertex:
        print("Note: --no-vertex is deprecated and ignored.")

    print(f"JAX backend: {jax.default_backend()}, devices: {jax.devices()}")
    print(f"d={d}, B={B}, d/B={d/B:.2f}, c_inf={c_inf:.6f}")
    print(f"s_mu={s_mu:.1f}, s_lam={s_lam:.1f}, phi={phi_name}")
    print(f"n_newton_update={args.n_newton_update} (warm-start Newton steps per recursion step)")

    # ── Build contour from initial risk only (risk only decreases) ──
    rho2_init = np.array([args.sigma_D_sq_init])
    print(f"\n--- Building contour at sigma_D^2_init = {args.sigma_D_sq_init:.4f} ---")
    z_vals, dz_vals = build_contour(
        rho2_init, args.n_contour, args.eta,
        x_min=args.contour_xmin,
        x_max_override=args.contour_xmax)
    w_vals = np.conj(z_vals[::-1])
    dw_vals = -np.conj(dz_vals[::-1])

    if not np.all(np.imag(z_vals) > 0):
        raise ValueError("z-contour must lie in the upper half-plane")
    if not np.all(np.imag(w_vals) < 0):
        raise ValueError("w-contour must lie in the lower half-plane")

    contour_xmin_eff, contour_xmax_val = contour_bounds_from_rho2(
        rho2_init, x_min=args.contour_xmin, x_max_override=args.contour_xmax)
    print(f"  Contour x_min (effective) = {contour_xmin_eff:.6e}")
    print(f"  Contour x_max             = {contour_xmax_val:.6e}")

    # Precompute phi on contours (rho2-independent for phi="x"/"invsqrt";
    # use initial rho2 for phi="ns").
    phi_z_arr = eval_phi_z(z_vals, rho2_init, phi_name, eps, ns_iters)  # (1, n_contour)
    phi_w_arr = eval_phi_z(w_vals, rho2_init, phi_name, eps, ns_iters)

    # ── Initial v4 solve at R_eff_0 ──
    R_eff_0 = max(args.sigma_D_sq_init, 1e-14) / 2.0
    print(f"\n--- Initial v4 solve at R_eff_0 = {R_eff_0:.6e} ---")
    _, sigma_z, sigma_t_z, s1t_z = solve_v4_complex(z_vals, R_eff_0)

    res_init = _v4_residual(sigma_z, sigma_t_z, s1t_z, z_vals, R_eff_0)
    print(f"  Initial v4 residual: max={float(np.max(res_init)):.2e}, "
          f"mean={float(np.mean(res_init)):.2e}")

    # ── Initial coefficients ──
    print("\n--- Computing initial coefficients ---")
    mu_coeff_cur, nu_coeff_cur, contour_ratio_cur = compute_single_coefficients(
        sigma_z, sigma_t_z, s1t_z,
        z_vals, dz_vals, w_vals, dw_vals,
        phi_z_arr[0], phi_w_arr[0],
        R_eff_0,
        ik_n_omega=args.ik_n_omega, ik_omega_max=args.ik_omega_max,
    )
    print(f"  mu_coeff range: [{mu_coeff_cur.min():.4e}, {mu_coeff_cur.max():.4e}]")
    print(f"  nu_coeff range: [{nu_coeff_cur.min():.4e}, {nu_coeff_cur.max():.4e}]")
    print(f"  Contour ratio:  {contour_ratio_cur:.4e} "
          f"(cf 1/n_contour={1.0/args.n_contour:.4e})")

    # ── Default learning rate (based on initial coefficients) ──
    mu_coeff_0 = np.maximum(mu_coeff_cur, 0.0)
    nu_0 = np.maximum(nu_coeff_cur, 0.0)

    # (1) Stability: |1 - 2*eta*max(mu_coeff)| < 1
    mu_max = float(np.max(mu_coeff_0))
    eta_stable = np.inf if mu_max <= 1e-14 else (0.5 / mu_max)
    # (2) First-step descent: R(1) < R(0), i.e. eta < 4*Q_0*M1/V1
    #     where M1 = sum mu*lam*mu_coeff, V1 = sum mu*lam*nu.
    Q_0 = args.sigma_D_sq_init / (2.0 * s_mu * s_lam)
    M1 = np.sum(mu[:, None] * lam[None, :] * mu_coeff_0)
    V1 = np.sum(mu[:, None] * lam[None, :] * nu_0)
    eta_descend = np.inf if (M1 <= 0 or V1 <= 0) else (2.0 * Q_0 * M1 / V1)

    if args.lr is not None:
        lr = args.lr
    else:
        finite_bounds = [x for x in (eta_stable, eta_descend) if np.isfinite(x) and x > 0]
        lr = (min(finite_bounds) / 10.0) if finite_bounds else 1e-3
        print(f"  Auto lr: stability={eta_stable:.4e}, "
              f"descent={eta_descend:.4e} → {lr:.4e} (÷10)")
    print(f"  Using lr = {lr:.6f}")

    # ── Risk recursion with dynamic scalar tracking ──
    print(f"\n--- Risk recursion ({args.n_steps} steps, v2 dynamic DE) ---")
    n_steps = args.n_steps

    # Homogeneous init: Q_ij(0) = sigma_D_sq_init / (2 * s_mu * s_lam)
    Q = np.full((d, d), args.sigma_D_sq_init / (2.0 * s_mu * s_lam))
    desc_scalar_theory = np.zeros(n_steps)
    var_scalar_theory = np.zeros(n_steps)
    v4_residual_history = np.zeros(n_steps)

    R_history = np.zeros(n_steps + 1)
    sigma_history = np.zeros(n_steps + 1)
    R_history[0] = np.sum(mu[:, None] * lam[None, :] * Q)
    sigma_history[0] = 2.0 * R_history[0]

    mu_2d = mu[:, None]   # (d, 1)
    lam_2d = lam[None, :]  # (1, d)

    _do_timing = args.time_steps
    _timers = {
        'newton_step_v4': 0.0,
        'v4_residual': 0.0,
        'eval_phi_z': 0.0,
        'drift': 0.0,
        'gaussian_ik': 0.0,
        'accumulate_w_block': 0.0,
        'q_update': 0.0,
    } if _do_timing else None

    for t in tqdm(range(n_steps), desc="Risk recursion", unit="step"):
        # rho2 = sigma_D^2 = 2*R_history[t]; R_eff = rho2/2 = R_history[t]
        R_eff = max(R_history[t], 1e-14)

        # --- Dynamic Newton warm-start update ---
        if _do_timing: _t0 = time.perf_counter()
        sigma_z, sigma_t_z, s1t_z = newton_step_v4(
            sigma_z, sigma_t_z, s1t_z, z_vals, R_eff,
            n_steps=args.n_newton_update,
        )
        if _do_timing: _timers['newton_step_v4'] += time.perf_counter() - _t0

        # Record max residual at this step.
        if _do_timing: _t0 = time.perf_counter()
        res = _v4_residual(sigma_z, sigma_t_z, s1t_z, z_vals, R_eff)
        v4_residual_history[t] = float(np.max(res))
        if _do_timing: _timers['v4_residual'] += time.perf_counter() - _t0

        # For phi="ns", update phi_z/phi_w at the current risk.
        if phi_name == "ns":
            if _do_timing: _t0 = time.perf_counter()
            rho2_cur = np.array([2.0 * R_history[t]])
            phi_z_g = eval_phi_z(z_vals, rho2_cur, phi_name, eps, ns_iters)[0]
            phi_w_g = eval_phi_z(w_vals, rho2_cur, phi_name, eps, ns_iters)[0]
            if _do_timing: _timers['eval_phi_z'] += time.perf_counter() - _t0
        else:
            phi_z_g = phi_z_arr[0]
            phi_w_g = phi_w_arr[0]

        # Recompute coefficients from updated scalars.
        mu_coeff_raw, nu_raw, _ = compute_single_coefficients(
            sigma_z, sigma_t_z, s1t_z,
            z_vals, dz_vals, w_vals, dw_vals,
            phi_z_g, phi_w_g,
            R_eff,
            ik_n_omega=args.ik_n_omega, ik_omega_max=args.ik_omega_max,
            timers=_timers,
        )

        # Per-step aggregate diagnostics.
        desc_scalar_theory[t] = np.sum(2.0 * Q * mu_coeff_raw)
        var_scalar_theory[t] = np.sum(nu_raw)

        # Clipped coefficients for stable risk-recursion evolution.
        if _do_timing: _t0 = time.perf_counter()
        mu_coeff = np.maximum(mu_coeff_raw, 0.0)
        nu = np.maximum(nu_raw, 0.0)

        # Projected recursion.
        Q = (1.0 - 2.0 * lr * mu_coeff) * Q + lr**2 / 2.0 * nu
        Q = np.maximum(Q, 0.0)

        R_history[t + 1] = np.sum(mu_2d * lam_2d * Q)
        sigma_history[t + 1] = 2.0 * R_history[t + 1]
        if _do_timing: _timers['q_update'] += time.perf_counter() - _t0

    if _do_timing and n_steps > 0:
        total = sum(_timers.values())
        print(f"\n  --- Timing breakdown ({n_steps} steps) ---")
        print(f"  {'Component':<22} {'Total (s)':>10}  {'Per step (ms)':>14}  {'%':>6}")
        print(f"  {'-'*56}")
        for name, elapsed in sorted(_timers.items(), key=lambda x: -x[1]):
            if elapsed == 0.0 and name == 'eval_phi_z':
                continue  # skip irrelevant phi timers
            pct = 100.0 * elapsed / total if total > 0 else 0.0
            print(f"  {name:<22} {elapsed:>10.3f}  {1000*elapsed/n_steps:>14.2f}  {pct:>5.1f}%")
        print(f"  {'TOTAL':<22} {total:>10.3f}  {1000*total/n_steps:>14.2f}  {'100.0':>5}%")

    print(f"  R(0) = {R_history[0]:.6e}")
    print(f"  R({n_steps}) = {R_history[n_steps]:.6e}")
    if R_history[0] > 0:
        print(f"  Decay ratio R(end)/R(0) = "
              f"{R_history[n_steps]/R_history[0]:.6e}")
    if n_steps > 0:
        print(f"  v4 residual: max={v4_residual_history.max():.2e}, "
              f"mean={v4_residual_history.mean():.2e}, "
              f"final={v4_residual_history[-1]:.2e}")

    # ── Simulation ──
    if not args.no_sim:
        print(f"\n--- Simulation ({args.num_runs} runs) ---")
        (
            sim_mean,
            sim_std,
            lmax_mean,
            lmax_std,
            lmax_max,
            desc_emp_mean,
            desc_emp_std,
            var_emp_mean,
            var_emp_std,
        ) = run_simulation(
            phi_name, eps, ns_iters, lr, n_steps, args.num_runs,
            rng_seed=seed + 999, sigma_D_sq_init=args.sigma_D_sq_init)
        print(f"  Sim R(0) = {sim_mean[0]:.6e}, "
              f"R({n_steps}) = {sim_mean[-1]:.6e}")
        print(f"  Contour x_min (effective)       = {contour_xmin_eff:.6e}")
        peak_lmax = float(np.max(lmax_max)) if len(lmax_max) > 0 else np.nan
        x_max_label = "CLI override" if args.contour_xmax is not None else "from rho2-init"
        print(f"  Contour x_max ({x_max_label}) = {contour_xmax_val:.6e}")
        if contour_xmin_eff != float(args.contour_xmin):
            print("  Note: contour-xmin was clipped to stay below contour-xmax")
        if np.isfinite(peak_lmax):
            print(f"  Sim max_t lambda_max(GG^T)      = {peak_lmax:.6e}")
            print(f"  Enclosure margin x_max-lambda   = {contour_xmax_val - peak_lmax:.6e}")
    else:
        sim_mean = None
        sim_std = None
        lmax_mean = None
        lmax_std = None
        lmax_max = None
        desc_emp_mean = None
        desc_emp_std = None
        var_emp_mean = None
        var_emp_std = None

    # ── Plot ──
    phi_labels = {
        "x": r"$\varphi(M)=M$",
        "ns": rf"NS$_{{{ns_iters}}}$",
        "invsqrt": rf"$z/(z+{eps})^{{3/2}}$",
    }
    phi_label = phi_labels[phi_name]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.ravel()

    steps = np.arange(n_steps + 1)

    # Panel 1: R(t) vs t (log-scale y)
    ax = axes[0]
    ax.semilogy(steps, R_history, 'r--', lw=2, label='Theory')
    if sim_mean is not None:
        ax.semilogy(steps, sim_mean, 'b-', lw=2, label='Simulation')
        ax.fill_between(
            steps,
            np.maximum(sim_mean - sim_std, 1e-20),
            sim_mean + sim_std,
            alpha=0.15, color='blue')
    ax.set_xlabel('Step $t$')
    ax.set_ylabel(r'$R(t)$')
    ax.set_title(rf'{phi_label} (v2 dynamic DE): $d={d}$, $B={B}$, '
                 rf'$\eta={lr:.4f}$')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Panel 2: sigma_D^2(t) trajectory
    ax = axes[1]
    ax.plot(steps, sigma_history, 'r-', lw=2, label=r'$\sigma_D^2(t)$')
    ax.axhline(args.sigma_D_sq_init, color='k', ls=':', alpha=0.3,
               label='initial $\\sigma_D^2$')
    ax.set_xlabel('Step $t$')
    ax.set_ylabel(r'$\sigma_D^2(t)$')
    ax.set_title(r'$\sigma_D^2 = 2R$ trajectory')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Panel 3: contour enclosure diagnostic for spectrum of GG^T
    ax = axes[2]
    x_max_legend = (
        r'contour $x_{\max}$ (CLI)'
        if args.contour_xmax is not None
        else r'contour $x_{\max}$ (from $\rho_2$ init)'
    )
    ax.axhline(
        contour_xmax_val,
        color='k',
        ls='--',
        lw=1.8,
        alpha=0.8,
        label=x_max_legend,
    )
    ax.axhline(
        contour_xmin_eff,
        color='k',
        ls=':',
        lw=1.4,
        alpha=0.6,
        label=r'contour $x_{\min}$ (CLI)',
    )
    if lmax_max is not None and len(lmax_max) > 0:
        step_sim = np.arange(1, n_steps + 1)
        ax.plot(
            step_sim,
            lmax_max,
            color='tab:blue',
            lw=1.6,
            label=r'sim max over runs: $\lambda_{\max}(GG^\top)$',
        )
        ax.fill_between(
            step_sim,
            np.maximum(lmax_mean - lmax_std, 0.0),
            lmax_mean + lmax_std,
            color='tab:blue',
            alpha=0.15,
            label=r'sim mean $\pm$ std',
        )
    else:
        ax.text(
            0.5,
            0.5,
            "Simulation disabled\n(--no-sim)",
            transform=ax.transAxes,
            ha='center',
            va='center',
            fontsize=10,
            alpha=0.8,
        )
    ax.set_xlabel('Step $t$')
    ax.set_ylabel(r'Spectral scale')
    ax.set_title(r'Contour enclosure: $\lambda_{\max}(GG^\top)$ vs $x_{\max}$')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 4: averaged descent scalar
    ax = axes[3]
    step_diag = np.arange(1, n_steps + 1)
    if n_steps > 0:
        ax.plot(
            step_diag,
            desc_scalar_theory,
            "r--",
            lw=1.8,
            label=r"Theory: $\sum_{ij} D_{ij}$",
        )
    if desc_emp_mean is not None and len(desc_emp_mean) > 0:
        ax.plot(
            step_diag,
            desc_emp_mean,
            color="tab:blue",
            lw=1.4,
            label=r"Emp: $\langle \Delta_t,\tilde G_{t+1}\rangle_F$",
        )
        ax.fill_between(
            step_diag,
            desc_emp_mean - desc_emp_std,
            desc_emp_mean + desc_emp_std,
            color="tab:blue",
            alpha=0.15,
        )
    ax.set_xlabel("Step $t$")
    ax.set_ylabel("Scalar value")
    ax.set_title("Averaged descent scalar")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 5: averaged variance scalar
    ax = axes[4]
    if n_steps > 0:
        ax.plot(
            step_diag,
            var_scalar_theory,
            "r--",
            lw=1.8,
            label=r"Theory: $\sum_{ij} V_{ij}$",
        )
    if var_emp_mean is not None and len(var_emp_mean) > 0:
        ax.plot(
            step_diag,
            var_emp_mean,
            color="tab:blue",
            lw=1.4,
            label=r"Emp: $\|\tilde G_{t+1}\|_F^2$",
        )
        ax.fill_between(
            step_diag,
            np.maximum(var_emp_mean - var_emp_std, 0.0),
            var_emp_mean + var_emp_std,
            color="tab:blue",
            alpha=0.15,
        )
    ax.set_xlabel("Step $t$")
    ax.set_ylabel("Scalar value")
    ax.set_title("Averaged variance scalar")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 6: v4 fixed-point residual (dynamic tracking)
    ax = axes[5]
    step_diag = np.arange(1, n_steps + 1)
    ax.semilogy(step_diag, v4_residual_history, 'g-', lw=1.8, label='max v4 residual')
    ax.axhline(1e-10, color='k', ls='--', alpha=0.4, label='1e-10 target')
    ax.set_xlabel('Step $t$')
    ax.set_ylabel('Max $|F_i|$')
    ax.set_title('v4 fixed-point residual (dynamic tracking)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    outpath = f"Dyson_plots/muon_loss_curve_v2_{phi_name}.pdf"
    fig.savefig(outpath)
    plt.close(fig)
    print(f"\nSaved {outpath}")
