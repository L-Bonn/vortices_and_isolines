"""Analysis functions for 2D active-nematic turbulence postprocessing.

Python port of scripts/postproc_2Dv4_{lowac,highac}.m and their helper
functions (KE_2D.m, ORD_2D.m). ENS_2D.m was dropped: it duplicated ORD_2D.m
and was never actually called by either MATLAB driver script.

The two MATLAB drivers differed only in the value of `zeta`, the snapshot
time window, and cosmetic plot details -- there is no functional divergence,
so this module merges them into a single config-driven pipeline. Passing
zeta=zeta2=0 recovers the "low activity" case naturally (the active force
falls out of the equations on its own), rather than the original's approach
of hardcoding the active force to zero.

The force terms here are matched term-for-term against the solver source,
/lustre/hpc/astro/rsx187/nematic.cpp, which carries FOUR contributions to
the momentum equation, all reproduced below:

  viscous              implicit in the LB collision; mu = rho*cs2*tau (the
                       scheme is trapezoidal, so there is no -1/2 -- see the
                       viscosity note in run_analysis)
  convective           the usual inertial term
  active, dipolar      through the stress, sigma_a = -zeta*Q      (:135,:139)
  active, quadrupolar  as a body force, f = +zeta2*(Q.d)          (:276-280)
  elastic/backflow     the rest of div(sigma): Landau, flow-alignment,
                       Ericksen and antisymmetric terms           (:133-148)
plus a fifth, substrate friction f = -friction*u (:279-280), which is zero in
the frictionless runs but has to be in the budget whenever friction > 0.

The quadrupolar and friction coefficients used for the forces are the ones the
solver actually DELIVERS, which is not always the nominal one: a force placed
only in the LB collision source (not in the half-force velocity shift) acts at
(1 - 1/(2 tau)) strength -- 0.75 at tau = 2. The plain `nematic` model does
this for both zeta2 and friction; see archive_readers._LB_FORCE_SITES.

In lattice units all four are comparable in rms (zQ0.2, frame 300:
convective 4.0e-2, active 5.3e-2, viscous 2.7e-2, elastic 2.3e-2), so
leaving the elastic/backflow term out -- as this module did originally --
makes the kinetic-energy budget unclosable rather than merely approximate.
(An earlier note here claimed the elastic term was ~18x the active one;
that was measured before the units fix, where the 3-derivative elastic
force was inflated by 1/h^3 -- see the units note in run_analysis.)

Run `run_analysis(params)` to process all snapshots and write the .npz
outputs consumed by plotting.py.
"""

import os
import sys
import glob
import shutil
import warnings
import traceback
import multiprocessing as _multiprocessing

import numpy as np
import pywt

# Archive reading lives in archive_readers, shared with run_stats.py, so the
# four formats (massPy .json, massPynpz .npz, Julia .jld2, OpenFOAM cases) are
# detected and read through one copy. It also maps each solver's parameter
# names onto the ones used below -- read the convention notes there before
# trusting a force channel on a format other than the C++ one.
from archive_readers import _detect_format, _open_run, _read_frame_fields, model_params

import plotting_energy_transfer as pet

# ---------------------------------------------------------------------------


def _get_attr(obj, *names):
    """Return the first attribute found on `obj` among `names`.

    Physical-parameter attribute names on the massPy archive aren't fully
    confirmed -- if this raises, check `dir(ar)` and add the real name to
    the relevant call in run_analysis().
    """
    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)
    available = [a for a in dir(obj) if not a.startswith("_")]
    raise AttributeError(f"none of {names} found on {obj!r}; available: {available}")


def load_snapshot(path, fmt, key, lx, ly, rho_const=None):
    """Read one frame and return (vx, vy, Qxx, Qxy, n) as lx x ly arrays.

    Qxy is the solver's Qyx (the tensor is symmetric, Qxy == Qyx). `n` is the
    density, needed for the pressure term p = cs2*n of the Fourier-space energy
    balance (fig 24/25).

    All four archive formats go through archive_readers, which papers over the
    differences: the .dat archives store only the LB distribution and the
    moments are taken from it, the .npz ones store vx/vy/density directly, the
    Julia .jld2 ones store velocity/density/Q as HDF5 arrays, and an OpenFOAM
    case stores ascii U/Q per time directory with no density field at all (its
    rho is a case constant).
    """
    vx, vy, n, _mask, Qxx, Qxy = _read_frame_fields(path, fmt, key, lx, ly, rho_const)
    if Qxx is None:
        raise ValueError(f'{path}: frame {key} has no Q field; the force '
                         'decomposition needs it')
    f64 = lambda a: np.asarray(a, dtype=float).reshape(lx, ly)
    return f64(vx), f64(vy), f64(Qxx), f64(Qxy), f64(n)


def _snap_name(key):
    """Snapshot filename for a frame key.

    Integer keys keep the original zero-padded form, so directories written by
    the earlier massPy-only version still match and the resume check in
    run_analysis still finds them. OpenFOAM time directories are names, not
    indices, so those are used verbatim with any '.' made filename-safe.
    """
    if isinstance(key, (int, np.integer)):
        return f'snapshot_{int(key):06d}.npz'
    return f'snapshot_{str(key).replace(".", "p")}.npz'


# ---------------------------------------------------------------------------
# Spatial derivatives, forces, and derived fields
# ---------------------------------------------------------------------------

# Stencil constant of the solver's finite-difference operators
# (compressiblemass src/lb.hpp:33 -- `const double sB = 1/12., sD = 1/12.`).
# Set to 0 to recover plain 2-point central differences.
_STENCIL = 1 / 12.

def grad2(f: np.ndarray, h: float):
    """(df/dx, df/dy) using the solver's own 9-point stencil, periodically.

    This is derivX/derivY from the solver framework (compressiblemass
    src/lb.hpp:85-101) with its stencil constant sB = 1/12:

        derivX = .5*(1-4*sB)*(f[+x] - f[-x])
                 + sB*(f[+x+y] - f[-x-y] - f[-x+y] + f[+x-y])

    consistent to first order for any sB (exact on f = x), but with a
    different response at grid scale than a plain 2-point central
    difference. Using the solver's own operator is what makes the force
    fields reproducible: with it, div(sigma) computed here matches the
    solver's own stored FFx/FFy array at correlation 0.999999 and rms ratio
    1.0002, versus 0.78 / 1.08 with a 2-point central difference.

    Convention: axis 0 of f is "x", axis 1 is "y" -- the layout massPy hands
    us (flow.velocity reshapes to (LX, LY), and numdiff defines
    derivX = gradient(axis=0)). The MATLAB original worked in the opposite
    [y, x] layout, but only because it transposed on load
    (postproc_2Dv4_lowac.m:91-93); load_snapshot does not. Getting this
    backwards silently returns strain components in place of the divergence
    and vorticity: rms(div u)/rms|grad u| is 0.017 with the convention above
    (solenoidal, as an LB velocity field must be) and 0.70 with the axes
    swapped.

    Periodic (np.roll), matching the runs' BC=0. `h` should be 1 for this
    data -- see the units note in run_analysis.
    """
    def at(dx, dy):
        return np.roll(np.roll(f, -dx, axis=0), -dy, axis=1)

    s = _STENCIL
    dfdx = (0.5 * (1 - 4 * s) * (at(1, 0) - at(-1, 0))
            + s * (at(1, 1) - at(-1, -1) - at(-1, 1) + at(1, -1))) / h
    dfdy = (0.5 * (1 - 4 * s) * (at(0, 1) - at(0, -1))
            + s * (at(1, 1) - at(-1, -1) + at(-1, 1) - at(1, -1))) / h
    return dfdx, dfdy


def laplacian2(f: np.ndarray, h: float) -> np.ndarray:
    """d2f/dx2 + d2f/dy2 using the solver's 9-point laplacian (lb.hpp:137-148)
    with sD = 1/12, periodically:

        lap = (1-4*sD)*(axial neighbours) + 2*sD*(diagonal neighbours)
              - 4*(1-2*sD)*f

    Exact on f = x^2, and the operator the solver itself uses to build the
    molecular field, so molecular_field/elastic_backflow_force reproduce its
    stress rather than approximating it.
    """
    def at(dx, dy):
        return np.roll(np.roll(f, -dx, axis=0), -dy, axis=1)

    s = _STENCIL
    axial = at(1, 0) + at(-1, 0) + at(0, 1) + at(0, -1)
    diag = at(1, 1) + at(-1, -1) + at(-1, 1) + at(1, -1)
    return ((1 - 4 * s) * axial + 2 * s * diag - 4 * (1 - 2 * s) * f) / h**2


def vorticity(vx: np.ndarray, vy: np.ndarray, h: float) -> np.ndarray:
    dxvy, _ = grad2(vy, h)
    _, dyvx = grad2(vx, h)
    return dxvy - dyvx


def strain_rate(vx: np.ndarray, vy: np.ndarray, h: float):
    """Symmetric strain-rate tensor components (Sxx, Sxy, Syy)."""
    dxvx, dyvx = grad2(vx, h)
    dxvy, dyvy = grad2(vy, h)
    Sxx = dxvx
    Sxy = 0.5 * (dyvx + dxvy)
    Syy = dyvy
    return Sxx, Sxy, Syy


def strain_magnitude_sq(Sxx: np.ndarray, Sxy: np.ndarray, Syy: np.ndarray) -> np.ndarray:
    """S_ij S_ij, the strain half of the second velocity-gradient invariant
    Q = w^2/4 - S_ij S_ij / 2 (Sxy is counted twice, Syx == Sxy).
    """
    return Sxx**2 + 2 * Sxy**2 + Syy**2


def viscous_force(vx: np.ndarray, vy: np.ndarray, mu: float, h: float, strain=None):
    """Divergence of the viscous stress tensor, d_j(2*mu*S_ij).

    `strain` optionally takes an already-computed (Sxx, Sxy, Syy) triple, so a
    caller that needs the strain tensor for its own purposes doesn't pay for a
    second strain_rate() call (four np.gradient passes over the full field).
    """
    Sxx, Sxy, Syy = strain_rate(vx, vy, h) if strain is None else strain
    tau_xx = 2 * mu * Sxx
    tau_xy = 2 * mu * Sxy
    tau_yy = 2 * mu * Syy
    dx_txx, dy_txx = grad2(tau_xx, h)
    dx_txy, dy_txy = grad2(tau_xy, h)
    dx_tyy, dy_tyy = grad2(tau_yy, h)
    VCx = dx_txx + dy_txy
    VCy = dx_txy + dy_tyy
    return VCx, VCy


def convective_force(vx: np.ndarray, vy: np.ndarray, rho: float, h: float):
    """Standard convective (inertial) force rho * u_j d_j(u_i).

    The original MATLAB used rho*ux*(dx(ux)+dx(uy)) for both components,
    which is not the standard form -- fixed here per user request.
    """
    dxvx, dyvx = grad2(vx, h)
    dxvy, dyvy = grad2(vy, h)
    CCx = rho * (vx * dxvx + vy * dyvx)
    CCy = rho * (vx * dxvy + vy * dyvy)
    return CCx, CCy


def q_divergence(Qxx: np.ndarray, Qxy: np.ndarray, h: float):
    """d_j = d(Q_kj)/dx_k, the divergence of Q, using Qyy = -Qxx and
    Qyx = Qxy (2D, symmetric traceless):

        d_x = dQxx/dx + dQxy/dy
        d_y = dQxy/dx - dQxx/dy

    Both active forces are built from this: the dipolar one is exactly
    -zeta*d, and the quadrupolar one contracts d with Q. Matches the
    parentheses in nematic.cpp:276-277 term for term.
    """
    dx_qxx, dy_qxx = grad2(Qxx, h)
    dx_qxy, dy_qxy = grad2(Qxy, h)
    return dx_qxx + dy_qxy, dx_qxy - dy_qxx


def active_force_dipolar(Qxx: np.ndarray, Qxy: np.ndarray, zeta: float, h: float):
    """Dipolar active force AC_i = -zeta * d_j(Q_ij).

    The solver applies this through the stress rather than as a body force:
    nematic.cpp:135/139 put -zeta*Qxx into sigmaXX (and +zeta*Qxx into
    sigmaYY, i.e. -zeta*Qyy) and -zeta*Qyx into sigmaXY/sigmaYX, so
    sigma_active = -zeta*Q and its divergence (:234-235) is -zeta*d.

    Computed unconditionally (no special-casing on zeta), so zeta=0
    naturally recovers the passive case instead of the force being
    hardcoded to zero.
    """
    d_x, d_y = q_divergence(Qxx, Qxy, h)
    return -zeta * d_x, -zeta * d_y


def active_force_quadrupolar(Qxx: np.ndarray, Qxy: np.ndarray, zeta2: float, h: float):
    """Quadrupolar active force f_i = +zeta2 * Q_ij * d_j(Q_kj).

    Note the PLUS sign. The solver defines (nematic.cpp:276-277)

        qfx = -Qxx*(dxQxx+dyQyx) - Qyx*(dxQyx-dyQxx) = -(Q.d)_x
        qfy = -(-Qxx)*(dxQyx-dyQxx) - Qyx*(dxQxx+dyQyx) = -(Q.d)_y

    i.e. qf = -(Q.d), and then *subtracts* zeta2*qf from the body force
    (:279-280, entering the Guo forcing with a + sign at :297):

        f = -zeta2*qf = +zeta2*(Q.d)

    So the force applied by the solver is the negative of the form
    f_i = -zeta2*Q_ij*d_j one might write down; the double negative in the
    C++ is what flips it. Getting this backwards flips the sign of TauA and
    of activesource, i.e. turns energy injection into extraction.
    """
    d_x, d_y = q_divergence(Qxx, Qxy, h)
    fx = zeta2 * (Qxx * d_x + Qxy * d_y)
    fy = zeta2 * (Qxy * d_x - Qxx * d_y)
    return fx, fy


def active_force(Qxx: np.ndarray, Qxy: np.ndarray, zeta: float, h: float, zeta2: float = 0.0):
    """Total active force: dipolar (zeta) + quadrupolar (zeta2).

    The solver carries both coefficients independently ("dipolar activity
    parameter" / "quadrupolar activity parameter" in its own option help),
    so both are summed here and either falls out on its own when its
    coefficient is zero. The Large2048 sweep is purely quadrupolar
    (zeta=0.0, zeta2 = 0.01..0.4), so the total is the quadrupolar force
    there.
    """
    dx_dip, dy_dip = active_force_dipolar(Qxx, Qxy, zeta, h)
    dx_quad, dy_quad = active_force_quadrupolar(Qxx, Qxy, zeta2, h)
    return dx_dip + dx_quad, dy_dip + dy_quad


def molecular_field(Qxx: np.ndarray, Qxy: np.ndarray, Cp: float, Kp: float, h: float):
    """Molecular field (Hxx, Hyx), matching nematic.cpp:117-121:

        term = 1 - Qxx^2 - Qyx^2
        Hxx  = CC*term*Qxx + LL*lap(Qxx)
        Hyx  = CC*term*Qyx + LL*lap(Qyx)

    Cp/Kp are the solver's CC (coupling constant) and LL (elastic constant).
    """
    term = 1.0 - Qxx**2 - Qxy**2
    Hxx = Cp * term * Qxx + Kp * laplacian2(Qxx, h)
    Hyx = Cp * term * Qxy + Kp * laplacian2(Qxy, h)
    return Hxx, Hyx


def elastic_backflow_force(Qxx: np.ndarray, Qxy: np.ndarray, Cp: float, Kp: float,
                           xi: float, h: float, backflow_on: bool = True):
    """Divergence of the non-active part of the solver's stress -- the
    elastic (Ericksen/Landau) and backflow terms.

    Everything in nematic.cpp:133-148 except the zeta terms, which
    active_force_dipolar already covers:

        sB   = 0.5*CC*term^2                                      (Landau)
        sF_e = 2*xi*((Qxx^2-1)*Hxx + Qxx*Qyx*Hyx)                 (flow alignment)
               + LL*(dyQxx^2 + dyQyx^2 - dxQxx^2 - dxQyx^2)       (Ericksen)
        sS_e = 2*xi*(Qyx*Qxx*Hxx + (Qyx^2-1)*Hyx)
               - 2*LL*(dxQxx*dyQxx + dxQyx*dyQyx)
        sA   = 2*(Qxx*Hyx - Qyx*Hxx)                              (antisymmetric)

        Sxx = sF_e + sB    Syy = -sF_e + sB
        Sxy = sS_e + sA    Syx =  sS_e - sA

    then E_i = d_j(S_ij) as at :230-235. Note the stress is deliberately
    NOT symmetric (sA enters Sxy and Syx with opposite signs), so the
    divergence has to be taken component-wise rather than via a symmetric
    shortcut.

    Without this term TauV + Tau + TauA cannot close the kinetic-energy
    budget: with backflow_on=True and xi=0.7 (as in the Large2048 runs) it
    is a leading contribution to the force, not a correction.
    """
    if not backflow_on:
        return np.zeros_like(Qxx), np.zeros_like(Qxx)

    Hxx, Hyx = molecular_field(Qxx, Qxy, Cp, Kp, h)
    dx_qxx, dy_qxx = grad2(Qxx, h)
    dx_qxy, dy_qxy = grad2(Qxy, h)
    term = 1.0 - Qxx**2 - Qxy**2

    sB = 0.5 * Cp * term**2
    sF = (2 * xi * ((Qxx**2 - 1.0) * Hxx + Qxx * Qxy * Hyx)
          + Kp * (dy_qxx**2 + dy_qxy**2 - dx_qxx**2 - dx_qxy**2))
    sS = (2 * xi * (Qxy * Qxx * Hxx + (Qxy**2 - 1.0) * Hyx)
          - 2 * Kp * (dx_qxx * dy_qxx + dx_qxy * dy_qxy))
    sA = 2 * (Qxx * Hyx - Qxy * Hxx)

    Sxx = sF + sB
    Syy = -sF + sB
    Sxy = sS + sA
    Syx = sS - sA

    dx_Sxx, _ = grad2(Sxx, h)
    _, dy_Sxy = grad2(Sxy, h)
    dx_Syx, _ = grad2(Syx, h)
    _, dy_Syy = grad2(Syy, h)
    return dx_Sxx + dy_Sxy, dx_Syx + dy_Syy


def friction_force(vx: np.ndarray, vy: np.ndarray, friction: float):
    """Substrate friction FR_i = -friction * u_i, a force density.

    nematic.cpp:279-280 subtracts friction*vx from the body force, and
    NematicFoam.C:108 applies the same drag implicitly. `friction` here must be
    the EFFECTIVE coefficient -- for some LB models the solver delivers only a
    fraction of the nominal one (archive_readers._LB_FORCE_SITES).

    Zero for friction = 0, so it costs nothing in the frictionless runs.
    """
    return -friction * vx, -friction * vy


def order_magnitude(Qxx: np.ndarray, Qxy: np.ndarray) -> np.ndarray:
    """Scalar order-parameter proxy |Q| = sqrt(Qxx^2 + Qxy^2) for spectra/PDFs."""
    return np.sqrt(Qxx**2 + Qxy**2)


# ---------------------------------------------------------------------------
# Isotropic Fourier spectra (replaces KE_2D.m / ORD_2D.m / ENS_2D.m)
# ---------------------------------------------------------------------------

def radial_spectrum_2d(fields, N: int, r: int = 3):
    """Isotropic shell-averaged 2D power spectrum.

    Vectorized equivalent of KE_2D.m (pass [U, V], vector -> factor 1/2) and
    ORD_2D.m / ENS_2D.m (pass a single scalar field). Uses the same
    anti-aliased shell-binning refinement as the original: each unit
    wavenumber cell is subdivided into an r x r grid, and each mode's energy
    is split r^2 ways across the shells its refined sub-points round to.

    Parameters
    ----------
    fields : ndarray or sequence of ndarray
        A single NxN scalar field, or a sequence of NxN component fields
        (e.g. [vx, vy]) for a vector quantity.
    N : int
        Grid size (fields are NxN).
    r : int
        Refinement degree (subcells per wavenumber cell).

    Returns
    -------
    EFk : ndarray, shape (Kmax+1,)
    K : ndarray, shape (Kmax+1,)
    """
    if isinstance(fields, np.ndarray):
        fields = [fields]

    hats = [np.fft.fft2(f) / N**2 for f in fields]
    if len(hats) == 1:
        En = (hats[0] * np.conj(hats[0])).real
    else:
        En = 0.5 * sum((hh * np.conj(hh)).real for hh in hats)

    Kmax = int(np.ceil(np.sqrt(2) * N / 2))
    EFk = np.zeros(Kmax + 1)

    # Matches MATLAB's WN = fftshift(-N/2:N/2-1), i.e. FFT frequency ordering.
    wn = np.fft.fftfreq(N) * N
    WNi, WNj = np.meshgrid(wn, wn, indexing="ij")

    h_r = 1.0 / r
    offsets = [
        (-0.5 + a * h_r + h_r / 2, -0.5 + b * h_r + h_r / 2)
        for a in range(r)
        for b in range(r)
    ]

    weight = En / r**2
    for dx_off, dy_off in offsets:
        shell = np.round(np.sqrt((WNi + dx_off) ** 2 + (WNj + dy_off) ** 2)).astype(int)
        shell = np.clip(shell, 0, Kmax)
        EFk += np.bincount(shell.ravel(), weights=weight.ravel(), minlength=Kmax + 1)[: Kmax + 1]

    K = np.arange(Kmax + 1)
    return EFk, K


def radial_cospectrum_2d(fields_a, fields_b, N: int, r: int = 3):
    """Isotropic shell-averaged CO-spectrum Re(a_hat* . b_hat).

    Same shell binning as radial_spectrum_2d (including the r x r
    anti-aliasing refinement), but for the cross term between two fields
    rather than the power of one. Unlike a power spectrum this is signed,
    which is the point: with a = velocity and b = a force, each shell is the
    rate at which that force does work on the flow at that scale -- positive
    for injection, negative for extraction.

    Normalised so that summing over all shells recovers the real-space mean:

        sum_k T(k) = mean(a . b)

    (Parseval, given the 1/N^2 in the transforms), so the curves integrate
    exactly to the scalar budget terms dissipation/activesource/elasticsource.

    No factor 1/2 here, unlike the vector branch of radial_spectrum_2d: the
    work is u.F, not half of it.
    """
    if isinstance(fields_a, np.ndarray):
        fields_a = [fields_a]
    if isinstance(fields_b, np.ndarray):
        fields_b = [fields_b]

    hats_a = [np.fft.fft2(f) / N**2 for f in fields_a]
    hats_b = [np.fft.fft2(f) / N**2 for f in fields_b]
    En = sum((np.conj(ha) * hb).real for ha, hb in zip(hats_a, hats_b))

    Kmax = int(np.ceil(np.sqrt(2) * N / 2))
    T = np.zeros(Kmax + 1)

    wn = np.fft.fftfreq(N) * N
    WNi, WNj = np.meshgrid(wn, wn, indexing="ij")

    h_r = 1.0 / r
    offsets = [
        (-0.5 + a * h_r + h_r / 2, -0.5 + b * h_r + h_r / 2)
        for a in range(r)
        for b in range(r)
    ]

    weight = En / r**2
    for dx_off, dy_off in offsets:
        shell = np.round(np.sqrt((WNi + dx_off) ** 2 + (WNj + dy_off) ** 2)).astype(int)
        shell = np.clip(shell, 0, Kmax)
        T += np.bincount(shell.ravel(), weights=weight.ravel(), minlength=Kmax + 1)[: Kmax + 1]

    return T, np.arange(Kmax + 1)


# ---------------------------------------------------------------------------
# Wavelet spectra and scale-to-scale transfer functions
# ---------------------------------------------------------------------------

def wavenumbers(S: int, h: float) -> np.ndarray:
    """Dimensional dyadic wavenumber kappa(s) = pi/h * 2^(1-s), s = 1..S."""
    return np.array([np.pi / h * 2 ** (1 - s) for s in range(1, S + 1)])


def wavelet_decompose(field: np.ndarray, S: int, wname: str = "db4"):
    """2D DWT detail coefficients at each scale, matching MATLAB's detcoef2 convention.

    Returns dict {s: (h, v, d)} for s = 1 (finest) .. S (coarsest), each a
    2D array of horizontal/vertical/diagonal detail coefficients.

    pywt.wavedec2 returns [cA_S, (cH_S,cV_S,cD_S), ..., (cH_1,cV_1,cD_1)]
    (coarsest first among the detail levels), the reverse of MATLAB's
    detcoef2(...,s) convention (s=1 finest) -- hence the index mapping below.

    pywt warns "Level value is too high" for level=S=log2(N) based on filter
    support, but with mode='periodization' (matching MATLAB's dwtmode('per'))
    decomposing all the way down to a 1x1 approximation is exact -- verified
    by round-trip reconstruction at NX=512, S=9 (max abs error ~2e-15).
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Level value of .* is too high")
        coeffs = pywt.wavedec2(field, wname, mode="periodization", level=S)
    return {s: coeffs[S - s + 1] for s in range(1, S + 1)}


def direction_averaged(details) -> np.ndarray:
    """Average of the (h, v, d) detail coefficients at one scale."""
    h, v, d = details
    return (h + v + d) / 3.0


def wavelet_local_spectrum(component_details, kappa_s: float, s: int, factor: float = 1.0):
    """Local wavelet energy spectrum at scale s for one field (possibly vector).

    component_details : sequence of (h, v, d) tuples, one per vector
        component (length 1 for a scalar field, 2 for velocity/order here).
    factor : 0.5 for kinetic-energy-like fields (velocity), 1.0 for scalar
        fields (vorticity, order parameter) -- matches E_u vs E_w/E_q in the
        original.
    """
    ndim_wavelet = 2
    fac = factor * 2 ** (-ndim_wavelet * s) / (kappa_s * np.log(2))
    total = None
    for h, v, d in component_details:
        term = h * h + v * v + d * d
        total = term if total is None else total + term
    return fac * total


def wavelet_transfer_flux(field_details, force_details, kappa_s: float, s: int):
    """Scale-local energy transfer function at scale s: fac * sum_comp sum_dir (field * force).

    Generalizes the original's triplicated TauV/Tau/TauA blocks into one
    function, called once per (field, force) pair:
        TauV = wavelet_transfer_flux(u_details, VC_details, kappa_s, s)   # viscous
        Tau  = wavelet_transfer_flux(u_details, CC_details, kappa_s, s)   # convective
        TauA = wavelet_transfer_flux(u_details, AC_details, kappa_s, s)   # active

    field_details, force_details : sequence of (h, v, d) tuples, one per
        vector component, for the velocity field and the force field
        respectively (both length 2 in 2D).

    Note: the original multiplied the convective/active terms by an extra
    factor of rho on top of CC/AC already carrying rho/zeta in their own
    definitions. That redundant factor is dropped here (harmless since
    rho=1 in this dataset, but avoids double-counting units going forward).
    """
    ndim_wavelet = 2
    fac = 2 ** (-ndim_wavelet * s) / (kappa_s * np.log(2))
    total = None
    for (fh, fv, fd), (gh, gv, gd) in zip(field_details, force_details):
        term = fh * gh + fv * gv + fd * gd
        total = term if total is None else total + term
    return fac * total


# ---------------------------------------------------------------------------
# Pipeline: process every snapshot and save results for plotting.py
# ---------------------------------------------------------------------------

def _pin_single_thread():
    """ProcessPoolExecutor initializer: pin this worker to one BLAS/OMP thread.

    Without this, each of the N worker processes spins up its own
    multi-threaded BLAS/FFT/pywt thread pool, oversubscribing the machine's
    cores by N x (threads-per-worker). Safe to set after numpy is already
    imported: OpenBLAS/MKL/numexpr read these env vars lazily, the first
    time they actually spin up a thread pool, not at import time -- and
    that first real computation happens after this initializer runs.
    """
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"


def _process_frame(i, path, lx, ly, S, kappa, mu, rho, zeta, h, wname, r, out_dir,
                   zeta2=0.0, Cp=1.0, Kp=0.2, xi=0.7, backflow_on=True,
                   fmt='massPy', rho_const=None, friction=0.0):
    """Process one frame end-to-end and write everything it computes to its
    own snapshot .npz (raw fields, per-frame Fourier spectra, scalar
    diagnostics, and per-scale wavelet arrays) -- nothing is shipped back
    through the Pool except the frame index, so a worker never has to
    pickle its 2D fields across the process boundary. plotting.py pools
    across frames at plot time (see plotting.load_combined), since that's
    the only place a combined view is actually needed.

    Module-level (picklable) so it can run in a worker process. Called via
    `_process_frame_wrapper` from `Pool.map`, one dict of these kwargs per
    frame.

    Opens its own archive from `path` rather than receiving `ar`/a
    FrameHolder -- archive/file handles don't pickle across process
    boundaries, and each frame's work here is otherwise fully independent
    of the others.
    """
    print(i, flush=True, end=" ")

    vx, vy, Qxx, Qxy, n = load_snapshot(path, fmt, i, lx, ly, rho_const)

    w = vorticity(vx, vy, h)
    strain = strain_rate(vx, vy, h)
    strain2 = strain_magnitude_sq(*strain)
    VCx, VCy = viscous_force(vx, vy, mu, h, strain=strain)
    CCx, CCy = convective_force(vx, vy, rho, h)
    ACx, ACy = active_force(Qxx, Qxy, zeta, h, zeta2=zeta2)
    ELx, ELy = elastic_backflow_force(Qxx, Qxy, Cp, Kp, xi, h, backflow_on)
    FRx, FRy = friction_force(vx, vy, friction)
    Qmag = order_magnitude(Qxx, Qxy)

    viscouswork = vx * VCx + vy * VCy
    kin = 0.5 * (vx**2 + vy**2)
    activework = vx * ACx + vy * ACy
    convective = vx * CCx + vy * CCy
    elasticwork = vx * ELx + vy * ELy
    frictionwork = vx * FRx + vy * FRy

    EFk, _ = radial_spectrum_2d([vx - vx.mean(), vy - vy.mean()], lx, r)
    EFw, _ = radial_spectrum_2d(w - w.mean(), lx, r)
    EFq, _ = radial_spectrum_2d(Qmag - Qmag.mean(), lx, r)

    # Isotropic power spectrum of each force term, so the scales at which
    # each one lives can be compared directly on one plot (fig 23). The mean
    # is removed as for the other spectra above -- for a stress divergence on
    # a periodic domain it is zero to round-off anyway. `total` is the sum of
    # the channels, which shows how much they cancel; it is not itself a
    # solver quantity (the solver's own force excludes the viscous term,
    # which is implicit in the LB collision). `fric` is identically zero for
    # friction = 0; the plots drop it then.
    force_terms = {
        "visc": (VCx, VCy),
        "conv": (CCx, CCy),
        "act": (ACx, ACy),
        "elas": (ELx, ELy),
        "fric": (FRx, FRy),
        "total": (VCx + CCx + ACx + ELx + FRx, VCy + CCy + ACy + ELy + FRy),
    }
    # Pressure gradient, p = cs2*n (LB ideal-gas EOS). Enters the balance as
    # -grad p, and together with the advective term forms the transfer flux
    # J = rho*(u.grad)u + grad p of Carenza et al. 2020 EPL 132 44003 eq (4).
    # p = cs2*n for the lattice formats. For OpenFOAM `n` is the constant rho
    # and p is a solved field, so this term is a constant -> zero gradient;
    # the pressure flux there is not recoverable from the density.
    CS2 = 1.0 / 3.0
    dpx, dpy = grad2(CS2 * n, h)

    # Contributions to dE/dt, i.e. with the sign each term carries on the RHS
    # of rho*du/dt = -grad p - rho*(u.grad)u + div(sigma). Note advection and
    # pressure flip sign relative to the raw force fields above, which is why
    # they get their own entry rather than reusing EW_force_conv.
    force_spectra = {}
    force_spectra["EW_force_advp"], _ = radial_cospectrum_2d(
        [vx, vy], [-(CCx + dpx), -(CCy + dpy)], lx, r)
    for _name, (_fx, _fy) in force_terms.items():
        force_spectra[f"EF_force_{_name}"], _ = radial_spectrum_2d(
            [_fx - _fx.mean(), _fy - _fy.mean()], lx, r)
        # Signed companion: the work each force does on the flow, per shell.
        # A power spectrum cannot distinguish injection from extraction (it is
        # a modulus squared); this can, and it sums over shells to the scalar
        # dissipation/activesource/elasticsource above.
        force_spectra[f"EW_force_{_name}"], _ = radial_cospectrum_2d(
            [vx, vy], [_fx, _fy], lx, r)

    d_vx = wavelet_decompose(vx, S, wname)
    d_vy = wavelet_decompose(vy, S, wname)
    d_w = wavelet_decompose(w, S, wname)
    d_Q = wavelet_decompose(Qmag, S, wname)
    d_VCx = wavelet_decompose(VCx, S, wname)
    d_VCy = wavelet_decompose(VCy, S, wname)
    d_CCx = wavelet_decompose(CCx, S, wname)
    d_CCy = wavelet_decompose(CCy, S, wname)
    d_ACx = wavelet_decompose(ACx, S, wname)
    d_ACy = wavelet_decompose(ACy, S, wname)
    d_ELx = wavelet_decompose(ELx, S, wname)
    d_ELy = wavelet_decompose(ELy, S, wname)

    snap = {
        "vx": vx,
        "w": w,
        "Qmag": Qmag,
        # float32: only ever histogrammed (fig 21), so full precision would
        # just double the ~2 GB this field costs across a 121-frame run.
        "strain2": strain2.astype(np.float32),
        "EFk": EFk,
        "EFw": EFw,
        "EFq": EFq,
        "dissipation": -np.mean(viscouswork),
        "enstrophy": np.mean(w**2),
        "strain2_mean": np.mean(strain2),
        "kinenergy": np.mean(kin),
        "convectivework": np.mean(convective),
        "activesource": np.mean(activework),
        "elasticsource": np.mean(elasticwork),
        # positive, like `dissipation`: the rate friction removes energy
        "frictiondissipation": -np.mean(frictionwork),
        "pressurework": -np.mean(vx * dpx + vy * dpy),
        **force_spectra,
    }
    for s in range(1, S + 1):
        kap_s = kappa[s - 1]

        Eu = wavelet_local_spectrum([d_vx[s], d_vy[s]], kap_s, s, factor=0.5)
        Ew = wavelet_local_spectrum([d_w[s]], kap_s, s, factor=1.0)
        Eq = wavelet_local_spectrum([d_Q[s]], kap_s, s, factor=1.0)

        uwave_da = direction_averaged(d_vx[s])
        omegawave_da = direction_averaged(d_w[s])
        qwave_da = direction_averaged(d_Q[s])

        TauV = wavelet_transfer_flux([d_vx[s], d_vy[s]], [d_VCx[s], d_VCy[s]], kap_s, s)
        Tau = wavelet_transfer_flux([d_vx[s], d_vy[s]], [d_CCx[s], d_CCy[s]], kap_s, s)
        TauA = wavelet_transfer_flux([d_vx[s], d_vy[s]], [d_ACx[s], d_ACy[s]], kap_s, s)
        TauE = wavelet_transfer_flux([d_vx[s], d_vy[s]], [d_ELx[s], d_ELy[s]], kap_s, s)
        # FR = -friction*u and the DWT is linear, so FR's details are
        # -friction times u's -- no extra decompositions needed.
        TauF = -friction * wavelet_transfer_flux([d_vx[s], d_vy[s]], [d_vx[s], d_vy[s]], kap_s, s)

        snap[f"E_u_scale{s}"] = Eu
        snap[f"E_w_scale{s}"] = Ew
        snap[f"E_q_scale{s}"] = Eq
        snap[f"uwave_scale{s}"] = uwave_da
        snap[f"omegawave_scale{s}"] = omegawave_da
        snap[f"qwave_scale{s}"] = qwave_da
        snap[f"TauV_scale{s}"] = TauV
        snap[f"Tau_scale{s}"] = Tau
        snap[f"TauA_scale{s}"] = TauA
        snap[f"TauE_scale{s}"] = TauE
        snap[f"TauF_scale{s}"] = TauF

    np.savez_compressed(os.path.join(out_dir, _snap_name(i)), **snap)
    return i


def _process_frame_wrapper(argdict):
    """Pool.map worker entry point: unpack one dict of kwargs into _process_frame.

    Catches per-frame failures and returns None instead of propagating, so one
    unreadable frame doesn't abort the whole Pool. This is not hypothetical:
    zD0.0-zQ0.1.dat diverged at step ~125600 and every frame from 1257 on holds
    nothing but `nan`/`-nan`, which Python's json rejects outright (it accepts
    NaN/Infinity, not the lowercase C++ spelling), so massPy raises
    JSONDecodeError and the previous version took the entire five-archive run
    down with it.

    run_analysis reports what was skipped, and raises if *every* frame failed
    -- otherwise a genuine bug in _process_frame would be silently swallowed
    and look like an empty run.
    """
    i = argdict.get("i")
    try:
        return _process_frame(**argdict)
    except Exception as exc:
        print(f"\n  frame {i} SKIPPED: {type(exc).__name__}: {exc}", flush=True)
        return None


def run_analysis(
    path: str,
    out_dir: str,
    wname: str = "db4",
    r: int = 3,
    frame_stride: int = 10,
    max_workers: int = None,
    starti: int = 0,
    clear: bool = False,
):
    """Run the full per-snapshot analysis and write one self-contained .npz
    per frame, plus a small meta.npz of the physical constants shared by
    every frame (kappa/K/length/h/mu/rho/Gamma/Kp -- identical for every
    frame, so written once here rather than duplicated per-snapshot).

    There's no combined.npz: each frame is processed independently in its
    own worker process (see _process_frame) and writes everything it
    computes straight to its own snapshot_<i>.npz, so nothing is shipped
    back through the Pool except the frame index -- a worker never has to
    pickle its 2D fields across the process boundary. plotting.py pools
    across frames at plot time (see plotting.load_combined), since that's
    the only place a combined view is actually needed.

    wname/r are analysis choices (wavelet family, spectral shell refinement),
    not simulation outputs, so they stay as arguments here rather than being
    pulled off the archive. frame_stride=10 keeps the original's snapshot
    subsampling (every 10th frame) as the default; pass 1 to use every frame.

    clear=True deletes out_dir outright (everything in it, plots included)
    and recreates it empty, so a run with a different starti/frame_stride
    (or an older snapshot schema) can't leave orphans behind for
    load_combined to pick up. Off by default -- it's destructive, and with
    clear=False any frame whose snapshot_<i>.npz is already on disk is
    skipped instead of recomputed, so the run resumes an interrupted
    analysis and a fully-analysed directory falls straight through to the
    plotting step in __main__.

    Frames are fully independent, so they're farmed out across processes
    with `multiprocessing.Pool.map` (max_workers=None uses all available
    cores). Each worker opens its own archive from `path` (archive handles
    don't pickle).

    Returns the list of frame indices processed.
    """
    print(path)
    info = _open_run(path)
    fmt = info['fmt']
    lx, ly = info['lx'], info['ly']
    P = model_params(info)
    print(f"  [{fmt}] Lx={lx} Ly={ly} h={P['h']:g} nu={P['nu']:g} ({P['nu_convention']})"
          f" mu={P['mu']:g} zeta={P['zeta']:g} zeta2={P['zeta2']:g} friction={P['friction']:g}")

    rho, nu, mu = P['rho'], P['nu'], P['mu']
    Kp, Cp, xi = P['Kp'], P['Cp'], P['xi']
    Gamma, backflow_on = P['Gamma'], P['backflow_on']
    zeta, zeta2 = P['zeta'], P['zeta2']
    # The forces are built with the coefficients the solver actually delivers,
    # which for some LB models is a fraction of the nominal one (e.g. the plain
    # `nematic` model puts zeta2 and friction only in the collision source, so
    # they act at (1 - 1/(2 tau)) strength). zeta2/friction stay nominal in
    # meta.npz since they name the run; *_eff are what went into the forces.
    zeta2_eff = zeta2 * P['zeta2_factor']
    friction = P['friction']
    friction_eff = friction * P['friction_factor']
    print(f"  forcing: {P['forcing_note']} -> zeta2_eff={zeta2_eff:g} friction_eff={friction_eff:g}")
    if P['afriction']:
        print(f"  WARNING: afriction={P['afriction']:g} is not modelled -- the budget "
              "will be missing the anisotropic drag")
    tau = info['params'].get('tau', info['params'].get('tau_liquid'))

    # The grid spacing the SOLVER's own derivatives use -- not a free choice.
    #
    # The C++ solver differences over lattice cells (dx = 1, compressiblemass
    # src/lb.hpp:85) and every material parameter it carries is lattice-valued,
    # so h = 1 there. Dividing derivatives by some other h while leaving those
    # parameters alone mixes unit systems, and because the force terms carry
    # different numbers of derivatives (1 active, 2 viscous, 3 elastic) each
    # picks up a different power of 1/h, which no rescaling can repair: with
    # h = length/3 = 0.149 the elastic force came out 285x = 1/h^3 too large
    # and only 0.68 correlated with the solver's own stored FFx array.
    #
    # The Julia solver divides its stencils by dx explicitly
    # (nematic-phaseboundary.jl:191) and the OpenFOAM mesh is physical, so for
    # those h is the archive's own spacing. model_params returns it.
    h = P['h']

    # `length` is kept purely as a normalisation constant for the plots (the
    # nematic correlation length sqrt(LL/CC)), which is all the original MATLAB
    # used it for downstream.
    Ap = Cp
    length = np.sqrt(Kp / Ap) if Ap else 1.0

    # Leftovers from an earlier run are not harmless: load_combined globs
    # every snapshot_*.npz in out_dir, so a stale file whose frame index
    # this run doesn't revisit survives and gets pooled in alongside the
    # new ones. If it was written by an older schema, that surfaces as a
    # KeyError on whichever key the loader happens to touch first.
    if clear and os.path.isdir(out_dir):
        n = len(os.listdir(out_dir))
        shutil.rmtree(out_dir)
        print(f"cleared {out_dir} ({n} entries removed)")

    os.makedirs(out_dir, exist_ok=True)

    S = int(np.floor(np.log2(lx)))
    kappa = wavenumbers(S, h)
    Kmax = int(np.ceil(np.sqrt(2) * lx / 2))
    K = np.arange(Kmax + 1)

    # zeta/zeta2 in particular: the Large2048 runs differ *only* in zeta2, so
    # without them on disk an output directory is self-describing by name alone.
    np.savez(
        os.path.join(out_dir, "meta.npz"),
        kappa=kappa, K=K, S=S, length=length, h=h, LX=lx, LY=ly,
        mu=mu, rho=rho, Gamma=Gamma, Kp=Kp,
        nu=nu, tau=tau if tau is not None else np.nan,
        Cp=Cp, xi=xi, zeta=zeta, zeta2=zeta2,
        zeta2_eff=zeta2_eff, friction=friction, friction_eff=friction_eff,
        forcing_note=P['forcing_note'],
        backflow_on=backflow_on, fmt=fmt, dx=h,
        nu_convention=P['nu_convention'],
    )

    # Frame keys come from the adapter: indices for the massPy formats, step
    # numbers for jld2, time-directory names for OpenFOAM. `starti` counts
    # FRAMES, not solver steps, and the archives differ wildly in length
    # (Large2048 1501, ns2048 181, the jld2 runs ~10), so an out-of-range
    # starti would silently look like "no data" rather than a bad argument.
    frames = info['frames']
    if starti >= len(frames):
        print(f"  starti={starti} >= {len(frames)} frames; using 0")
        starti = 0
    frame_indices = frames[starti::frame_stride]

    # With clear=False the directory keeps whatever a previous run wrote, so
    # any frame that already has its snapshot .npz is skipped rather than
    # recomputed -- re-running the same (starti, frame_stride) after e.g. a
    # walltime kill picks up where it left off, and re-running a finished
    # analysis costs nothing but the plots at the end. clear=True has just
    # wiped out_dir, so nothing is skipped there.
    if not clear:
        todo = [
            i for i in frame_indices
            if not os.path.exists(os.path.join(out_dir, _snap_name(i)))
        ]
        nskip = len(frame_indices) - len(todo)
        if nskip:
            print(f"skipping {nskip}/{len(frame_indices)} frames already analysed in {out_dir}")
        frame_indices = todo

    if not frame_indices:
        print(f"nothing to analyse in {out_dir}")
        return []

    argdicts = [
        dict(
            i=i, path=path, lx=lx, ly=ly, S=S, kappa=kappa,
            mu=mu, rho=rho, zeta=zeta, h=h,
            wname=wname, r=r, out_dir=out_dir,
            zeta2=zeta2_eff, Cp=Cp, Kp=Kp, xi=xi, backflow_on=backflow_on,
            fmt=fmt, rho_const=info['rho_const'], friction=friction_eff,
        )
        for i in frame_indices
    ]

    ctx = _multiprocessing.get_context("spawn")
    with ctx.Pool(max_workers, initializer=_pin_single_thread) as pool:
        results = pool.map(_process_frame_wrapper, argdicts)

    done = [i for i in results if i is not None]
    failed = [a["i"] for a, res in zip(argdicts, results) if res is None]
    if failed and not done:
        raise RuntimeError(
            f"every one of the {len(failed)} frames failed for {path} -- this is a "
            "bug or an unreadable archive, not a few bad frames; see the "
            "per-frame messages above")
    if failed:
        shown = ", ".join(str(i) for i in failed[:10])
        more = f" (+{len(failed) - 10} more)" if len(failed) > 10 else ""
        print(f"\n  {len(failed)}/{len(argdicts)} frames failed and were skipped: "
              f"{shown}{more}")

    print(f"wrote {len(done)} snapshot files to {out_dir}")
    return done

if __name__ == '__main__':

    starti = 300
    stride = 10
    clear = False

    print('hello :-)')
    ncpu = max(int(os.environ['SLURM_CPUS_PER_TASK']), 1)

    #paths = ['/lustre/astro/chrkold/Bachelor/TestSimulation/Large2048/zD0.0-zQ0.2.dat']
    #outs = ['/lustre/astro/rsx187/isolinescalingdata/energy_transfer/test']

    #paths = glob.glob('/lustre/astro/chrkold/Bachelor/TestSimulation/Large2048/*.dat')
    #paths = glob.glob('/lustre/astro/chrkold/Bachelor/TestSimulation/Large2048/DipolarData/*.dat')
    #outs = ["/lustre/astro/rsx187/isolinescalingdata/energy_transfer/" + p.split('/')[-1] for p in paths]


    #starti = 1
    #stride = 1
    #paths = glob.glob('/lustre/astro/kpr279/nematic_simulation/ns2048/*/*_0')
    #outs = ["/lustre/astro/rsx187/isolinescalingdata/energy_transfer/nematic/" + p.split('/')[-1] for p in paths]

    #starti = 100
    #stride = 20
    #paths = glob.glob('/lustre/astro/rsx187/LBM_Nematic_SU/nematic/quadrupolar/test_fine/*')
    #outs = ["/lustre/astro/rsx187/isolinescalingdata/energy_transfer/quadrupolar_julia_testfine/" + p.split('/')[-1] for p in paths]

    starti = 4
    stride = 2
    paths = glob.glob('/lustre/astro/rsx187/activenematic/openfoam/box_quad/box_*')
    outs = ["/lustre/astro/rsx187/isolinescalingdata/energy_transfer/quadrupolar_openfoam/" + p.split('/')[-1] for p in paths]


    print(f'in paths are:')
    [print(p) for p in paths]

    print('starting loop over paths')
    # One bad archive must not take the rest of the sweep with it: zQ0.1
    # diverged into all-NaN frames and killed a five-archive run outright.
    # glob() order isn't stable either, so which paths get lost is arbitrary.
    ok, bad = [], []
    for path, o in zip(paths, outs):
        try:
            run_analysis(path, o, max_workers=ncpu, frame_stride=stride, starti=starti, clear=clear)
            pet.make_all_plots(o, o)
            ok.append(path)
        except Exception:
            traceback.print_exc()
            print(f'\n!! FAILED, continuing with the next path: {path}\n', flush=True)
            bad.append(path)

    print('\n==== summary ====')
    for p in ok:
        print(f'  ok     {p}')
    for p in bad:
        print(f'  FAILED {p}')
    if bad:
        # Exit non-zero so the slurm job is visibly a partial failure rather
        # than looking clean in the queue history.
        sys.exit(f'{len(bad)}/{len(paths)} paths failed')