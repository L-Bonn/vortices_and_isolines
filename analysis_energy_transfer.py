"""Analysis functions for 2D active-nematic turbulence postprocessing.

Python port of scripts/postproc_2Dv4_{lowac,highac}.m and their helper
functions (KE_2D.m, ORD_2D.m). ENS_2D.m was dropped: it duplicated ORD_2D.m
and was never actually called by either MATLAB driver script.

The two MATLAB drivers differed only in the value of `zeta`, the snapshot
time window, and cosmetic plot details -- there is no functional divergence,
so this module merges them into a single config-driven pipeline. Passing
zeta=0 recovers the "low activity" case naturally (the active force falls
out of the equations on its own), rather than the original's approach of
hardcoding the active force to zero.

Run `run_analysis(params)` to process all snapshots and write the .npz
outputs consumed by plotting.py.
"""

import os
import sys
import warnings
import multiprocessing as _multiprocessing

import numpy as np
import pywt
sys.path.append('/groups/astro/rsx187/massPy')
import massPy as mp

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


def load_snapshot(ar, i: int, lx, ly):
    """Read frame `i` from the archive and return (vx, vy, Qxx, Qxy) as NX x NY arrays.

    Qxy is massPy's Qyx (the tensor is symmetric, Qxy == Qyx).

    Attribute names below (QQxx/QQyx/vx/vy) match the massPy Frame
    convention -- verify once massPy is installed and adjust if different.
    """
    frame = ar._read_frame(i)

    Qxx, Qyx = frame.QQxx.reshape(lx, ly), frame.QQyx.reshape(lx, ly)
    vx, vy = mp.base_modules.flow.velocity(frame.ff, lx, ly)
    return vx, vy, Qxx, Qyx


# ---------------------------------------------------------------------------
# Spatial derivatives, forces, and derived fields
# ---------------------------------------------------------------------------

def grad2(f: np.ndarray, h: float):
    """(df/dx, df/dy) via central differences, matching MATLAB's gradient(F,h).

    Convention: axis 0 of f is "y" (rows), axis 1 is "x" (columns) -- matching
    how the original script builds its grids (meshgrid + transpose(reshape(...))).
    Kept as plain non-periodic edge-corrected differences (not periodic/
    spectral derivatives) so results are directly comparable to the MATLAB
    reference output.
    """
    dfdx = np.gradient(f, h, axis=1)
    dfdy = np.gradient(f, h, axis=0)
    return dfdx, dfdy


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


def viscous_force(vx: np.ndarray, vy: np.ndarray, mu: float, h: float):
    """Divergence of the viscous stress tensor, d_j(2*mu*S_ij)."""
    Sxx, Sxy, Syy = strain_rate(vx, vy, h)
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


def active_force(Qxx: np.ndarray, Qxy: np.ndarray, zeta: float, h: float):
    """Active force AC_i = -zeta * d_j(Q_ij), using Qyy = -Qxx (2D, traceless).

    AC_x = -zeta * (dQxx/dx + dQxy/dy)
    AC_y = -zeta * (dQxy/dx - dQxx/dy)

    Computed unconditionally (no special-casing on zeta), so zeta=0
    naturally recovers the passive case instead of the force being
    hardcoded to zero.
    """
    dx_qxx, dy_qxx = grad2(Qxx, h)
    dx_qxy, dy_qxy = grad2(Qxy, h)
    ACx = -zeta * (dx_qxx + dy_qxy)
    ACy = -zeta * (dx_qxy - dy_qxx)
    return ACx, ACy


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


def _process_frame(i, path, lx, ly, S, kappa, mu, rho, zeta, h, wname, r, out_dir):
    """Process one frame end-to-end and write its per-snapshot .npz.

    Module-level (picklable) so it can run in a worker process. Called via
    `_process_frame_wrapper` from `Pool.map`, one dict of these kwargs per
    frame.

    Opens its own archive from `path` rather than receiving `ar`/a
    FrameHolder -- archive/file handles don't pickle across process
    boundaries, and each frame's work here is otherwise fully independent
    of the others.

    Returns a lightweight summary (scalars, the raw fields needed for
    Ustack/Wstack/Qstack, and per-scale raveled arrays) for the main
    process to fold into the time-stacked combined outputs.
    """
    print(i, flush=True, end=" ")
    ar = mp.archive.loadarchive(path)
    vx, vy, Qxx, Qxy = load_snapshot(ar, i, lx, ly)

    w = vorticity(vx, vy, h)
    VCx, VCy = viscous_force(vx, vy, mu, h)
    CCx, CCy = convective_force(vx, vy, rho, h)
    ACx, ACy = active_force(Qxx, Qxy, zeta, h)
    Qmag = order_magnitude(Qxx, Qxy)

    viscouswork = vx * VCx + vy * VCy
    kin = 0.5 * (vx**2 + vy**2)
    activework = vx * ACx + vy * ACy
    convective = vx * CCx + vy * CCy

    EFk, K = radial_spectrum_2d([vx - vx.mean(), vy - vy.mean()], lx, r)
    EFw, _ = radial_spectrum_2d(w - w.mean(), lx, r)
    EFq, _ = radial_spectrum_2d(Qmag - Qmag.mean(), lx, r)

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

    snap = {}
    per_scale = {}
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

        snap[f"E_u_scale{s}"] = Eu
        snap[f"E_w_scale{s}"] = Ew
        snap[f"E_q_scale{s}"] = Eq
        snap[f"uwave_scale{s}"] = uwave_da
        snap[f"omegawave_scale{s}"] = omegawave_da
        snap[f"qwave_scale{s}"] = qwave_da
        snap[f"TauV_scale{s}"] = TauV
        snap[f"Tau_scale{s}"] = Tau
        snap[f"TauA_scale{s}"] = TauA

        per_scale[s] = (
            Eu.ravel(), Ew.ravel(), Eq.ravel(),
            uwave_da.ravel(), omegawave_da.ravel(), qwave_da.ravel(),
            TauV.ravel(), Tau.ravel(), TauA.ravel(),
        )

    np.savez_compressed(os.path.join(out_dir, f"snapshot_{int(i):06d}.npz"), **snap)

    return {
        "i": i,
        "dissipation": -np.mean(viscouswork),
        "enstrophy": np.mean(w**2),
        "kinenergy": np.mean(kin),
        "convectivework": np.mean(convective),
        "activesource": np.mean(activework),
        "vx": vx,
        "w": w,
        "Qmag": Qmag,
        "EFk": EFk,
        "EFw": EFw,
        "EFq": EFq,
        "K": K,
        "per_scale": per_scale,
    }


def _process_frame_wrapper(argdict):
    """Pool.map worker entry point: unpack one dict of kwargs into _process_frame."""
    return _process_frame(**argdict)


def run_analysis(
    path: str,
    out_dir: str,
    wname: str = "db4",
    r: int = 3,
    frame_stride: int = 10,
    max_workers: int = None,
    starti: int = 0
):
    """Run the full per-snapshot + time-stacked analysis and write .npz outputs.

    Mirrors the original MATLAB driver's structure:
      - per snapshot: forces/derived fields, spatial averages, Fourier
        spectra, wavelet local spectra + transfer fluxes -> one .npz per
        snapshot (per-scale arrays have different lengths, so each scale
        gets its own key rather than one ragged array)
      - after the loop: time-stacked combined arrays -> one combined .npz

    plotting.py reads these outputs (histograms/PDFs/contours are computed
    there, on the raw data saved here, since they only ever feed a plot).

    wname/r are analysis choices (wavelet family, spectral shell refinement),
    not simulation outputs, so they stay as arguments here rather than being
    pulled off the archive. frame_stride=10 keeps the original's snapshot
    subsampling (every 10th frame) as the default; pass 1 to use every frame.

    Frames are fully independent, so they're farmed out across processes
    with `multiprocessing.Pool.map` (max_workers=None uses all available
    cores; `.map` preserves input order, so results come back already in
    chronological frame order). Each worker opens its own archive from
    `path` (archive handles don't pickle) and writes its own snapshot .npz
    directly; only lightweight summaries come back to this process to
    build the time-stacked outputs.

    Returns the combined dict that was also written to combined.npz.
    """
    print(path)
    ar = mp.archive.loadarchive(path)
    lx, ly = ar.LX, ar.LY
    params = ar.__dict__

    mu = 1#_get_attr(ar, "mu") #what is mu - viscosity we can make it from tau
    rho  = params['rho']
    Kp = params['LL']
    Gamma = params['Gamma']
    #Ap = _get_attr(ar, "Ap", "A")
    Ap = 1
    #Bp = _get_attr(ar, "Bp", "B")
    Cp = params['CC']
    zeta = params['zeta']

    # Only `length` (= length_2 in the original MATLAB) is actually used
    # downstream, for h/L. The original also derives time_1/length_1/
    # vel_scale_21 from zeta, but those only ever feed a provisional
    # vel_scale that gets overwritten later from the measured kinetic
    # energy -- dropped here so zeta=0 (passive case) doesn't hit a
    # divide-by-zero for no reason.
    length = np.sqrt(Kp / Ap)
    h = length / 3

    os.makedirs(out_dir, exist_ok=True)

    S = int(np.floor(np.log2(lx)))
    kappa = wavenumbers(S, h)
    scales = range(1, S + 1)

    frame_indices = list(range(starti, ar.num_frames, frame_stride))

    argdicts = [
        dict(
            i=i, path=path, lx=lx, ly=ly, S=S, kappa=kappa,
            mu=mu, rho=rho, zeta=zeta, h=h,
            wname=wname, r=r, out_dir=out_dir,
        )
        for i in frame_indices
    ]

    ctx = _multiprocessing.get_context("spawn")
    with ctx.Pool(max_workers, initializer=_pin_single_thread) as pool:
        results = pool.map(_process_frame_wrapper, argdicts)

    K = results[0]["K"]

    combined = {
        "K": K,
        "kappa": kappa,
        "EFk_mean": np.mean([res["EFk"] for res in results], axis=0),
        "EFw_mean": np.mean([res["EFw"] for res in results], axis=0),
        "EFq_mean": np.mean([res["EFq"] for res in results], axis=0),
        "dissipation": np.array([res["dissipation"] for res in results]),
        "enstrophy": np.array([res["enstrophy"] for res in results]),
        "kinenergy": np.array([res["kinenergy"] for res in results]),
        "convectivework": np.array([res["convectivework"] for res in results]),
        "activesource": np.array([res["activesource"] for res in results]),
        "Ustack": np.stack([res["vx"] for res in results]),
        "Wstack": np.stack([res["w"] for res in results]),
        "Qstack": np.stack([res["Qmag"] for res in results]),
    }
    for s in scales:
        combined[f"E_u_scale{s}"] = np.concatenate([res["per_scale"][s][0] for res in results])
        combined[f"E_w_scale{s}"] = np.concatenate([res["per_scale"][s][1] for res in results])
        combined[f"E_q_scale{s}"] = np.concatenate([res["per_scale"][s][2] for res in results])
        combined[f"uwave_scale{s}"] = np.concatenate([res["per_scale"][s][3] for res in results])
        combined[f"omegawave_scale{s}"] = np.concatenate([res["per_scale"][s][4] for res in results])
        combined[f"qwave_scale{s}"] = np.concatenate([res["per_scale"][s][5] for res in results])
        combined[f"TauV_scale{s}"] = np.concatenate([res["per_scale"][s][6] for res in results])
        combined[f"Tau_scale{s}"] = np.concatenate([res["per_scale"][s][7] for res in results])
        combined[f"TauA_scale{s}"] = np.concatenate([res["per_scale"][s][8] for res in results])

    np.savez_compressed(os.path.join(out_dir, "combined.npz"), **combined)
    return combined

if __name__ == '__main__':


    starti = 1000
    stride = 10

    print('hello :-)')
    ncpu = max(int(os.environ['SLURM_CPUS_PER_TASK']), 1)

    paths = ['/lustre/astro/chrkold/Bachelor/TestSimulation/Large2048/zD0.0-zQ0.2.dat']
    outs = ['/lustre/astro/rsx187/isolinescalingdata/energy_transfer/test']
    
    print(f'in paths are:')
    [print(p) for p in paths]

    print('starting loop over paths')
    for path, o in zip(paths, outs):
        run_analysis(path, o, max_workers=ncpu, frame_stride=stride, starti=starti)