"""Per-run field statistics for active-nematic simulation archives.

Writes one pickled dict with, for every archive and every frame read, the
spatial min/max/mean/std of kinetic energy, density, velocity magnitude and
Mach number -- plus the same four statistics pooled over all frames, and the
per-frame Reynolds number Re = Vrms*L/nu with its ingredients.

Four archive formats are supported, detected per archive (see _detect_format):

    massPy      frame*.json    C++ LB (chrkold Large2048), lattice units
    massPynpz   frame*.npz     same solver, npz output (kpr279 ns2048)
    jld2        data_*.jld2    Julia LBM (LBM_Nematic_SU), HDF5 via h5py
    openfoam    time dirs      OpenFOAM case, ascii fields, physical units

Geometry and spacing are read from each archive every time it is opened --
Lx, Ly and dx are properties of a run, not of a format. dx is 1 only for the
two lattice formats; the Julia tree holds runs at both dx=1 and dx=0.5, and
the OpenFOAM meshes are in physical units. Lengths from the autocorrelation
come out in cells and are multiplied by dx before Re is formed, so Re is
dimensionless in every format.

Two quantities are necessarily format-dependent:

  * nu is kinematic, but its convention is not universal. massPy/massPynpz use
    cs2*tau (the solver is trapezoidal -- measured three ways), the Julia runs
    default to cs2*(tau_liquid-1/2) (--jld2-nu switches), and OpenFOAM states
    nu outright in constant/transportProperties. Each run records which it
    used in `nu_convention`.
  * Ma is nan for OpenFOAM: it is incompressible, so there is no speed of
    sound, and a fabricated number would sit next to the lattice runs where Ma
    is the main health check. Its density is likewise the case constant rho.

Motivation: `zD0.0-zQ0.1.dat` diverged at step ~125600 (every field NaN from
125700 on) and the run had been at Mach ~1 with the density down to a quarter
of its mean for tens of thousands of steps beforehand. These are the numbers
that show whether a run is inside the weakly-compressible regime the lattice
Boltzmann scheme requires (Ma << 1, n ~ const), so they are worth having for
every run rather than spot-checked by hand.

Frames that cannot be read (e.g. JSON holding bare `nan`/`-nan` tokens, which
Python's json rejects) and frames that parse but contain non-finite values are
recorded in `failed_frames` / `nonfinite_frames` rather than aborting the run.

Usage
-----
    python run_stats.py [--stride N] [--starti N] [--out PATH] [--workers N]
                        [--glob PATTERN] [--jld2-nu half|full] [--nu VALUE]

Cost varies by format: a massPy frame is ~540 MB of JSON (~30-60 s), an
OpenFOAM field parses in ~0.5 s, and a jld2 frame is near-instant. Run the
large sweeps through run_run_stats.sh, or pass a coarse --stride for a look.
"""

import os
import sys
import glob
import pickle
import argparse
import multiprocessing as _multiprocessing

import numpy as np

# The archive adapters live in archive_readers so that this script and
# analysis_energy_transfer read the same four formats through one copy.
from archive_readers import (CS, FORMATS, _detect_format, _open_run,
                             _read_frame_fields, _of_field, model_params)

# ---------------------------------------------------------------------------
# What to run on -- edit this block
# ---------------------------------------------------------------------------
# Each dataset carries its own starti/stride, because the right values differ by
# an order of magnitude between them (Large2048 has 1501 frames, ns2048 181, the
# OpenFOAM cases 11-201, the jld2 runs ~10) and a starti left over from another
# dataset just falls back to 0 with a warning. The LAST uncommented block wins;
# --starti/--stride on the command line override it.

# C++ LB, Large2048 quadrupolar sweep (.json frames)
DEFAULT_GLOB   = '/lustre/astro/chrkold/Bachelor/TestSimulation/Large2048/*.dat'
DEFAULT_OUT    = '/lustre/astro/rsx187/isolinescalingdata/energy_transfer/run_stats.pickle'
DEFAULT_STARTI = 300
DEFAULT_STRIDE = 10

# C++ LB, ns2048 dipolar sweep (.npz frames)
#DEFAULT_GLOB   = '/lustre/astro/kpr279/nematic_simulation/ns2048/*/*_0'
#DEFAULT_OUT    = '/lustre/astro/rsx187/isolinescalingdata/energy_transfer/nem_run_stats.pickle'
#DEFAULT_STARTI = 0
#DEFAULT_STRIDE = 10

# Julia LBM (.jld2) -- only ~10 frames per run, so take them all
DEFAULT_GLOB   = '/lustre/astro/rsx187/LBM_Nematic_SU/nematic/quadrupolar/test_fine/*'
DEFAULT_OUT    = '/lustre/astro/rsx187/isolinescalingdata/energy_transfer/run_stats_julia_test_fine.pickle'
DEFAULT_STARTI = 0
DEFAULT_STRIDE = 1

# OpenFOAM cases. Match box_* rather than *: the case directory also holds
# cases.txt, logs/, submit_array.sh and videos/, which are not archives and
# turn into a screenful of "not a recognised archive" failures.
DEFAULT_GLOB   = '/lustre/astro/rsx187/activenematic/openfoam/box_quad/box_*'
DEFAULT_OUT    = '/lustre/astro/rsx187/isolinescalingdata/energy_transfer/run_stats_quadrupolar_openfoam.pickle'
DEFAULT_STARTI = 1
DEFAULT_STRIDE = 20


# Quantities are stored under these names; KE comes in two flavours because
# both are in use elsewhere and guessing which one is meant invites silent
# factor-of-rho errors.
QUANTITIES = ('KE', 'KE_specific', 'density', 'velocity', 'Ma')
# Domain aggregates: one value per frame, not a field, so their statistics are
# over time. Re = Vrms*L/nu; two length scales are reported (see _length_scales)
# and Re/Re_zero are built from L_spec/L_zero respectively.
DERIVED = ('Vrms', 'L_int', 'L_zero', 'L_spec', 'Re', 'Re_zero', 'Re_spec')


def _pin_single_thread():
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"


def _frame_fields(path, fmt, key, lx, ly, cs, rho_const):
    """({KE, KE_specific, density, |v|, Ma} as flat arrays, vx2d, vy2d, mask)."""
    # Q is read too (analysis_energy_transfer needs it); unused here.
    vx, vy, n, mask, _Qxx, _Qxy = _read_frame_fields(path, fmt, key, lx, ly, rho_const)
    vmag = np.sqrt(vx.ravel()**2 + vy.ravel()**2)
    ke_spec = 0.5 * vmag**2
    fields = {
        'KE': n * ke_spec,          # energy density, matches nematic.cpp:253
        'KE_specific': ke_spec,     # per unit mass
        'density': n,
        'velocity': vmag,
        # Incompressible formats have no speed of sound, so Ma is nan rather
        # than a fabricated number sitting next to the lattice runs where Ma is
        # the main health check.
        'Ma': vmag / cs if cs else np.full_like(vmag, np.nan),
    }
    return fields, vx, vy, mask


def _velocity_correlation(vx, vy):
    """Velocity autocorrelation and the correlation length, from one frame.

    Returns (C, L_int, L_zero, L_spec) where C is the radially averaged,
    normalised two-point velocity autocorrelation

        C(r) = < v(x) . v(x+r) > / < |v|^2 >

    averaged over x and over the directions of r, for integer separations
    r = 0 .. N/2 in lattice cells. The mean flow is removed first (the k=0
    mode is zeroed), so C is the correlation of the fluctuations.

    L_int  -- THE correlation length: the trapezoidal integral of C(r) out to
              its first zero crossing r0.  The integral is cut
              at the zero rather than run over the whole box because on a
              periodic domain C oscillates about zero afterwards and the full
              integral of a zero-mean field tends to cancel to ~0, which is an
              artifact of the box, not a length.
    L_zero -- the first zero crossing r0 itself.
    L_spec -- a spectral cross-check, N * sum E_k / sum k E_k (the mean
              wavelength, the "typical flow scale" l_v of Carenza et al. 2020
              EPL 132 44003). Reported because it is exact for a single mode
              and so validates the transform, but it is NOT the correlation
              length: for one mode L_spec = wavelength while L_int = 0.234 of
              it, since the radial average of a plane wave's autocorrelation is
              J0(2*pi*k*r/N) and integral{0..2.4048} J0 = 1.4705.

    Only ratios matter, so the transform normalisation cancels.
    """
    nx, ny = vx.shape
    hx = np.fft.fft2(vx - vx.mean())
    hy = np.fft.fft2(vy - vy.mean())
    power = np.abs(hx) ** 2 + np.abs(hy) ** 2
    power[0, 0] = 0.0                       # drop any residual mean flow

    # fftfreq*N gives [0,1,..,N/2-1,-N/2,..,-1], whose magnitude is exactly the
    # periodic displacement min(i, N-i) -- so the same grid serves as the
    # wavenumber grid for E_k and the separation grid for C(r).
    ax = np.fft.fftfreq(nx) * nx
    ay = np.fft.fftfreq(ny) * ny
    AX, AY = np.meshgrid(ax, ay, indexing='ij')
    radius = np.rint(np.sqrt(AX ** 2 + AY ** 2)).astype(int)
    nbin = radius.max() + 1

    # --- correlation length, from C(r) ---
    corr2d = np.fft.ifft2(power).real
    counts = np.bincount(radius.ravel(), minlength=nbin)
    csum = np.bincount(radius.ravel(), weights=corr2d.ravel(), minlength=nbin)
    C = csum / np.maximum(counts, 1)
    # Truncate at half the SHORTER side: beyond that the radial bins are fed
    # only by diagonal separations and are no longer an isotropic average.
    # Some runs in the Julia tree are non-square (e.g. 112 x 48).
    C = C[: min(nx, ny) // 2 + 1]
    if C[0] > 0:
        C = C / C[0]
        neg = np.where(C <= 0)[0]
        r0 = int(neg[0]) if len(neg) else len(C)
        # trapezoidal, not a plain sum: the rectangle rule overestimates by
        # C(0)/2 (~3% on a single mode), trapezoid lands within 0.3%.
        L_int = float(np.trapezoid(C[:r0], dx=1.0)) if r0 > 1 else float(C[0])
        L_zero = float(r0)
    else:
        C = np.full_like(C, np.nan)
        L_int = L_zero = float('nan')

    # --- spectral cross-check ---
    Ek = np.bincount(radius.ravel(), weights=(0.5 * power).ravel(), minlength=nbin)
    k = np.arange(nbin)
    den = (k[1:] * Ek[1:]).sum()
    # nx is the box size entering the mean-wavelength conversion; for a
    # non-square domain this makes L_spec a length in x-cells.
    L_spec = float(nx * Ek[1:].sum() / den) if den > 0 else float('nan')

    return C, L_int, L_zero, L_spec


def _frame_stats(args):
    """Worker: spatial statistics for one frame, plus the sums needed to pool
    an exact std across frames later (averaging per-frame stds would not give
    the pooled std).
    """
    path, i, nu, fmt, lx, ly, dx, cs, rho_const = args
    try:
        fields, vx, vy, mask = _frame_fields(path, fmt, i, lx, ly, cs, rho_const)
    except Exception as exc:                      # unreadable frame (e.g. all-NaN JSON)
        return {'frame': i, 'error': f'{type(exc).__name__}: {exc}'}

    # Solid cells (jld2 phi < 0.5) are excluded from the field statistics, and
    # zeroed before the correlation -- there is no flow in them, and averaging
    # over them would pull every mean down with nothing in the output to say so.
    if mask is not None:
        fields = {k: v[mask] for k, v in fields.items()}
        solid = ~mask.reshape(vx.shape)
        vx = np.where(solid, 0.0, vx)
        vy = np.where(solid, 0.0, vy)

    out = {'frame': i, 'error': None,
           'fluid_fraction': 1.0 if mask is None else float(mask.mean()),
           # Ma is deliberately all-nan for incompressible formats, so it is
           # excluded here -- including it flagged every OpenFOAM frame as
           # non-finite, burying the real signal this check exists for (the
           # zQ0.1 blow-up, where the fields genuinely went NaN).
           'finite': all(bool(np.isfinite(v).all())
                         for k, v in fields.items() if k != 'Ma')}

    # Reynolds number Re = U*L/nu, with U the rms speed and L the velocity
    # correlation length. nu is the KINEMATIC viscosity (= mu/rho), which is
    # what makes Re dimensionless; dividing by the dynamic mu instead would be
    # wrong by a factor rho = 200.
    vrms = float(np.sqrt(np.mean(fields['velocity'] ** 2)))
    # _velocity_correlation returns lengths in CELLS; dx converts them to the
    # units nu is in. dx is 1 for the lattice formats, but the Julia runs set it
    # explicitly and OpenFOAM measures ~0.5 -- skipping it there would leave Re
    # a factor 2 high.
    C, L_int, L_zero, L_spec = _velocity_correlation(vx, vy)
    L_int, L_zero, L_spec = L_int * dx, L_zero * dx, L_spec * dx
    out['corr'] = C
    out['derived'] = {
        'Vrms': vrms,
        'L_int': L_int,          # the correlation length
        'L_zero': L_zero,
        'L_spec': L_spec,
        'Re': vrms * L_int / nu,        # <-- Re = Vrms * L_corr / nu
        'Re_zero': vrms * L_zero / nu,
        'Re_spec': vrms * L_spec / nu,
    }
    for name, v in fields.items():
        out[name] = {
            'min': float(v.min()), 'max': float(v.max()),
            'mean': float(v.mean()), 'std': float(v.std()),
            '_count': int(v.size), '_sum': float(v.sum()), '_sumsq': float((v**2).sum()),
        }
    return out


def _pool_over_frames(per_frame, name):
    """Exact pooled min/max/mean/std over every cell of every frame."""
    counts = np.array([f[name]['_count'] for f in per_frame], dtype=float)
    sums = np.array([f[name]['_sum'] for f in per_frame], dtype=float)
    sumsqs = np.array([f[name]['_sumsq'] for f in per_frame], dtype=float)
    total = counts.sum()
    mean = sums.sum() / total
    var = max(sumsqs.sum() / total - mean**2, 0.0)     # clamp fp round-off
    return {
        'min': float(min(f[name]['min'] for f in per_frame)),
        'max': float(max(f[name]['max'] for f in per_frame)),
        'mean': float(mean),
        'std': float(np.sqrt(var)),
    }


def stats_for_archive(path, starti=DEFAULT_STARTI, stride=DEFAULT_STRIDE,
                      workers=None,
                      nu_override=None, jld2_nu='half'):
    """Statistics for one archive, in any of the four supported formats.

    Returns the per-run dict described in collect_stats, or a dict with only
    `error` set if the archive metadata itself cannot be read.
    """
    try:
        info = _open_run(path, nu_override, jld2_nu)
    except Exception as exc:
        return {'path': path, 'error': f'{type(exc).__name__}: {exc}'}

    frames = info['frames']
    nframes = len(frames)
    # `starti` counts FRAMES, not solver steps, and archives differ wildly in
    # length (Large2048 has 1501 frames, ns2048 has 181, the jld2 runs ~10).
    # Silently returning an empty range would look like "no data" rather than
    # "bad argument".
    if starti >= nframes:
        print(f'    starti={starti} >= {nframes} frames; using 0', flush=True)
        starti = 0
    frame_keys = frames[starti::stride]

    rho = info['params'].get('rho', info['params'].get('rho0'))
    args = [(path, k, info['nu'], info['fmt'], info['lx'], info['ly'],
             info['dx'], info['cs'], info['rho_const']) for k in frame_keys]
    ctx = _multiprocessing.get_context('spawn')
    with ctx.Pool(workers, initializer=_pin_single_thread) as pool:
        results = pool.map(_frame_stats, args)

    ok = [r for r in results if r['error'] is None]
    failed = [(r['frame'], r['error']) for r in results if r['error'] is not None]
    nonfinite = [r['frame'] for r in ok if not r['finite']]

    run = {
        'path': path,
        'name': os.path.basename(path),
        'fmt': info['fmt'],
        'reader': info['fmt'],          # kept: older pickles use this name
        'error': None,
        'params': info['params'],
        'nu': float(info['nu']),
        'nu_convention': info['nu_convention'],
        'mu': float(rho * info['nu']) if rho is not None else None,
        'cs': info['cs'],
        'dx': float(info['dx']),
        'lx': info['lx'], 'ly': info['ly'],
        'starti': starti, 'stride': stride,
        'frames': np.array([r['frame'] for r in ok]),
        'fluid_fraction': np.array([r.get('fluid_fraction', 1.0) for r in ok],
                                   dtype=float),
        'failed_frames': failed,
        'nonfinite_frames': nonfinite,
    }
    # per-frame spatial statistics (time series), and the pooled summary
    for name in QUANTITIES:
        run[name] = {stat: np.array([r[name][stat] for r in ok], dtype=float)
                     for stat in ('min', 'max', 'mean', 'std')}
        run[name]['pooled'] = _pool_over_frames(ok, name) if ok else None

    # Domain-aggregate quantities: one number per frame, so their min/max/mean/
    # std are over TIME rather than over space (unlike the fields above).
    run['derived'] = {name: np.array([r['derived'][name] for r in ok], dtype=float)
                      for name in DERIVED}
    # The autocorrelation itself, so L can be re-derived with any convention:
    # C is (nframes, N/2+1) at integer separations r, in lattice cells.
    if ok:
        run['corr'] = {'r': np.arange(len(ok[0]['corr'])),
                       'C': np.array([r['corr'] for r in ok], dtype=float),
                       'C_mean': np.nanmean(np.array([r['corr'] for r in ok]), axis=0)}
    run['derived']['summary'] = {
        name: {'min': float(np.nanmin(v)), 'max': float(np.nanmax(v)),
               'mean': float(np.nanmean(v)), 'std': float(np.nanstd(v))}
        for name, v in run['derived'].items() if len(v)
    } if ok else None
    return run


def collect_stats(paths, starti=DEFAULT_STARTI, stride=DEFAULT_STRIDE, workers=None,
                  nu_override=None, jld2_nu='half'):
    """{archive basename: per-run dict}.

    Each per-run dict holds
      params, nu, mu, cs, starti, stride
      frames             frame indices successfully read
      failed_frames      [(index, error)] -- unreadable, e.g. all-NaN JSON
      nonfinite_frames   parsed but containing inf/nan
      <quantity>         {'min','max','mean','std'} arrays, one entry per
                         frame (spatial statistics), plus 'pooled' with the
                         same four statistics over every cell of every frame
      derived            {Vrms, L_int, L_zero, L_spec, Re, Re_zero, Re_spec}
                         arrays, one entry per frame, plus 'summary' with
                         min/max/mean/std of each OVER TIME (they are already
                         domain aggregates). L_int is the velocity correlation
                         length and Re = Vrms*L_int/nu.
      corr               {'r', 'C', 'C_mean'} -- the radially averaged velocity
                         autocorrelation per frame, so L can be recomputed
    for quantity in KE (= n|v|^2/2), KE_specific (= |v|^2/2), density,
    velocity (= |v|), Ma (= |v|/cs).
    """
    out = {}
    for path in paths:
        print(f'--- {os.path.basename(path)}', flush=True)
        run = stats_for_archive(path, starti, stride, workers,
                                nu_override, jld2_nu)
        if run.get('error'):
            print(f'    FAILED: {run["error"]}', flush=True)
        elif len(run['frames']):
            print(f'    [{run["fmt"]}] {len(run["frames"])} frames read, '
                  f'{len(run["failed_frames"])} unreadable, '
                  f'{len(run["nonfinite_frames"])} non-finite  '
                  f'(Lx={run["lx"]}, Ly={run["ly"]}, dx={run["dx"]:g}, '
                  f'nu={run["nu"]:g})', flush=True)
        else:
            print(f'    [{run["fmt"]}] no readable frames '
                  f'({len(run["failed_frames"])} unreadable)', flush=True)
        out[os.path.basename(path)] = run
    return out


def print_summary(stats):
    # Name column sized to the actual names: the ns2048 runs are 32 characters
    # ("output_test_zeta_0.023_counter_0") and a fixed width shorter than that
    # pushes every following column right on those rows only, so the header
    # stops lining up with the data.
    width = max([len(n) for n in stats] + [len('run')])
    fw = max([len(r.get('fmt', '')) for r in stats.values()] + [len('fmt')])
    cols = [('fmt', fw), ('frames', 7), ('bad', 4), ('<KE_sp>', 10), ('max Ma', 7),
            ('min n', 8), ('Vrms', 9), ('L_int', 6), ('L_zero', 7),
            ('L_spec', 7), ('Re', 8), ('zeta2', 8)]
    header = f'\n{"run":<{width}} ' + ' '.join(f'{h:>{w}}' for h, w in cols)
    print(header)
    print('-' * len(header.strip('\n')))
    for name, r in stats.items():
        if r.get('error') or not len(r['frames']):
            print(f'{name:<{width}} ' + f'{r.get("fmt", "?"):>{fw}} '
                  + f'{"-":>7} {"-":>4}   (no readable frames)')
            continue
        d = r['derived']['summary']
        zeta2 = r['params'].get('zeta2')
        print(f'{name:<{width}} '
              f'{r["fmt"]:>{fw}} '
              f'{len(r["frames"]):>7d} '
              f'{len(r["failed_frames"]):>4d} '
              f'{r["KE_specific"]["pooled"]["mean"]:>10.3e} '
              f'{r["Ma"]["pooled"]["max"]:>7.3f} '
              f'{r["density"]["pooled"]["min"]:>8.2f} '
              f'{d["Vrms"]["mean"]:>9.4f} '
              f'{d["L_int"]["mean"]:>6.1f} '
              f'{d["L_zero"]["mean"]:>7.1f} '
              f'{d["L_spec"]["mean"]:>7.1f} '
              f'{d["Re"]["mean"]:>8.2f} '
              # dipolar-only runs (ns2048) have no zeta2 key at all; show the
              # dipolar zeta instead rather than a bare nan
              + (f'{zeta2:>8g}' if zeta2 is not None
                 else f'{"z=" + format(r["params"].get("zeta", float("nan")), "g"):>8}'))
    print('\nRe = Vrms * L_int / nu, L_int = integral of the velocity autocorrelation'
          '\n  to its first zero. nu is KINEMATIC and its convention differs by'
          '\n  format -- see nu_convention in each run dict.'
          '\n  L_zero/L_spec and Re_zero/Re_spec are alternative conventions.'
          '\n  Last column is zeta2 (quadrupolar), or "z=" the dipolar zeta'
          '\n  for runs that carry no zeta2.'
          '\n  L is in the archive\'s own units (cells * dx); Ma is nan for'
          '\n  incompressible formats, which have no speed of sound.')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--glob', default=DEFAULT_GLOB, help='archive glob pattern')
    ap.add_argument('--out', default=DEFAULT_OUT, help='output .pickle path')
    ap.add_argument('--starti', type=int, default=DEFAULT_STARTI,
                    help='first frame index (default: the value set at the top)')
    ap.add_argument('--stride', type=int, default=DEFAULT_STRIDE,
                    help='frame stride (default: the value set at the top)')
    ap.add_argument('--workers', type=int, default=None,
                    help='processes (default: SLURM_CPUS_PER_TASK, else all cores)')
    ap.add_argument('--jld2-nu', choices=('half', 'full'), default='half',
                    help="Julia LBM viscosity convention: 'half' = cs2*(tau-1/2) "
                         "(explicit BGK, the default), 'full' = cs2*tau "
                         "(trapezoidal, as the C++ massPy solver turned out to be)")
    ap.add_argument('--nu', type=float, default=None,
                    help='force the kinematic viscosity for every archive')
    args = ap.parse_args()

    workers = args.workers
    if workers is None and 'SLURM_CPUS_PER_TASK' in os.environ:
        workers = max(int(os.environ['SLURM_CPUS_PER_TASK']), 1)

    paths = sorted(glob.glob(args.glob))
    if not paths:
        sys.exit(f'no archives match {args.glob}')
    print(f'{len(paths)} archives, frames {args.starti}::{args.stride}, workers={workers}')

    stats = collect_stats(paths, args.starti, args.stride, workers,
                          args.nu, args.jld2_nu)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'wb') as fh:
        pickle.dump(stats, fh)
    print_summary(stats)
    print(f'\nwrote {args.out}')


if __name__ == '__main__':
    main()
