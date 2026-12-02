"""Plotting for 2D active-nematic turbulence postprocessing.

Reads the meta.npz + snapshot_*.npz written by
analysis_energy_transfer.run_analysis and reproduces every figure group
from the original MATLAB driver
(scripts/postproc_2Dv4_lowac.m, everything from "PLOT PDF OF WAVELET
COEFFICIENTS..." onward). All histograms/PDFs/log-normal reconstructions/
moments are computed here directly from the raw per-scale/time-stacked
arrays saved by run_analysis -- nothing here touches massPy or the raw
snapshots.

Figures (numbered to match the original MATLAB driver):
  1,4,7        -- PDF of wavelet coefficients (velocity, vorticity, order),
                  one line per scale
  2,3,5,6,8,9  -- mean / kurtosis of wavelet coefficients vs kappa*length
  10,11,12     -- log-normal PDF contour of the wavelet energy spectra
                  (E_u, E_w, E_q) with the mean spectrum +/- 95% band
                  overlaid, plus the raw (non-wavelet) time-averaged
                  Fourier spectrum
  14,15,16,22  -- linear PDF contour of the wavelet transfer functions
                  (TauV viscous, Tau convective, TauA active, TauE
                  elastic/backflow) with the mean +/- 95% band overlaid.
                  22 is not in the original and is skipped for snapshots
                  written before TauE existed.
  28           -- the same for TauF, friction dissipation; only drawn when
                  the run has friction (friction_eff != 0). Friction also
                  appears as its own curve in 23-26 then.
  17,18,19,20  -- full-domain (non-wavelet) PDFs of velocity, velocity
                  gradient, vorticity, and order, vs a Gaussian fit where
                  the original overlaid one
  21           -- joint histogram of strain (S_ijS_ij/2) vs rotation (w^2/4),
                  the 2D stand-in for the 3D Q-R plane; their difference is
                  the second invariant Q, so the diagonal is Q = 0. Not in
                  the original. Needs the per-frame `strain2` field, so it is
                  skipped for snapshots written before that field was added.
  23           -- isotropic power spectrum |F(k)|^2 of every momentum-equation
                  term on one axes (viscous, convective, active, elastic, and
                  their sum). Unsigned by construction.
  24           -- the signed companion: co-spectrum Re<u*(k).F(k)>, i.e. the
                  work each term does on the flow per shell, positive for
                  injection and negative for extraction. Sums over shells to
                  the scalar dissipation/activesource/elasticsource.
                  23 and 24 are not in the original and are skipped for
                  snapshots written before those spectra existed.
  30           -- standalone log-normal reconstruction check for the
                  enstrophy spectrum (diagnostic, kept from the original)

Every figure is written twice: fig<N>.png and fig<N>.pickle, the latter a dict
of the data actually plotted -- title, axis labels, and the x/y arrays, one
entry per line for multi-line figures. See _figdata for the exact contract and
_savefig, which writes both and is the only place a figure gets saved.

Also prints the derived integral length scale, Reynolds number, and Peclet
number (Lint, Re, Pe), as the original did.

Note: the original's figure 16 (TauA contour) plots Tau's PDF instead of
TauA's own (a copy-paste bug -- see figure(16) in postproc_2Dv4_lowac.m).
Fixed here since each transfer function naturally uses its own
reconstruction (see plot_transfer_pdf_contours).
"""

import os
import glob
import pickle

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import matplotlib.patheffects as pe
from scipy.signal import medfilt
from scipy.stats import kurtosis as _kurtosis
from scipy.integrate import cumulative_trapezoid



# ---------------------------------------------------------------------------
# Small helpers replacing MATLAB builtins used throughout the original script
# ---------------------------------------------------------------------------


def load_combined(out_dir):
    """Assemble the pooled view the plot functions below expect, from
    meta.npz (physical constants, identical for every frame) and every
    snapshot_*.npz in out_dir (raw fields, per-frame Fourier spectra, and
    per-scale wavelet arrays). There's no combined.npz written by
    run_analysis anymore -- writing one would force every worker to ship
    its 2D fields back through the Pool just to duplicate data already on
    disk per-frame, so the pooling/stacking/concatenating happens here
    instead, at plot time, which is the only place it's actually needed.
    """
    meta = np.load(os.path.join(out_dir, "meta.npz"))
    S = int(meta["S"])

    snapshot_paths = sorted(glob.glob(os.path.join(out_dir, "snapshot_*.npz")))
    if not snapshot_paths:
        raise FileNotFoundError(f"no snapshot_*.npz files found in {out_dir}")
    snapshots = [np.load(p) for p in snapshot_paths]

    combined = {
        "K": meta["K"],
        "kappa": meta["kappa"],
        "length": float(meta["length"]),
        "h": float(meta["h"]),
        "mu": float(meta["mu"]),
        "rho": float(meta["rho"]),
        "Gamma": float(meta["Gamma"]),
        "Kp": float(meta["Kp"]),
        "LX": int(meta["LX"]) if "LX" in meta.files else None,
        "EFk_mean": np.mean([snap["EFk"] for snap in snapshots], axis=0),
        "EFw_mean": np.mean([snap["EFw"] for snap in snapshots], axis=0),
        "EFq_mean": np.mean([snap["EFq"] for snap in snapshots], axis=0),
        "dissipation": np.array([snap["dissipation"] for snap in snapshots]),
        "enstrophy": np.array([snap["enstrophy"] for snap in snapshots]),
        "kinenergy": np.array([snap["kinenergy"] for snap in snapshots]),
        "convectivework": np.array([snap["convectivework"] for snap in snapshots]),
        "activesource": np.array([snap["activesource"] for snap in snapshots]),
        "Ustack": np.stack([snap["vx"] for snap in snapshots]),
        "Wstack": np.stack([snap["w"] for snap in snapshots]),
        "Qstack": np.stack([snap["Qmag"] for snap in snapshots]),
    }

    # strain2 postdates the first analysis runs, so snapshots written before it
    # existed simply don't have it. Load it only if every snapshot does --
    # histogramming a subset would silently pool a different frame set than
    # every other figure. plot_strain_rotation_histogram is skipped without it.
    if all("strain2" in snap.files for snap in snapshots):
        combined["Sstack"] = np.stack([snap["strain2"] for snap in snapshots])
        combined["strain2_mean"] = np.array([snap["strain2_mean"] for snap in snapshots])
    # Optional scalars/params added after the first analysis runs: present only
    # in snapshots/meta written by the newer code. Same tolerance as strain2 --
    # the pre-existing `test` directory has neither.
    if "elasticsource" in snapshots[0].files:
        combined["elasticsource"] = np.array([snap["elasticsource"] for snap in snapshots])
    if "frictiondissipation" in snapshots[0].files:
        combined["frictiondissipation"] = np.array([snap["frictiondissipation"] for snap in snapshots])
    # Time-averaged force spectra (fig 23) and signed work co-spectra (fig 24),
    # one per momentum-equation term.
    for key in [k for k in snapshots[0].files
                if k.startswith("EF_force_") or k.startswith("EW_force_")]:
        combined[key] = np.mean([snap[key] for snap in snapshots], axis=0)
    for key in ("zeta", "zeta2", "xi", "Cp", "nu", "tau",
                "zeta2_eff", "friction", "friction_eff"):
        if key in meta.files:
            combined[key] = float(meta[key])

    per_scale = ["E_u", "E_w", "E_q", "uwave", "omegawave", "qwave", "TauV", "Tau", "TauA"]
    if f"TauE_scale1" in snapshots[0].files:
        per_scale.append("TauE")
    # TauF is identically zero without friction; skip loading it then.
    if "TauF_scale1" in snapshots[0].files and combined.get("friction_eff", 0.0) != 0.0:
        per_scale.append("TauF")
    for s in range(1, S + 1):
        for key in per_scale:
            name = f"{key}_scale{s}"
            combined[name] = np.concatenate([snap[name].ravel() for snap in snapshots])

    return combined


def _savefig(fig, save_dir, name, data):
    """Write <name>.png and, beside it, <name>.pickle holding the data plotted.

    `data` is required, not optional: this is the one place every figure in this
    module is written, so requiring it here is what guarantees a figure can't be
    added later without its data file. Validated before writing so a mismatched
    x/y pair fails here rather than in whoever loads the pickle months later.
    """
    _validate_figdata(name, data)
    fig.savefig(os.path.join(save_dir, f"{name}.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    with open(os.path.join(save_dir, f"{name}.pickle"), "wb") as fh:
        pickle.dump(data, fh)


def _validate_figdata(name, data):
    """Check one figure's data dict against the contract documented in _figdata."""
    missing = {"title", "xlabel", "ylabel", "xdata", "ydata"} - set(data)
    if missing:
        raise ValueError(f"{name}: figure data missing {sorted(missing)}")

    x, y = data["xdata"], data["ydata"]
    if isinstance(y, dict) != isinstance(x, dict):
        raise ValueError(f"{name}: xdata and ydata must both be dicts or both arrays")

    if isinstance(y, dict):
        if set(x) != set(y):
            raise ValueError(f"{name}: xdata keys {sorted(x)} != ydata keys {sorted(y)}")
        pairs = [(x[k], y[k], f" for key {k!r}") for k in y]
    else:
        pairs = [(x, y, "")]
    for xi, yi, where in pairs:
        if len(xi) != len(yi):
            raise ValueError(f"{name}: len(xdata)={len(xi)} != len(ydata)={len(yi)}{where}")


def _figdata(title, xlabel, ylabel, xdata, ydata, **extra):
    """Assemble one figure's data dict.

    Contract (see also the module docstring):
      title/xlabel/ylabel  strings, as set on the axes
      xdata/ydata          a plain array for a single-line figure, or a dict
                           {line key: array} for several lines -- and then both
                           are dicts, with identical keys, so a consumer never
                           has to type-check. Passing one shared `xdata` array
                           alongside a `ydata` dict mirrors it to every key.
      extra                optional xscale/yscale/labels/surface/scalars/norm

    Every array is copied. Much of what gets passed here is a slice or view of
    the big pooled arrays in `combined`, and pickling a view would drag its
    whole multi-GB base array into the file.
    """
    arr = lambda a: np.array(a, dtype=float)

    if isinstance(ydata, dict):
        ydata = {k: arr(v) for k, v in ydata.items()}
        xdata = ({k: arr(xdata) for k in ydata} if not isinstance(xdata, dict)
                 else {k: arr(v) for k, v in xdata.items()})
    else:
        xdata, ydata = arr(xdata), arr(ydata)

    if "surface" in extra:
        extra["surface"] = {k: arr(v) for k, v in extra["surface"].items()}

    return dict(title=title, xlabel=xlabel, ylabel=ylabel,
                xdata=xdata, ydata=ydata, **extra)


def _hist_pdf(x, nbins):
    """Normalized histogram (density integrates to 1 via trapz over bin
    centers), matching the original's hist(...)/trapz(...) normalization.
    """
    counts, edges = np.histogram(x, bins=nbins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    counts = counts.astype(float)
    return centers, counts / np.trapezoid(counts, centers)


def _smooth(y, window=5):
    """Moving-average smoother, matching MATLAB's smooth() default (span 5)."""
    y = np.asarray(y, dtype=float)
    if window < 2 or len(y) < window:
        return y
    kernel = np.ones(window) / window
    pad = window // 2
    ypad = np.pad(y, pad, mode="edge")
    return np.convolve(ypad, kernel, mode="valid")[: len(y)]


def _scale_colors(nscales):
    """One colour per dyadic scale, sampled across viridis.

    Not the default property cycle: that only has 10 colours, and S here is
    floor(log2(LX)) = 11 at LX=2048, so the finest and coarsest scale would
    otherwise be drawn in the same colour.
    """
    return plt.cm.viridis(np.linspace(0, 1, nscales))


def _scale_label(s, kappa_len):
    """Legend entry for scale s: the scale index plus its dimensionless
    wavenumber, which is the x-axis of the companion mean/flatness figures.
    """
    return rf"$s={s}$, $\kappa L={kappa_len:.2g}$"


def _gaussian_pdf(x, mean, std):
    return np.exp(-0.5 * ((x - mean) / std) ** 2) / (std * np.sqrt(2 * np.pi))


def _nbins_for_scale(s, base, n):
    """Bin count for scale s: use the original's hand-tuned list where it
    covers this scale, extend with its last (smallest) value for coarser
    scales the original never had (S here can exceed the original's 9,
    e.g. S=11 at LX=2048), capped so a scale never asks for more bins than
    it has samples to support.
    """
    nb = base[s - 1] if s <= len(base) else base[-1]
    return max(3, min(nb, n // 3))


def _percentile_bounds_from_log_hist(centers_log, pdf_log, qlo=0.025, qhi=0.975):
    """2.5/97.5 percentiles in linear space, from a log-space histogram.

    Matches the original: CDF = cumtrapz(exp(CENTERS), PDF./exp(CENTERS)),
    i.e. change-of-variables back to a linear-space density before
    integrating, then interp1 to find the x where CDF hits qlo/qhi.
    """
    x = np.exp(centers_log)
    pdf_lin_density = pdf_log / x
    cdf = cumulative_trapezoid(pdf_lin_density, x, initial=0)
    cdf_u, idx = np.unique(cdf, return_index=True)
    x_u = x[idx]
    return np.interp(qlo, cdf_u, x_u), np.interp(qhi, cdf_u, x_u)


def _percentile_bounds_from_lin_hist(centers, pdf, qlo=0.025, qhi=0.975):
    """2.5/97.5 percentiles in linear space, from a linear-space histogram."""
    cdf = cumulative_trapezoid(pdf, centers, initial=0)
    cdf_u, idx = np.unique(cdf, return_index=True)
    x_u = centers[idx]
    return np.interp(qlo, cdf_u, x_u), np.interp(qhi, cdf_u, x_u)


def _reconstruct_lognormal_pdf_grid(centers_log, pdf_log, nint=50):
    """Interpolate a log-space histogram onto a fixed grid and reconstruct
    the linear-space PDF, matching the original's interp1+smooth+medfilt1
    pipeline used to build the E_u/E_w/E_q contour surfaces.
    """
    grid = np.linspace(centers_log.min(), centers_log.max(), nint)
    pdf_log_sm = _smooth(pdf_log)
    pdf_int = np.interp(grid, centers_log, pdf_log_sm)

    pdf_lin = pdf_int / np.exp(grid)
    pdf_lin = pdf_lin / np.trapezoid(pdf_lin, np.exp(grid))

    pdf_lin[0] = 0.0  # boundary artifact, zeroed same as the original
    pdf_lin = pdf_lin / pdf_lin.max()
    pdf_lin = medfilt(_smooth(_smooth(pdf_lin)), kernel_size=3)
    return grid, pdf_lin


def _reconstruct_linear_pdf_grid(centers, pdf, nint=50):
    """Same idea as _reconstruct_lognormal_pdf_grid but for quantities that
    can be negative (the transfer functions), so no log transform -- matches
    the original's TauV/Tau/TauA contour pipeline (no max-renormalization or
    medfilt there either, those lines are commented out in the original).
    """
    grid = np.linspace(centers.min(), centers.max(), nint)
    pdf_sm = _smooth(pdf)
    pdf_int = np.interp(grid, centers, pdf_sm)
    pdf_int = pdf_int / np.trapezoid(pdf_int, grid)
    return grid, pdf_int


# ---------------------------------------------------------------------------
# Figures 1-9: PDFs and per-scale mean/kurtosis of wavelet coefficients
# ---------------------------------------------------------------------------

def _per_scale_pdf_and_moments(values_by_scale, nbins_base):
    out = {}
    for s, x in values_by_scale.items():
        nbins = _nbins_for_scale(s, nbins_base, x.size)
        centers, pdf = _hist_pdf(x, nbins)
        out[s] = dict(
            centers=centers, pdf=pdf,
            mean=np.mean(x), std=np.std(x),
            kurt=_kurtosis(x, fisher=False),  # MATLAB's kurtosis() is non-excess (normal = 3)
        )
    return out


def plot_wavelet_coefficient_stats(combined, save_dir):
    """Figures 1,2,3 (velocity), 4,5,6 (vorticity), 7,8,9 (order): PDF of
    wavelet coefficients per scale, and mean/kurtosis vs kappa*length.
    """
    kappa = combined["kappa"]
    length = combined["length"]
    S = len(kappa)
    vel_scale = np.sqrt(2 * np.mean(combined["kinenergy"]))
    nbins_base = [200, 100, 100, 50, 20, 15, 10, 8, 3]

    uwave = {s: combined[f"uwave_scale{s}"] / vel_scale for s in range(1, S + 1)}
    omegawave = {s: combined[f"omegawave_scale{s}"] * length / vel_scale for s in range(1, S + 1)}
    qwave = {s: combined[f"qwave_scale{s}"] for s in range(1, S + 1)}

    groups = [
        (_per_scale_pdf_and_moments(uwave, nbins_base), 1, 2, 3,
         "wavelet u/sigma", "PDF of wavelet vel coeffs",
         "mean(wavelet_u)/u_zeta", "mean of wavelet vel coeffs",
         "flatness(wavelet_u)", "flatness of wavelet vel coeffs"),
        (_per_scale_pdf_and_moments(omegawave, nbins_base), 4, 5, 6,
         "wavelet vort/sigma", "PDF of wavelet vorticity coeffs",
         "mean(wavelet_vort)*L_zeta/u_zeta", "mean of wavelet vort coeffs",
         "flatness(wavelet_vort)", "flatness of wavelet vort coeffs"),
        (_per_scale_pdf_and_moments(qwave, nbins_base), 7, 8, 9,
         "wavelet q/sigma", "PDF of wavelet order coeffs",
         "mean(wavelet_q)", "mean of wavelet order coeffs",
         "flatness(wavelet_q)", "flatness of wavelet order coeffs"),
    ]

    norm = dict(vel_scale=vel_scale, length=length)
    figdata = {}

    for stats, pdf_fig, mean_fig, kurt_fig, pdf_xlabel, pdf_title, mean_ylabel, mean_title, kurt_ylabel, kurt_title in groups:
        scales = sorted(stats)

        fig, ax = plt.subplots()
        xs, ys, labels = {}, {}, {}
        for color, s in zip(_scale_colors(len(scales)), scales):
            st = stats[s]
            key = f"scale{s}"
            xs[key] = st["centers"] / st["std"]
            ys[key] = st["pdf"]
            labels[key] = _scale_label(s, kappa[s - 1] * length)
            ax.semilogy(xs[key], ys[key], color=color, label=labels[key])
        ax.set_xlabel(pdf_xlabel); ax.set_ylabel("PDF"); ax.set_title(pdf_title)
        ax.legend(fontsize=8, ncol=2)
        figdata[f"fig{pdf_fig}"] = _figdata(pdf_title, pdf_xlabel, "PDF", xs, ys,
                                            yscale="log", labels=labels, norm=norm)
        _savefig(fig, save_dir, f"fig{pdf_fig}", figdata[f"fig{pdf_fig}"])

        for fignum, stat_key, ylabel, title, style in [
            (mean_fig, "mean", mean_ylabel, mean_title, "o-"),
            (kurt_fig, "kurt", kurt_ylabel, kurt_title, "s-"),
        ]:
            x = kappa * length
            y = [stats[s][stat_key] for s in scales]
            fig, ax = plt.subplots()
            ax.plot(x, y, style)
            ax.set_xlabel("kappa*L_zeta"); ax.set_ylabel(ylabel); ax.set_title(title)
            figdata[f"fig{fignum}"] = _figdata(title, "kappa*L_zeta", ylabel, x, y, norm=norm)
            _savefig(fig, save_dir, f"fig{fignum}", figdata[f"fig{fignum}"])

    return figdata


# ---------------------------------------------------------------------------
# Figures 10, 11, 12, 30: wavelet energy-spectrum PDF contours
# ---------------------------------------------------------------------------

def plot_spectral_pdf_contours(combined, save_dir, nint=50):
    """Figures 10, 11, 12: log-normal PDF contour of the wavelet energy
    spectra (E_u, E_w, E_q) vs scale, with the mean spectrum +/- 95% band
    and the raw time-averaged Fourier spectrum (green) overlaid.

    Figure 30: standalone log-normal reconstruction check for E_w, kept
    from the original (it never did this check for E_u/E_q).
    """
    kappa = combined["kappa"]
    length = combined["length"]
    S = len(kappa)
    vel_scale = np.sqrt(2 * np.mean(combined["kinenergy"]))
    nbins_base = [200, 100, 100, 50, 5, 15, 10, 8, 4]
    kappa_len = kappa * length
    K = combined["K"]

    specs = {
        "E_u": dict(fignum=10, norm=vel_scale**2 * length, ylabel="E_u/(vel^2*length)",
                    raw_key="EFk_mean", raw_norm=vel_scale**2 * length, raw_ylabel="E_k/(vel^2*length)"),
        "E_w": dict(fignum=11, norm=vel_scale**2 / length, ylabel="E_w/(vel^2/length)",
                    raw_key="EFw_mean", raw_norm=vel_scale**2 / length, raw_ylabel="E_w/(vel^2/length)"),
        "E_q": dict(fignum=12, norm=length, ylabel="E_q/length",
                    raw_key="EFq_mean", raw_norm=length, raw_ylabel="E_q/length"),
    }

    fig30, ax30 = plt.subplots()
    figdata = {}
    xs30, ys30, labels30 = {}, {}, {}

    for key, spec in specs.items():
        grids, pdfs, means, lowers, uppers = [], [], [], [], []
        for s in range(1, S + 1):
            x = combined[f"{key}_scale{s}"] / spec["norm"]
            nbins = _nbins_for_scale(s, nbins_base, x.size)
            centers_log, pdf_log = _hist_pdf(np.log(x), nbins)

            grid, pdf_grid = _reconstruct_lognormal_pdf_grid(centers_log, pdf_log, nint)
            lo, hi = _percentile_bounds_from_log_hist(centers_log, pdf_log)

            grids.append(grid); pdfs.append(pdf_grid)
            means.append(np.mean(x)); lowers.append(lo); uppers.append(hi)

            if key == "E_w":
                skey = f"scale{s}"
                xs30[skey] = np.exp(grid)
                ys30[skey] = pdf_grid
                labels30[skey] = _scale_label(s, kappa_len[s - 1])
                ax30.loglog(xs30[skey], ys30[skey], "o-",
                            color=_scale_colors(S)[s - 1], label=labels30[skey])

        grids = np.array(grids)
        pdfs = np.array(pdfs)
        kappa_grid = np.tile(kappa_len[:, None], (1, nint))

        fig, ax = plt.subplots()
        ax.pcolormesh(kappa_grid, np.exp(grids), -pdfs, shading="gouraud", cmap="gray")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.loglog(kappa_len, means, "r-o", lw=3, mfc="w", mec="k", ms=7)
        ax.loglog(kappa_len, lowers, "r--", lw=3)
        ax.loglog(kappa_len, uppers, "r--", lw=3)

        raw = combined[spec["raw_key"]] / spec["raw_norm"]
        with np.errstate(divide="ignore"):
            ax.loglog(K * length, raw, "g", lw=2)

        ax.set_xlabel("kappa*length"); ax.set_ylabel(spec["ylabel"])

        name = f"fig{spec['fignum']}"
        figdata[name] = _figdata(
            "", "kappa*length", spec["ylabel"],
            {"mean": kappa_len, "lower95": kappa_len, "upper95": kappa_len,
             "fourier": K * length},
            {"mean": means, "lower95": lowers, "upper95": uppers, "fourier": raw},
            xscale="log", yscale="log",
            labels={"mean": "mean spectrum", "lower95": "2.5th percentile",
                    "upper95": "97.5th percentile", "fourier": "Fourier spectrum"},
            # z positive; the figure renders -pdfs to get dark-on-light in gray
            surface={"x": kappa_grid, "y": np.exp(grids), "z": pdfs},
            norm=dict(vel_scale=vel_scale, length=length, spectrum=spec["norm"]),
        )
        _savefig(fig, save_dir, name, figdata[name])

    ax30.set_xlabel("E_w"); ax30.set_ylabel("PDF (reconstructed)")
    ax30.legend(fontsize=8, ncol=2)
    figdata["fig30"] = _figdata("", "E_w", "PDF (reconstructed)", xs30, ys30,
                                xscale="log", yscale="log", labels=labels30,
                                norm=dict(vel_scale=vel_scale, length=length,
                                          spectrum=specs["E_w"]["norm"]))
    _savefig(fig30, save_dir, "fig30", figdata["fig30"])
    return figdata


# ---------------------------------------------------------------------------
# Figures 14, 15, 16, 22: wavelet transfer-function PDF contours
# ---------------------------------------------------------------------------

_CHANNEL_TITLES = {
    "TauV": "viscous transfer",
    "Tau": "convective transfer",
    "TauA": "active injection",
    "TauE": "elastic/backflow transfer",
    "TauF": "friction dissipation",
}

def plot_transfer_pdf_contours(combined, save_dir, nint=50):
    """Figures 14 (TauV, viscous), 15 (Tau, convective), 16 (TauA, active) and
    22 (TauE, elastic/backflow): linear-space PDF contour of the wavelet
    transfer functions vs scale, with the mean +/- 95% band overlaid.

    Fig 22 is skipped for snapshots written before TauE existed -- see
    load_combined.
    """
    kappa = combined["kappa"]
    length = combined["length"]
    mu = combined["mu"]
    S = len(kappa)
    vel_scale = np.sqrt(2 * np.mean(combined["kinenergy"]))
    norm = mu * vel_scale**2 / length  # matches the original: all channels use the viscous normalization
    nbins_base = [200, 100, 100, 50, 5, 15, 10, 8, 4]
    kappa_len = kappa * length
    # Activity, so a pickle records which run of the zeta2 sweep it came from.
    activity = {k: combined[k] for k in ("zeta", "zeta2", "friction") if k in combined}

    channels = [("TauV", 14), ("Tau", 15), ("TauA", 16)]
    if "TauE_scale1" in combined:
        channels.append(("TauE", 22))
    if "TauF_scale1" in combined:   # only loaded when friction_eff != 0
        channels.append(("TauF", 28))

    figdata = {}
    for key, fignum in channels:
        grids, pdfs, means, lowers, uppers = [], [], [], [], []
        for s in range(1, S + 1):
            x = combined[f"{key}_scale{s}"] / norm
            nbins = _nbins_for_scale(s, nbins_base, x.size)
            centers, pdf = _hist_pdf(x, nbins)

            grid, pdf_grid = _reconstruct_linear_pdf_grid(centers, pdf, nint)
            lo, hi = _percentile_bounds_from_lin_hist(centers, pdf)

            grids.append(grid); pdfs.append(pdf_grid)
            means.append(np.mean(x)); lowers.append(lo); uppers.append(hi)

        grids = np.array(grids)
        pdfs = np.array(pdfs)
        kappa_grid = np.tile(kappa_len[:, None], (1, nint))

        fig, ax = plt.subplots()
        ax.pcolormesh(kappa_grid, grids, -pdfs, shading="gouraud", cmap="gray")
        ax.set_xscale("log")
        ax.plot(kappa_len, means, "r-o", lw=3, mfc="w", mec="k", ms=7)
        ax.plot(kappa_len, lowers, "r--", lw=3)
        ax.plot(kappa_len, uppers, "r--", lw=3)
        title = _CHANNEL_TITLES[key]
        if activity:
            title += "  (" + ", ".join(f"{k}={v:g}" for k, v in activity.items()) + ")"
        ax.set_xlabel("kappa*length"); ax.set_ylabel(key); ax.set_title(title)

        name = f"fig{fignum}"
        figdata[name] = _figdata(
            title, "kappa*length", key,
            kappa_len,  # all three curves share this x; _figdata mirrors it
            {"mean": means, "lower95": lowers, "upper95": uppers},
            xscale="log",
            labels={"mean": f"mean {key}", "lower95": "2.5th percentile",
                    "upper95": "97.5th percentile"},
            # z positive; the figure renders -pdfs to get dark-on-light in gray
            surface={"x": kappa_grid, "y": grids, "z": pdfs},
            norm=dict(vel_scale=vel_scale, length=length, transfer=norm, **activity),
        )
        _savefig(fig, save_dir, name, figdata[name])

    return figdata


# ---------------------------------------------------------------------------
# Figures 17-20: full-domain (non-wavelet) PDFs
# ---------------------------------------------------------------------------

def plot_fullscale_pdfs(combined, save_dir):
    """Figures 17 (velocity), 18 (velocity gradient), 19 (vorticity),
    20 (order): full-domain PDFs pooled across every processed snapshot,
    each vs a Gaussian fit where the original overlaid one.
    """
    vel_scale = np.sqrt(2 * np.mean(combined["kinenergy"]))
    length = combined["length"]
    h = combined["h"]

    Ustack = combined["Ustack"]  # (frame, x, y)
    Wstack = combined["Wstack"]
    Qstack = combined["Qstack"]

    figdata = {}
    norm = dict(vel_scale=vel_scale, length=length)

    # velocity
    stat_u = Ustack.ravel() / vel_scale
    centers_u, pdf_u = _hist_pdf(stat_u, 200)
    mean_u, std_u = np.mean(stat_u), np.std(stat_u)
    gauss_u = _gaussian_pdf(centers_u, mean_u, std_u)
    fig, ax = plt.subplots()
    ax.semilogy(centers_u, pdf_u, "k")
    ax.semilogy(centers_u, gauss_u, "r--")
    title = "PDF full scale velocity"
    ax.set_xlabel("u/u_zeta"); ax.set_ylabel("PDF"); ax.set_title(title)
    figdata["fig17"] = _figdata(title, "u/u_zeta", "PDF", centers_u,
                                {"pdf": pdf_u, "gaussian": gauss_u}, yscale="log",
                                labels={"pdf": "measured", "gaussian": "Gaussian fit"},
                                norm=norm)
    _savefig(fig, save_dir, "fig17", figdata["fig17"])

    # velocity gradient: du/dx per frame. Ustack is (frame, x, y) -- massPy's
    # layout, see analysis_energy_transfer.grad2 -- so "x" is axis 1, not 2.
    dudx = np.gradient(Ustack, h, axis=1)
    stat_ux = dudx.ravel() * length / vel_scale
    centers_ux, pdf_ux = _hist_pdf(stat_ux, 300)
    fig, ax = plt.subplots()
    ax.plot(centers_ux, pdf_ux, "k")
    xlabel = r"$\partial u_1/\partial x \,/\, (u_\zeta/L_\zeta)$"
    title = "PDF full scale velocity gradient"
    ax.set_xlabel(xlabel); ax.set_ylabel("PDF"); ax.set_title(title)
    figdata["fig18"] = _figdata(title, xlabel, "PDF", centers_ux, pdf_ux, norm=norm)
    _savefig(fig, save_dir, "fig18", figdata["fig18"])

    # vorticity
    stat_w = Wstack.ravel() / (vel_scale / length)
    centers_w, pdf_w = _hist_pdf(stat_w, 200)
    pdf_w_sm = _smooth(pdf_w)
    mean_w, std_w = np.mean(stat_w), np.std(stat_w)
    gauss_w = _gaussian_pdf(centers_w, mean_w, std_w)
    fig, ax = plt.subplots()
    ax.semilogy(centers_w, pdf_w_sm, "k")
    ax.semilogy(centers_w, gauss_w, "r--")
    title = "PDF full scale vorticity"
    ax.set_xlabel("w*L_zeta/u_zeta"); ax.set_ylabel("PDF"); ax.set_title(title)
    # 'pdf' is the smoothed curve, i.e. what the figure actually draws; the raw
    # histogram goes alongside it rather than being dropped.
    figdata["fig19"] = _figdata(title, "w*L_zeta/u_zeta", "PDF", centers_w,
                                {"pdf": pdf_w_sm, "pdf_raw": pdf_w, "gaussian": gauss_w},
                                yscale="log",
                                labels={"pdf": "measured (smoothed)",
                                        "pdf_raw": "measured (unsmoothed, not drawn)",
                                        "gaussian": "Gaussian fit"},
                                norm=norm)
    _savefig(fig, save_dir, "fig19", figdata["fig19"])

    # order
    stat_q = Qstack.ravel()
    centers_q, pdf_q = _hist_pdf(stat_q, 200)
    fig, ax = plt.subplots()
    ax.semilogy(centers_q, pdf_q, "g")
    title = "PDF full scale order"
    ax.set_xlabel("Q"); ax.set_ylabel("PDF"); ax.set_title(title)
    figdata["fig20"] = _figdata(title, "Q", "PDF", centers_q, pdf_q, yscale="log")
    _savefig(fig, save_dir, "fig20", figdata["fig20"])

    return figdata


# ---------------------------------------------------------------------------
# Figure 23: isotropic power spectrum of each force term
# ---------------------------------------------------------------------------

_FORCE_LABELS = [
    ("visc", r"viscous  $\nabla\cdot(2\mu S)$", "tab:blue", "-"),
    ("conv", r"convective  $\rho\,u\cdot\nabla u$", "tab:green", "-"),
    ("act", r"active  $\zeta_2\,Q\cdot(\nabla\cdot Q)$", "tab:red", "-"),
    ("elas", r"elastic/backflow  $\nabla\cdot\sigma_{el}$", "tab:orange", "-"),
    ("fric", r"friction  $-\Gamma_f\,u$", "tab:purple", "-"),
    ("total", "sum of all terms", "k", "--"),
]


def _is_zero_channel(key, y):
    """The friction channel is identically zero in frictionless runs; drawing it
    would only add a dead legend entry (and -inf on a log axis)."""
    return key == "fric" and not np.any(np.asarray(y))


def plot_kinetic_energy_spectrum(combined, save_dir, slopes=((-1, 'k^{-1}'), (-3, 'k^{-3}'))):
    """Figure 26: the kinetic energy spectrum E(k), plain Fourier version.

    This is the isotropic shell-averaged |u(k)|^2/2 that radial_spectrum_2d
    already computes per frame (`EFk`), time-averaged over the frames by
    load_combined. It is the same curve that figs 10-12 overlay in green on
    the wavelet contours, plotted on its own and unnormalised.

    By Parseval sum_k E(k) = <|u|^2>/2 = `kinenergy`, up to the mean flow,
    which is removed before transforming -- that identity is checked below and
    printed, so a broken normalisation shows up immediately rather than as a
    plausible-looking curve.

    The faint guides are references, not fits: k^-1 is what Alert et al. 2020
    report for defect-free active nematics, k^-3 is the 2D enstrophy-cascade
    slope. Carenza et al. 2020 find NO power law in the full
    nemato-hydrodynamic model, so do not expect these to be followed.
    """
    K = combined["K"]
    E = combined["EFk_mean"]
    kmax = combined["LX"] // 2 if combined.get("LX") else int(len(K) / np.sqrt(2))
    sel = (K >= 1) & (K <= kmax)
    k, Ek = K[sel], E[sel]

    # Parseval check: the shell sum must return the kinetic energy per unit
    # mass. EFk is built from the mean-subtracted velocity, so the mean flow is
    # the only thing allowed to be missing.
    total = float(E.sum())
    ke = float(np.mean(combined["kinenergy"]))
    print(f"fig27: sum_k E(k) = {total:.6e} vs <kinenergy> = {ke:.6e} "
          f"(ratio {total / ke:.4f}; the gap is the mean flow)")

    fig, ax = plt.subplots()
    ax.loglog(k, Ek, "-", color="tab:blue", lw=2, label="$E(k)$")

    # anchor each guide to the spectrum near its peak so it sits on the data
    ipk = int(np.argmax(Ek))
    for power, lab in slopes:
        ref = Ek[ipk] * (k / k[ipk]) ** power
        ax.loglog(k, ref, ":", color="0.55", lw=1.2)
        ax.annotate(f"${lab}$", xy=(k[-1], ref[-1]), color="0.4", fontsize=8,
                    xytext=(-26, 4), textcoords="offset points")
    ax.set_ylim(max(Ek.min(), Ek.max() * 1e-8), Ek.max() * 3)

    ax.set_xlabel("$k$   (shell index)")
    ax.set_ylabel("$E(k)$")
    title = "kinetic energy spectrum"
    activity = {kk: combined[kk] for kk in ("zeta", "zeta2", "friction") if kk in combined}
    if activity:
        title += "  (" + ", ".join(f"{kk}={v:g}" for kk, v in activity.items()) + ")"
    ax.set_title(title)
    ax.legend(fontsize=8)

    figdata = {"fig27": _figdata(
        title, "k", "E(k)", k, Ek, xscale="log", yscale="log",
        labels={"E": "kinetic energy spectrum"},
        scalars=dict(sum_Ek=total, kinenergy=ke, ratio=total / ke),
        norm=dict(length=combined["length"], **activity))}
    _savefig(fig, save_dir, "fig27", figdata["fig27"])
    return figdata


def plot_force_spectra(combined, save_dir):
    """Figure 23: isotropic power spectrum of every term in the momentum
    equation, on one set of axes.

    Each curve is the shell-averaged |F(k)|^2 of one force field, computed
    per frame by radial_spectrum_2d (the same anti-aliased shell binning used
    for the velocity/vorticity/order spectra) and averaged over frames. It
    answers "at which scales does each term live", which the scalar
    dissipation/activesource/elasticsource numbers cannot.

    Note radial_spectrum_2d applies the factor 1/2 for a two-component
    field, as it does for the kinetic-energy spectrum -- a constant, so it
    shifts every curve here equally.

    `total` is the sum of the four force fields before transforming, so the
    gap between it and the individual curves is genuine cancellation between
    terms at that scale, not a plotting artifact. It is not itself a solver
    quantity: the solver's own force excludes the viscous term, which is
    implicit in the LB collision.

    Skipped for snapshots written before these spectra existed.
    """
    K = combined["K"]
    length = combined["length"]

    # K runs to ceil(sqrt(2)*LX/2), i.e. into the corners of the Fourier
    # square, where the shells are only partly filled and the last few are
    # empty. Those zeros drag a log axis down by tens of decades and squash
    # everything real into the top sliver, so cut at the Nyquist wavenumber.
    # K = 0 goes too: the mean is subtracted before transforming, so that bin
    # is ~1e-38 rather than exactly 0, which a log axis happily includes and
    # which then sets the y-limit 30 decades below anything real.
    kmax = combined["LX"] // 2 if combined.get("LX") else int(len(K) / np.sqrt(2))
    sel = (K >= 1) & (K <= kmax)
    K = K[sel]
    x = K * length

    fig, ax = plt.subplots()
    xs, ys, labels = {}, {}, {}
    for key, label, color, style in _FORCE_LABELS:
        name = f"EF_force_{key}"
        if name not in combined:
            continue
        y = combined[name][sel]
        if _is_zero_channel(key, y):
            continue
        with np.errstate(divide="ignore"):
            ax.loglog(x, y, style, color=color, lw=2 if style == "-" else 1.6, label=label)
        xs[key] = x
        ys[key] = y
        labels[key] = label

    ax.set_xlabel(r"$k\,L_\zeta$")
    ax.set_ylabel(r"$E_F(k)$   (force power spectrum)")
    title = "force spectra by term"
    activity = {k: combined[k] for k in ("zeta", "zeta2", "friction") if k in combined}
    if activity:
        title += "  (" + ", ".join(f"{k}={v:g}" for k, v in activity.items()) + ")"
    ax.set_title(title)
    ax.legend(fontsize=8)

    figdata = {"fig23": _figdata(title, r"$k\,L_\zeta$", "E_F(k)", xs, ys,
                                xscale="log", yscale="log", labels=labels,
                                norm=dict(length=length, **activity))}
    _savefig(fig, save_dir, "fig23", figdata["fig23"])
    return figdata


# ---------------------------------------------------------------------------
# Figure 24: signed spectral work of each force term
# ---------------------------------------------------------------------------

_BALANCE_TERMS = [
    ("advp", r"advection + pressure", "0.45", "-"),
    ("visc", r"viscosity  $S^{visc}_k$", "k", "-"),
    ("act", r"activity  $S^{act}_k$", "tab:orange", "-"),
    ("elas", r"elasticity  $S^{el}_k$", "tab:red", "-"),
    ("fric", r"friction  $S^{fr}_k$", "tab:purple", "-"),
]


def _term_label(label, y):
    """Legend text for one balance term: signed shell sum, and the sum of
    magnitudes beside it.

    The signed sum is what the budget cares about, but it hides the size of a
    term that changes sign across k -- advection+pressure and elasticity both
    do, and advection in particular nearly cancels to zero while still moving
    real energy between shells. Sum|.| is that gross magnitude.
    """
    y = np.asarray(y, dtype=float)
    return rf"{label}   ($\Sigma$={y.sum():+.2e}, $\Sigma|\cdot|$={np.abs(y).sum():.2e})"


def _balance_curves(combined):
    """Per-shell contributions to dE_k/dt, following Carenza et al. 2020
    EPL 132 44003 eq (4):

        dE_k/dt + T_k = S^visc_k + S^el_k + S^act_k

    with T_k built from their hydrodynamic flux J = rho*(u.grad)u + grad p.
    Everything is returned in the dE/dt convention -- the sign each term
    carries on the RHS of the momentum equation -- so the four curves sum to
    dE_k/dt, which is ~0 in a steady state. That means the advection and
    pressure terms appear as -<u.J>, i.e. with the opposite sign to the raw
    force co-spectra of fig 23.

    They evaluate S_k as 2*pi*i*<v*_k (x) k : sigma_k>/L, i.e. contracting the
    stress in Fourier space; taking the divergence in real space with the
    solver's own stencil and then transforming (what we do) is the same
    quantity, and matches the solver's discretisation exactly.
    """
    K = combined["K"]
    kmax = combined["LX"] // 2 if combined.get("LX") else int(len(K) / np.sqrt(2))
    sel = (K >= 1) & (K <= kmax)
    curves = {}
    for key, label, color, style in _BALANCE_TERMS:
        name = f"EW_force_{key}"
        if name in combined and not _is_zero_channel(key, combined[name][sel]):
            curves[key] = combined[name][sel]
    return K[sel], curves, sel


def plot_force_work_spectra(combined, save_dir):
    """Figure 24: the Fourier-space energy balance over the full dynamic
    range (symlog y).

    Same data as fig 25, which is the linear-axis version matching the layout
    of Carenza et al. fig 3; a log-scaled y is needed here because the
    advection/pressure term is orders of magnitude below the others and
    invisible on a linear axis.
    """
    k, curves, _ = _balance_curves(combined)
    length = combined["length"]

    fig, ax = plt.subplots()
    xs, ys, labels = {}, {}, {}
    peak = 0.0
    for key, label, color, style in _BALANCE_TERMS:
        if key not in curves:
            continue
        y = curves[key]
        lab = _term_label(label, y)
        ax.plot(k, y, style, color=color, lw=1.8, label=lab)
        xs[key], ys[key], labels[key] = k, y, lab
        peak = max(peak, float(np.abs(y).max()))
    total = sum(curves.values())
    tlab = _term_label("sum, 0 if closed", total)
    ax.plot(k, total, "--", color="tab:blue", lw=1.6, label=tlab)
    xs["total"], ys["total"], labels["total"] = k, total, tlab

    ax.axhline(0.0, color="0.7", lw=0.8, zorder=0)
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=max(peak, 1e-30) / 1e4)
    ax.set_xlabel("$k$   (shell index)")
    ax.set_ylabel(r"contribution to $dE_k/dt$")
    title = "Fourier-space energy balance (symlog)"
    activity = {kk: combined[kk] for kk in ("zeta", "zeta2", "friction") if kk in combined}
    if activity:
        title += "  (" + ", ".join(f"{kk}={v:g}" for kk, v in activity.items()) + ")"
    ax.set_title(title)
    ax.legend(fontsize=7)

    figdata = {"fig24": _figdata(title, "k", "dE_k/dt contribution", xs, ys,
                                xscale="log", yscale="symlog", labels=labels,
                                scalars={kk: float(np.sum(v)) for kk, v in ys.items()},
                                norm=dict(length=length, **activity))}
    _savefig(fig, save_dir, "fig24", figdata["fig24"])
    return figdata


def plot_energy_balance_linear(combined, save_dir):
    """Figure 25: reproduction of Carenza et al. 2020 EPL 132 44003 fig 3 --
    the scale-by-scale energy balance on a linear vertical axis.

    Linear y is the point: it shows at a glance whether the terms balance
    locally in k (their conclusion for active nematics: activity is dissipated
    at the scale where it is injected, with no cascade), which a log axis
    obscures. x is log, as in their figure.

    Their fig 3 is drawn for dipolar activity (sigma_act = -zeta*Q); this run
    is purely quadrupolar (zeta = 0, zeta2 > 0), so the activity curve is the
    quadrupolar force -- the closest analogue, not the same term.
    """
    k, curves, _ = _balance_curves(combined)
    length = combined["length"]

    fig, ax = plt.subplots()
    xs, ys, labels = {}, {}, {}
    for key, label, color, style in _BALANCE_TERMS:
        if key not in curves:
            continue
        y = curves[key]
        lab = _term_label(label, y)
        ax.plot(k, y, style, color=color, lw=1.8, label=lab)
        xs[key], ys[key], labels[key] = k, y, lab
    total = sum(curves.values())
    # Sum over shells of the sum over terms: 0 means the budget closes. It is
    # NOT labelled dE_k/dt -- the kinetic energy is measurably steady, so the
    # true dE_k/dt is ~0 and any departure here is unaccounted-for energy.
    tlab = _term_label("sum, 0 if closed", total)
    ax.plot(k, total, "--", color="tab:blue", lw=1.4, label=tlab)
    xs["total"], ys["total"], labels["total"] = k, total, tlab

    ax.axhline(0.0, color="0.7", lw=0.8, zorder=0)
    ax.set_xscale("log")
    # Trim the dead tail: past the last shell carrying ~0.1% of the peak the
    # curves are flat zero, and on a linear y-axis that is just empty width.
    stack = np.abs(np.array([v for v in curves.values()]))
    signif = np.where(stack.max(axis=0) > 1e-3 * stack.max())[0]
    if len(signif):
        ax.set_xlim(k[0], k[min(len(k) - 1, signif[-1] + 2)])
    ax.set_xlabel("$k$   (shell index)")
    ax.set_ylabel("Power")
    title = "energy balance in Fourier space"
    activity = {kk: combined[kk] for kk in ("zeta", "zeta2", "friction") if kk in combined}
    if activity:
        title += "  (" + ", ".join(f"{kk}={v:g}" for kk, v in activity.items()) + ")"
    ax.set_title(title)
    ax.legend(fontsize=7)

    figdata = {"fig25": _figdata(title, "k", "Power", xs, ys,
                                xscale="log", yscale="linear", labels=labels,
                                scalars={kk: float(np.sum(v)) for kk, v in ys.items()},
                                norm=dict(length=length, **activity))}
    _savefig(fig, save_dir, "fig25", figdata["fig25"])
    return figdata


# ---------------------------------------------------------------------------
# Figure 26: cumulative spectral energy flux -- the cascade diagnostic
# ---------------------------------------------------------------------------

def plot_spectral_flux(combined, save_dir):
    """Figure 26: cumulative energy flux through wavenumber k,

        Pi_X(k) = - sum_{k' <= k} S_X(k')

    for each term X. This is the standard cascade diagnostic: a **plateau** in
    Pi over a range of k means a constant energy flux across that range, i.e. a
    cascade. Pi > 0 is a direct (large -> small) flux, Pi < 0 an inverse one.
    A term that merely injects or removes energy locally in k gives a
    monotonically ramping Pi with no plateau, not a cascade.

    Only advection+pressure and elasticity can transfer energy between scales;
    activity and viscosity are a source and a sink. They are all drawn anyway,
    because a source/sink whose Pi ramps over the same range as another term's
    plateau is exactly how you tell local balance from a cascade.

    Carenza et al. 2020 (EPL 132 44003) find no hydrodynamic cascade in active
    nematics -- advection is negligible -- but report a small inverse transfer
    from the elastic term, which is the curve to watch here.
    """
    k, curves, _ = _balance_curves(combined)
    length = combined["length"]

    fig, ax = plt.subplots()
    xs, ys, labels = {}, {}, {}
    for key, label, color, style in _BALANCE_TERMS:
        if key not in curves:
            continue
        flux = -np.cumsum(curves[key])
        lab = f"{label}"
        ax.plot(k, flux, style, color=color, lw=1.8, label=lab)
        xs[key], ys[key], labels[key] = k, flux, lab
    tot_flux = -np.cumsum(sum(curves.values()))
    ax.plot(k, tot_flux, "--", color="tab:blue", lw=1.4,
            label=f"sum, 0 if closed  (end = {tot_flux[-1]:+.3e})")
    xs["total"], ys["total"], labels["total"] = k, tot_flux, "sum, 0 if closed"

    ax.axhline(0.0, color="0.7", lw=0.8, zorder=0)
    ax.set_xscale("log")
    ax.set_xlabel("$k$   (shell index)")
    ax.set_ylabel(r"$\Pi(k) = -\sum_{k'\leq k} S(k')$")
    title = "cumulative spectral flux (plateau = cascade)"
    activity = {kk: combined[kk] for kk in ("zeta", "zeta2", "friction") if kk in combined}
    if activity:
        title += "  (" + ", ".join(f"{kk}={v:g}" for kk, v in activity.items()) + ")"
    ax.set_title(title)
    ax.legend(fontsize=7)

    figdata = {"fig26": _figdata(title, "k", "Pi(k)", xs, ys,
                                xscale="log", yscale="linear", labels=labels,
                                scalars={kk: float(v[-1]) for kk, v in ys.items()},
                                norm=dict(length=length, **activity))}
    _savefig(fig, save_dir, "fig26", figdata["fig26"])
    return figdata


# ---------------------------------------------------------------------------
# Figure 21: joint histogram of the velocity-gradient invariants
# ---------------------------------------------------------------------------

def plot_strain_rotation_histogram(combined, save_dir, nbins=200, qhi=99.5):
    """Figure 21: joint PDF of strain (S_ij S_ij / 2) against rotation
    (w^2 / 4), the 2D stand-in for the 3D Q-R plane.

    The second invariant of the velocity gradient is Q = w^2/4 - S_ijS_ij/2,
    i.e. the difference of these two axes, so the diagonal y = x is the Q = 0
    (Okubo-Weiss) line: above it the flow is rotation-dominated (vortex
    cores), below it strain-dominated.

    There is deliberately no R axis. For a strictly 2D flow the third
    invariant vanishes identically -- embedding the 2x2 gradient tensor in 3D
    leaves a zero row and column, so det(A_3x3) = 0 -- and Cayley-Hamilton
    makes tr(A^3) = t^3 - 3td a function of the trace and determinant, so any
    "R" built from a 2x2 tensor carries no information the (P, Q) pair
    doesn't already have. Measured on frame 300 of the LX=2048 run,
    rms(R)/rms(Q)^(3/2) = 0.03, and that residual comes from the leftover
    numerical divergence rather than from the flow.

    Needs the per-frame `strain2` field, which snapshots written before it was
    added don't carry -- see load_combined.
    """
    length = combined["length"]
    Wstack = combined["Wstack"]
    Sstack = combined["Sstack"]

    # Time-mean strain magnitude: the conventional normalization for this
    # plane, and it puts the Q = 0 line at 45 degrees.
    s2_mean = float(np.mean(combined["strain2_mean"]))

    # Bin edges from the first frame's percentiles, then accumulate the
    # histogram frame by frame. Pooling first would build a ~500M-element
    # pair of temporaries at LX=2048 for an identical result.
    # One shared range for both axes, so Q = 0 is a true 45-degree diagonal and
    # equal distances from it mean equally strain- or rotation-dominated.
    #
    # The percentile is taken over a subsample of EVERY frame, not over the
    # first frame alone: on the near-quiescent zQ0.01 run the first frame is
    # wholly unrepresentative of the rest and a first-frame range put 79% of
    # the samples outside the box. Striding rather than pooling in full keeps
    # this to a few million values instead of ~500M at LX=2048, which is far
    # more than a 99.5th percentile needs.
    stride = max(1, Sstack[0].size // 20000)
    x0 = np.concatenate([S.ravel()[::stride] for S in Sstack]) / (2 * s2_mean)
    y0 = np.concatenate([W.ravel()[::stride] ** 2 for W in Wstack]) / (4 * s2_mean)
    hi = float(max(np.percentile(x0, qhi), np.percentile(y0, qhi)))
    edges = np.linspace(0, hi, nbins + 1)

    counts = np.zeros((nbins, nbins))
    rotation_dominated = 0
    clipped = 0
    npoints = 0
    for Sframe, Wframe in zip(Sstack, Wstack):
        x = Sframe.ravel() / (2 * s2_mean)
        y = Wframe.ravel() ** 2 / (4 * s2_mean)
        counts += np.histogram2d(x, y, bins=(edges, edges))[0]
        rotation_dominated += int(np.count_nonzero(y > x))
        clipped += int(np.count_nonzero((x > hi) | (y > hi)))
        npoints += x.size

    # The percentile cut keeps the far tail from flattening the whole plot;
    # say how much it drops rather than letting it look like full coverage.
    print(f"fig21: binned to [0, {hi:.3g}] on both axes, "
          f"{clipped / npoints:.3%} of samples outside")

    centers = 0.5 * (edges[:-1] + edges[1:])
    xc = yc = centers
    pdf = counts / (counts.sum() * np.diff(edges)[0] ** 2)

    fig, ax = plt.subplots()
    masked = np.ma.masked_where(pdf <= 0, pdf)  # LogNorm can't take zeros
    mesh = ax.pcolormesh(xc, yc, masked.T, norm=LogNorm(), shading="gouraud",
                         cmap="magma")
    fig.colorbar(mesh, ax=ax, label="joint PDF")

    # The diagonal crosses both the dark end of the colormap and the empty
    # white corner, so plain white would vanish over part of its own length --
    # outline it (and the label) instead of picking one background to lose to.
    ax.plot([0, hi], [0, hi], "w--", lw=1.6,
            path_effects=[pe.Stroke(linewidth=2.6, foreground="k"), pe.Normal()])
    # Anchored low on the diagonal: the tail sets `hi`, so the upper half of
    # the box is mostly empty and a label out there reads as detached. Boxed
    # rather than stroked -- an outline heavy enough to carry over the dark end
    # of the colormap closes up the glyphs at this size.
    ax.annotate("$Q=0$", xy=(0.22 * hi, 0.22 * hi), xytext=(10, -20),
                textcoords="offset points", color="k", fontsize=10, rotation=45,
                bbox=dict(boxstyle="round,pad=0.25", fc="w", ec="0.5", alpha=0.85))
    ax.set_xlim(0, hi); ax.set_ylim(0, hi)
    ax.set_aspect("equal")
    xlabel = r"$S_{ij}S_{ij}/2\,/\,\langle S_{ij}S_{ij}\rangle$  (strain)"
    ylabel = r"$\omega^2/4\,/\,\langle S_{ij}S_{ij}\rangle$  (rotation)"
    title = f"strain vs rotation, {rotation_dominated / npoints:.1%} rotation-dominated"
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title)

    figdata = {"fig21": _figdata(
        title, xlabel, ylabel,
        {"q_zero": [0, hi]}, {"q_zero": [0, hi]},
        labels={"q_zero": "$Q=0$"},
        # z unmasked and indexed z[i, j] <-> x[i], y[j]; the figure draws z.T
        # because pcolormesh wants (row, col) = (y, x).
        surface={"x": xc, "y": yc, "z": pdf},
        scalars=dict(rotation_dominated_fraction=rotation_dominated / npoints,
                     axis_max=hi, clipped_fraction=clipped / npoints,
                     strain2_mean=s2_mean, nsamples=npoints),
        norm=dict(strain2_mean=s2_mean),
    )}
    _savefig(fig, save_dir, "fig21", figdata["fig21"])
    return figdata


# ---------------------------------------------------------------------------
# Integral length scale / Reynolds / Peclet numbers
# ---------------------------------------------------------------------------

def compute_integral_scales(combined):
    """Lint, Re, Pe -- matching the original's page-592-Davidson definition
    Lint = sqrt(2*vel_scale^2/mean(enstrophy)).
    """
    vel_scale = np.sqrt(2 * np.mean(combined["kinenergy"]))
    Lint = np.sqrt(2 * vel_scale**2 / np.mean(combined["enstrophy"]))
    Re = combined["rho"] * vel_scale * Lint / combined["mu"]
    Pe = vel_scale * Lint / (combined["Gamma"] * combined["Kp"])
    return dict(vel_scale=vel_scale, Lint=Lint, Re=Re, Pe=Pe)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def make_all_plots(out_dir, save_dir=None):
    """Load combined.npz from out_dir and reproduce every figure group from
    the original MATLAB driver, saved as fig<N>.png under save_dir (defaults
    to out_dir).

    Each figure also gets a fig<N>.pickle beside its PNG holding the data
    plotted (title/labels/x/y, see _figdata). Returns those dicts too, keyed by
    figure name, so a caller already in this session doesn't have to load them
    back off disk.
    """
    combined = load_combined(out_dir)
    if save_dir is None:
        save_dir = out_dir
    os.makedirs(save_dir, exist_ok=True)

    figdata = {}
    figdata.update(plot_wavelet_coefficient_stats(combined, save_dir))
    figdata.update(plot_spectral_pdf_contours(combined, save_dir))
    figdata.update(plot_transfer_pdf_contours(combined, save_dir))
    figdata.update(plot_fullscale_pdfs(combined, save_dir))
    # EFk has been written by every version of the analysis, so unlike the
    # force spectra this needs no availability guard.
    figdata.update(plot_kinetic_energy_spectrum(combined, save_dir))
    if "EF_force_visc" in combined:
        figdata.update(plot_force_spectra(combined, save_dir))
        figdata.update(plot_force_work_spectra(combined, save_dir))
        figdata.update(plot_energy_balance_linear(combined, save_dir))
        figdata.update(plot_spectral_flux(combined, save_dir))
    else:
        print("figs 23/24 skipped: no EF_force_* in snapshots -- re-run the analysis "
              "with clear=True to write them")
    if "Sstack" in combined:
        figdata.update(plot_strain_rotation_histogram(combined, save_dir))
    else:
        print("fig21 skipped: no strain2 in snapshots -- re-run the analysis "
              "with clear=True to write it")

    scales = compute_integral_scales(combined)
    print(f"vel_scale = {scales['vel_scale']:.6g}")
    print(f"Lint = {scales['Lint']:.6g}")
    print(f"Re = {scales['Re']:.6g}")
    print(f"Pe = {scales['Pe']:.6g}")
    print(f"wrote {len(figdata)} figures + .pickle data files to {save_dir}")
    return combined, scales, figdata


if __name__ == "__main__":
    import sys

    out_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    save_dir = sys.argv[2] if len(sys.argv) > 2 else None
    make_all_plots(out_dir, save_dir)
