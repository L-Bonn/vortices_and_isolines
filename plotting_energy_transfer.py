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
  14,15,16     -- linear PDF contour of the wavelet transfer functions
                  (TauV, Tau, TauA) with the mean +/- 95% band overlaid
  17,18,19,20  -- full-domain (non-wavelet) PDFs of velocity, velocity
                  gradient, vorticity, and order, vs a Gaussian fit where
                  the original overlaid one
  30           -- standalone log-normal reconstruction check for the
                  enstrophy spectrum (diagnostic, kept from the original)

Also prints the derived integral length scale, Reynolds number, and Peclet
number (Lint, Re, Pe), as the original did.

Note: the original's figure 16 (TauA contour) plots Tau's PDF instead of
TauA's own (a copy-paste bug -- see figure(16) in postproc_2Dv4_lowac.m).
Fixed here since each transfer function naturally uses its own
reconstruction (see plot_transfer_pdf_contours).
"""

import os
import glob

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
    for s in range(1, S + 1):
        for key in ("E_u", "E_w", "E_q", "uwave", "omegawave", "qwave", "TauV", "Tau", "TauA"):
            name = f"{key}_scale{s}"
            combined[name] = np.concatenate([snap[name].ravel() for snap in snapshots])

    return combined


def _savefig(fig, save_dir, name):
    fig.savefig(os.path.join(save_dir, f"{name}.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def _hist_pdf(x, nbins):
    """Normalized histogram (density integrates to 1 via trapz over bin
    centers), matching the original's hist(...)/trapz(...) normalization.
    """
    counts, edges = np.histogram(x, bins=nbins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    counts = counts.astype(float)
    return centers, counts / np.trapz(counts, centers)


def _smooth(y, window=5):
    """Moving-average smoother, matching MATLAB's smooth() default (span 5)."""
    y = np.asarray(y, dtype=float)
    if window < 2 or len(y) < window:
        return y
    kernel = np.ones(window) / window
    pad = window // 2
    ypad = np.pad(y, pad, mode="edge")
    return np.convolve(ypad, kernel, mode="valid")[: len(y)]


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
    pdf_lin = pdf_lin / np.trapz(pdf_lin, np.exp(grid))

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
    pdf_int = pdf_int / np.trapz(pdf_int, grid)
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

    for stats, pdf_fig, mean_fig, kurt_fig, pdf_xlabel, pdf_title, mean_ylabel, mean_title, kurt_ylabel, kurt_title in groups:
        scales = sorted(stats)

        fig, ax = plt.subplots()
        for s in scales:
            st = stats[s]
            ax.semilogy(st["centers"] / st["std"], st["pdf"])
        ax.set_xlabel(pdf_xlabel); ax.set_ylabel("PDF"); ax.set_title(pdf_title)
        _savefig(fig, save_dir, f"fig{pdf_fig}")

        fig, ax = plt.subplots()
        ax.plot(kappa * length, [stats[s]["mean"] for s in scales], "o-")
        ax.set_xlabel("kappa*L_zeta"); ax.set_ylabel(mean_ylabel); ax.set_title(mean_title)
        _savefig(fig, save_dir, f"fig{mean_fig}")

        fig, ax = plt.subplots()
        ax.plot(kappa * length, [stats[s]["kurt"] for s in scales], "s-")
        ax.set_xlabel("kappa*L_zeta"); ax.set_ylabel(kurt_ylabel); ax.set_title(kurt_title)
        _savefig(fig, save_dir, f"fig{kurt_fig}")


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
                ax30.loglog(np.exp(grid), pdf_grid, "o-")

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
        _savefig(fig, save_dir, f"fig{spec['fignum']}")

    ax30.set_xlabel("E_w"); ax30.set_ylabel("PDF (reconstructed)")
    _savefig(fig30, save_dir, "fig30")


# ---------------------------------------------------------------------------
# Figures 14, 15, 16: wavelet transfer-function PDF contours
# ---------------------------------------------------------------------------

def plot_transfer_pdf_contours(combined, save_dir, nint=50):
    """Figures 14 (TauV), 15 (Tau), 16 (TauA): linear-space PDF contour of
    the wavelet transfer functions vs scale, with the mean +/- 95% band
    overlaid.
    """
    kappa = combined["kappa"]
    length = combined["length"]
    mu = combined["mu"]
    S = len(kappa)
    vel_scale = np.sqrt(2 * np.mean(combined["kinenergy"]))
    norm = mu * vel_scale**2 / length  # matches the original: all three use the viscous normalization
    nbins_base = [200, 100, 100, 50, 5, 15, 10, 8, 4]
    kappa_len = kappa * length

    for key, fignum in [("TauV", 14), ("Tau", 15), ("TauA", 16)]:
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
        ax.set_xlabel("kappa*length"); ax.set_ylabel(key)
        _savefig(fig, save_dir, f"fig{fignum}")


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

    Ustack = combined["Ustack"]  # (frame, y, x)
    Wstack = combined["Wstack"]
    Qstack = combined["Qstack"]

    # velocity
    stat_u = Ustack.ravel() / vel_scale
    centers_u, pdf_u = _hist_pdf(stat_u, 200)
    mean_u, std_u = np.mean(stat_u), np.std(stat_u)
    fig, ax = plt.subplots()
    ax.semilogy(centers_u, pdf_u, "k")
    ax.semilogy(centers_u, _gaussian_pdf(centers_u, mean_u, std_u), "r--")
    ax.set_xlabel("u/u_zeta"); ax.set_ylabel("PDF"); ax.set_title("PDF full scale velocity")
    _savefig(fig, save_dir, "fig17")

    # velocity gradient: du/dx per frame (axis=2 is "x", matching grad2's
    # axis convention), then pooled across all frames
    dudx = np.gradient(Ustack, h, axis=2)
    stat_ux = dudx.ravel() * length / vel_scale
    centers_ux, pdf_ux = _hist_pdf(stat_ux, 300)
    fig, ax = plt.subplots()
    ax.plot(centers_ux, pdf_ux, "k")
    ax.set_xlabel(r"$\partial u_1/\partial x \,/\, (u_\zeta/L_\zeta)$")
    ax.set_ylabel("PDF"); ax.set_title("PDF full scale velocity gradient")
    _savefig(fig, save_dir, "fig18")

    # vorticity
    stat_w = Wstack.ravel() / (vel_scale / length)
    centers_w, pdf_w = _hist_pdf(stat_w, 200)
    pdf_w_sm = _smooth(pdf_w)
    mean_w, std_w = np.mean(stat_w), np.std(stat_w)
    fig, ax = plt.subplots()
    ax.semilogy(centers_w, pdf_w_sm, "k")
    ax.semilogy(centers_w, _gaussian_pdf(centers_w, mean_w, std_w), "r--")
    ax.set_xlabel("w*L_zeta/u_zeta"); ax.set_ylabel("PDF"); ax.set_title("PDF full scale vorticity")
    _savefig(fig, save_dir, "fig19")

    # order
    stat_q = Qstack.ravel()
    centers_q, pdf_q = _hist_pdf(stat_q, 200)
    fig, ax = plt.subplots()
    ax.semilogy(centers_q, pdf_q, "g")
    ax.set_xlabel("Q"); ax.set_ylabel("PDF"); ax.set_title("PDF full scale order")
    _savefig(fig, save_dir, "fig20")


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
    """
    combined = load_combined(out_dir)
    if save_dir is None:
        save_dir = out_dir
    os.makedirs(save_dir, exist_ok=True)

    plot_wavelet_coefficient_stats(combined, save_dir)
    plot_spectral_pdf_contours(combined, save_dir)
    plot_transfer_pdf_contours(combined, save_dir)
    plot_fullscale_pdfs(combined, save_dir)

    scales = compute_integral_scales(combined)
    print(f"vel_scale = {scales['vel_scale']:.6g}")
    print(f"Lint = {scales['Lint']:.6g}")
    print(f"Re = {scales['Re']:.6g}")
    print(f"Pe = {scales['Pe']:.6g}")
    return combined, scales


if __name__ == "__main__":
    import sys

    out_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    save_dir = sys.argv[2] if len(sys.argv) > 2 else None
    make_all_plots(out_dir, save_dir)
