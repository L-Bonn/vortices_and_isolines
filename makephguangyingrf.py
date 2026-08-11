import numpy as np
import matplotlib.pyplot as plt
import glob
import os
import pickle
from multiprocessing import Pool
from scipy.stats import binned_statistic
from pathlib import Path
import pandas as pd

rng = np.random.default_rng()


def power_spectrum2D(image, logbin=False):
    
    npix = image.shape[0]
    assert image.shape[0] == image.shape[1]
    fourier_image = np.fft.fft2(image)
    fourier_amplitudes = np.abs(fourier_image)**2 # same as x*x^+
    kfreq = np.fft.fftfreq(npix) * npix
    kfreq2D = np.meshgrid(kfreq, kfreq)
    
    
    knrm = np.sqrt(kfreq2D[0]**2 + kfreq2D[1]**2)
    knrm = knrm.flatten()
    fourier_amplitudes = fourier_amplitudes.flatten()
    
    if logbin:
        kbins = np.linspace(np.log(0.5), np.log(npix//2+1), num=int(npix/10))
        kvals = np.exp(0.5 * (kbins[1:] + kbins[:-1])) # maybe adjust for log plot?
        kbins = np.exp(kbins)
    else:
        kbins = np.arange(0.5, npix//2+1, 1.)
        kvals = 0.5 * (kbins[1:] + kbins[:-1]) # maybe adjust for log plot?


    Abins, _, _ = binned_statistic(knrm, fourier_amplitudes, statistic = "mean", bins = kbins)
    #Abins, _, _ = binned_statistic(knrm, fourier_amplitudes, statistic = "sum", bins = kbins)
    #Abins *= np.pi * (kbins[1:]**2 - kbins[:-1]**2)
    
    return kvals, Abins


def Ak_power(a):
    def retfunc(k):
        return k**a
    return retfunc


def P_single(k, size=2):
    return 1*np.exp(-.5*(k-size)**2/.01**2)

def Ak_white(k):
    return np.ones_like(k)

def perturb_g_p3(g, epsilon=0.02):
    gn = copy.copy(g)
    scale = gn.std()
    gnorm = gn/scale
    gnorm_perturbed = gnorm + epsilon*gnorm**3
    g_perturbed = gnorm_perturbed*scale
    return g_perturbed

def A_data_interp(kdoublesided, A_datadoublesided):
    def retfunc(k):
        return np.interp(k, kdoublesided*2*np.pi/len(kdoublesided), A_datadoublesided)
    return retfunc

#https://nkern.github.io/posts/2024/grfs_and_ffts/
def sim_grf(box, dL, pk_func, power=False):
    """
    box : 2D ndarray
    dL : pixel length
    """
    N = len(box)
    
    # k spectrum of each axis
    k = np.fft.fftshift(np.fft.fftfreq(N, dL).astype(np.float32) * 2 * np.pi)

    # get 2D grid
    KX, KY = np.meshgrid(k, k, indexing='ij')

    # get K magnitude
    KMAG = (np.sqrt(KX**2 + KY**2))

    # evaluate the pk function
    pk = pk_func(KMAG)
    if power: # need to avoid /0
        pk[int(N/2), int(N/2)] = 0
    # normalize by the noise equivalent bandwidth scaling (see below for explanation)
    pk /= np.sqrt(dL**2)

    # get the noise equivalent bandwidth of the pk function
    #pk_NEB = np.sqrt(pk.size / (pk**2).sum())
    
    # note we use a symmetric FT convention here, which applies sqrt(L/2pi) for each axis for forward and backward
    bft = np.fft.fft2(box, norm='ortho') # why are we doinf iF here?
    bft = np.fft.fftshift(bft)

    # apply the function
    bft *= pk

    # FFT back and take real (you can see imag is near-zero for yourself)
    grfc = np.fft.ifft2(np.fft.ifftshift(bft), norm='ortho') # should this not be iF
    grf = grfc.real
    ratitor = np.abs(grf.imag/grf.real).mean()

    assert ratitor<1e-10, f'imaginary part is too big!!, {ratitor}'
    assert grf.mean()<1e-10, f'real mean too large, {grf.mean()}'
    
    return grf, bft


def choice_from_dist(dist, size):
    flatdist = dist.ravel()
    
    bins = np.linspace(flatdist.min(), flatdist.max(), 100)
    bincentres = 0.5*(bins[1:]+bins[:-1])
    binwidths = bins[1:]-bins[:-1]
    
    y, _ = np.histogram(flatdist, bins=bins, density=True)
    cdfy = np.cumsum(y*binwidths)
    
    unif = rng.uniform(size=size)
    data = np.interp(unif, cdfy, bincentres)
    return data


def make_frame(i, L, kdoublesided, A_datadoublesided, finalpath):
    rng = np.random.default_rng() # fresh entropy per task, else forked workers repeat frames
    func_A_data = A_data_interp(kdoublesided, A_datadoublesided)
    white = rng.random([L, L])
    g_data_data, b = sim_grf(white, 1, func_A_data)
    np.save(finalpath+f'frame{i}.npy', g_data_data>0)


def wrapper(di):
    return make_frame(**di)


if __name__ == '__main__':

    nframes = 1000
    Ltarget = 1024
    L = Ltarget*2
    nprocs = int(os.environ.get('SLURM_CPUS_PER_TASK', os.cpu_count()))

    destpath = '/lustre/astro/rsx187/isolinescalingdata/vorticitydata/ph_guangyin/'

    # get power spectra
    df = pd.read_csv('/lustre/astro/rsx187/isolinescalingdata/vorticitydata/ph_guangyin/structure_factor_all_pH.csv')

    pHs = np.unique(df.pH)
    pss = {}
    for pH in pHs:
        dfi = df[df.pH==pH]
        x = dfi['k_per_px']
        y = dfi['S']
        pss[pH] = {'x':x, 'y':y}



    print('start making frames')

    for pH in pHs:
        print(pH)
        dat = pss[pH]
        k = dat['x']
        ps = dat['y']

        k = np.arange(len(k))+1

        kp = np.arange(1, Ltarget)

        psp = np.interp(kp, k*Ltarget/k[-1], ps)

        A = (psp*2)**(1/2)

        kdoublesided = np.hstack([-kp[::-1], np.array([0]), kp])[:-1]
        A_datadoublesided = np.hstack([-A[::-1], np.array([0]), A])[:-1]

        func_A_data = A_data_interp(kdoublesided, A_datadoublesided) 
        
        finalpath = destpath+f'pH{pH}/vorticity/'
        Path(finalpath).mkdir(parents=True, exist_ok=True)

        tasks = [{'i': i, 'L': L, 'kdoublesided': kdoublesided,
                    'A_datadoublesided': A_datadoublesided, 'finalpath': finalpath}
                    for i in range(nframes)]

        with Pool(nprocs) as pool:
                    for n, _ in enumerate(pool.imap_unordered(wrapper, tasks, chunksize=1)):
                        if n%int(nframes/10)==0:
                            print(f'{n}/{nframes}')
