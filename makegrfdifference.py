import numpy as np
import os
import json
import scipy.stats as scs
import sys
from pathlib import Path
import copy
from multiprocessing import Pool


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


def make_field(path, L, power):
    x = rng.random([L, L])
    x2 = rng.random([L, L])
    grf, bft = sim_grf(x, 1, Ak_power(power), power=True)
    grf2, bft2 = sim_grf(x2, 1, Ak_power(power), power=True)
    field = grf2>grf 
    np.save(path, field)
    print(f'done {path}')

def wrapper(dic):
    make_field(**dic)

rng = np.random.default_rng()


L = 1024
powers = [0, 0.5, 1, 1.5, 2]
reps = 100
basepath = "/lustre/astro/rsx187/isolinescalingdata/vorticitydata/grf_difference/"

pars = []
for p in powers:
    Path(basepath+f'power_{p}/vorticity/').mkdir(parents=True, exist_ok=True)
    for i in range(reps):
        dtemp = {'path':basepath+f'power_{p}/vorticity/frame_{i}.npy', 'L':L, 'power':p}
        pars.append(dtemp)

with Pool(20) as p:
    p.map(wrapper, pars)

