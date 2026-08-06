import numpy as np
import sys 

import glob

from multiprocessing import Pool
import pickle
import copy
import os
from random import shuffle
from scipy.stats import binned_statistic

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

def vortchanger(vort, func=''):
    match func:
        case '':
            return vort
        case 'abs':
            return np.abs(vort)
        case 'enstrophy':
            return vort**2

def do_frame(path, vort_func=''):

    vort = np.load(path)

    #vps, x = mp.base_modules.correlation.power_spectrum(vortchanger(vort, vort_func))
    #vps = np.sqrt(vps)
    #return x, vps

    kvals, Abins = power_spectrum2D(vortchanger(vort, vort_func))
    return kvals, Abins


def wrapper_do_frame(dic):
    return do_frame(**dic)
    
def do_archive(ntasks, path=None, out=None, vort_func=''):

    frames = glob.glob(path+'/vorticity/*')
    nframe = len(frames)
    if nframe==0:
        print(f'empty: skipped {path}')
        return

    savedic = {}
    savedic['vort_func'] = vort_func

    ncpu = min(ntasks, nframe)

    rundics = []
    for frame in frames:
        dic = {'path':frame, 'vort_func':vort_func}
        rundics.append(dic)
    with Pool(ncpu) as p:
        res = p.map(wrapper_do_frame, rundics)

    x_list = []
    vps_list = []

    try:
        for x, vps in res:
            x_list.append(x)
            vps_list.append(vps)
    except TypeError:
        print(f"{path} is empty!")

    savedic['x_list'] = x_list
    savedic['vps_list'] = vps_list

    with open(f'{out}.pickle', 'wb') as f:
        pickle.dump(savedic, f)
    print(f"done {path}")


if __name__ == "__main__":

    overwrite = False
    vort_func = '' # 'abs', 'enstrophy'

    names = glob.glob("/lustre/astro/rsx187/isolinescalingdata/fullvorticitydata/polar/pbcscan_gamma2_bfbenjamin/*")
    outnames = ['/'.join(n.split('/')[-2:])+f'vortfunc_{vort_func}' for n in names] # what
    destpath = '/lustre/astro/rsx187/isolinescalingdata/power_spectra/'

    pathnames = [[n, destpath+'/'+outname] for n, outname in zip(copy.copy(names), outnames)]



    if not overwrite:
        for name, outname in pathnames:
            if os.path.isfile(outname+'.pickle'):
                names.remove(name)
                print(f'{name} already exists')
        #remake without existing
        outnames = ['_'.join(n.split('/')[-2:]) for n in names] # what
        pathnames = [[n, destpath+'/'+outname] for n, outname in zip(names, outnames)]
    print(names)

    ntasks = min(len(pathnames), int(os.environ['SLURM_CPUS_PER_TASK']))

    params = [{'path':path, 'out':destpath+'/'+outname,  'vort_func':vort_func,} 
        for path, outname in zip(names, outnames)]

    print(pathnames)
    #sys.exit()
    for par in params:
        do_archive(ntasks=int(os.environ['SLURM_CPUS_PER_TASK']), **par)