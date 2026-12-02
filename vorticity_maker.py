import numpy as np
import sys
sys.path.append('/groups/astro/rsx187/massPy')
import massPy as mp
import matplotlib.pyplot as plt
from shutil import copyfile
from pathlib import Path
import glob
import os
import json
from multiprocessing import Pool

#size = 2048
#datapath = f'/lustre/astro/rsx187/mmout/active_sample_n10/*'
#paths = ['/lustre/astro/rsx187/datasets/CompressibleAN']
#for zeta in zs:
#for path in paths:

def wrapper(argdic):
    return writevortpath(**argdic)

def writevortpath(path, folder, overwrite=False, scalarjson=False, binaryvort=False, velocitynpy=False):
    print(path, path.split('/')[-1])
    name = path.split('/')[-1]
    print('starting:', name, flush=True)
    #sys.exit()
    path = path+'/'
    try:
        ar = mp.archive.loadarchive(path)
    except Exception as e:
        print(e)
        return

    root = "/lustre/astro/rsx187/isolinescalingdata"
    # one destination per enabled output type
    dests = {}
    if binaryvort:
        dests['binary'] = f"{root}/vorticitydata/{folder}/{name}"
    if scalarjson:
        dests['full'] = f"{root}/fullvorticitydata/{folder}/{name}"
    if velocitynpy:
        dests['velocity'] = f"{root}/velocitydata/{folder}/{name}"
    if not dests:
        print('no outputs enabled, nothing to do', flush=True)
        return

    for kind, d in dests.items():
        sub = 'velocity' if kind == 'velocity' else 'vorticity'
        Path(f"{d}/{sub}").mkdir(parents=True, exist_ok=True)
        copyfile(path+"parameters.json", d+"/parameters.json")

    def outfiles(kind, i):
        d = dests[kind]
        if kind == 'velocity':
            return [f'{d}/velocity/vx_frame{i}.npy', f'{d}/velocity/vy_frame{i}.npy']
        return [f'{d}/vorticity/frame{i}.npy']

    nfiles = len(os.listdir(path))
    print(nfiles, flush=True)

    nframe = ar.num_frames
    frameis = np.arange(nframe)#[::10]

    for i in frameis:
        print(i, 'of', frameis[-1], name)
        # which enabled outputs still need writing for this frame
        todo = [k for k in dests
                if overwrite or not all(os.path.isfile(f) for f in outfiles(k, i))]
        if not todo:
            continue
        try:
            frame = ar._read_frame(i)
        except (FileNotFoundError, json.decoder.JSONDecodeError) as e:
            print(f'missing frame {i} in {name}: {type(e).__name__}', flush=True)
            continue
        LX, LY = frame.LX, frame.LY
        try:
            vort = mp.base_modules.flow.vorticity(frame.ff, LX, LY)
            if 'velocity' in todo:
                vx, vy = mp.base_modules.flow.velocity(frame.ff, LX, LY)
        except AttributeError:
            vx, vy = frame.ux.reshape(LX, LY), frame.uy.reshape(LX, LY)
            vort = mp.base_modules.numdiff.curl2D(vx, vy)

        if 'binary' in todo:
            np.save(outfiles('binary', i)[0], vort > 0)

        if 'full' in todo:
            np.save(outfiles('full', i)[0], vort)

        if 'velocity' in todo:
            fx, fy = outfiles('velocity', i)
            np.save(fx, vx)
            np.save(fy, vy)

overwrite = False
binaryvort = True
scalarjson = False
velocitynpy = False
print(f"overwrite: {overwrite}, binaryvort: {binaryvort}, scalarjson: {scalarjson}, velocitynpy: {velocitynpy}", flush=True)

#folder = "simon_xi_scan"
#folder = "simon_CC_scan"
#folder = "compressibleAN"
#folder = "ns512pd2"
#folder = "polar/L2048"
#folder = "polar/L2048_gam2"
#folder = "polar/test_polar_tt"
#folder = "theta_sample"
#folder = "q_sample"
#folder = "uq_scanq0.05"
#folder = "uq_scanq0.2"
#folder = "uq_scanq0.1_fss"
#folder = "uq_scanq0.1_xi2"
#folder = "/lustre/astro/kpr279/ns2048"


#folder = "q1_sample"
#folder = "deffree_initaligned/"
#folder = "polar/testgam"
folder = "polar/warm_L2048_gam2"
folder = "Self_Propulsion_Bacteria"
folder = "frictionscanlong"
folder = "nematicfalsepscan"

datapath = f'/lustre/astro/rsx187/mmout/{folder}/*'
#datapath = f'/lustre/astro/rsx187/{folder}/*'
#datapath = f'/lustre/astro/nielsdg/{folder}/*'
#datapath = f'/lustre/astro/kpr279/{folder}/*'



paths = glob.glob(datapath)
#paths = [p for p in paths if "LX1024" not in p]
#paths = [p for p in paths if "counter0" in p]
#paths = [p for p in paths if ('0.1' in p) or ('0.2' in p)]
print(paths, flush=True)
print(f'n files: {len(paths)}', flush=True)


ntasks = min(len(paths), np.floor(int(os.environ['SLURM_CPUS_PER_TASK'])).astype(int))
print(f'ncpus = {ntasks}')
#ntasks = 5

argdics = [{'path': path, 'folder': folder, 'overwrite':overwrite, 'scalarjson':scalarjson,
            'binaryvort':binaryvort, 'velocitynpy':velocitynpy} for path in paths]

##print(argdics)
#sys.exit()
with Pool(ntasks) as p:
    p.map(wrapper, argdics)
