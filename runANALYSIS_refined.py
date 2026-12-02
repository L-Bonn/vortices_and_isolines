# making Francisco's ipynb into a python script, Lasse
# please choose options and data at beginning of main

import numpy as np
import glob
from skimage import measure
import random
from scipy.stats import norm,sem
import matplotlib.pyplot as plt
import math
#import cv2 
from collections import deque
import numexpr as ne
import scipy
from scipy import optimize
from mpmath import *
from mpmath import cot
from numpy import ndarray
from scipy.special import gamma
import scipy.special as sc
import os
import copy
import sys
sn = ellipfun('sn')
from multiprocessing import Pool
#sys.path.insert(0, '/groups/astro/rsx187/schrammloewnerevolution/')
import schramm_loewner_evolution as sle

SUFFIX = '_refined' # added to every output name so runANALYSIS.py results are kept; SLE_Trace.npy is shared (same tracing)
SADDLE_RULE = 'high' # how ambiguous (checkerboard) plaquettes are resolved when tracing, set in OPTIONS, see load_frame and contours_centre_rule
LPP_MAXLOOPS = 1000 # traces scored by the annulus left passage (same cap as the line version)


def clean_func(FOLDER):
    #clean out previous results of this script only
    for folder in FOLDER:
        files = os.listdir(folder)
        todel = [f for f in files if f.endswith(SUFFIX+'.npy') or f.endswith(SUFFIX+'.npz')]
        for t in todel:
            if os.path.isfile(folder+'/'+t):
                os.remove(folder+'/'+t)


def pad_ragged(ar):
    # pad list of lists into nlist x maxlenlist array 
    try:
        max_length = max([a.shape[0] for a in ar])
    except:
        max_length = max(len(a) for a in ar)
    arout = np.full((len(ar), max_length), np.nan)
    for i, t in enumerate(ar):
        try:
            l = t.shape[0]
        except:
            l = len(t)
        arout[i] = np.pad(t, pad_width=(0, max_length-l), constant_values=np.nan)
    return arout

def trace_pad(Trace):
    Tracex = pad_ragged(Trace[0])
    Tracey = pad_ragged(Trace[1])
    return [Tracex, Tracey]

def Draw(matrix):
    # can be improved but no need
    lx,ly=matrix.shape
    for i in range(lx): # putting 1 on the bottom and 0 on the top
        matrix[i][0]=1
        matrix[i][ly-1]=0
    for j in range(ly):
        if j/ly<0.5:
            matrix[0][j]=1
            matrix[lx-1][j]=1
        else:
            matrix[0][j]=0
            matrix[lx-1][j]=0
        
    return matrix

def draw_border(fieldbef, cut=None, y_realline=None):
    
    fieldout = copy.copy(fieldbef)
    leftval = 1
    rightval = 0
    lx, ly = np.shape(fieldout)
    
    if not cut:
        cut = np.floor(lx/2).astype(int)
    if not y_realline:
        y_realline = 0
    cut = int(cut)
    y_realline = int(y_realline)
    fieldout[:cut, y_realline] = leftval
    fieldout[cut:, y_realline] = rightval
    fieldout[:, :y_realline] = leftval
    fieldout[-1] = rightval
    fieldout[-0] = leftval
    fieldout[:cut, -1] = leftval
    fieldout[cut:, -1] = rightval
    return fieldout

def rotate_matrix(matrix, degrees):
    if degrees == 0:
        return matrix
    elif degrees == 90:
        return np.rot90(matrix, k=1)
    elif degrees == 180:
        return np.rot90(matrix, k=2)
    elif degrees == 270:
        return np.rot90(matrix, k=3)

def load_frame(link):
    """
    load one frame for tracing
    return: data, field. data is the binary field as int (1 = positive), field the continuous field or None
    SADDLE_RULE 'high': as before, frames are binary (bool, 0/1 or -1/1), field is None
    SADDLE_RULE 'centre': frames must be the continuous field (e.g. fullvorticitydata), data = field > 0
    """
    try:
        data=np.load(link)
    except UnicodeDecodeError:
        data = np.load(link)
    except ValueError: #not gna get used
        data = np.loadtxt(link, delimiter=',')

    if SADDLE_RULE == 'centre':
        if not np.issubdtype(data.dtype, np.floating):
            raise ValueError(f"SADDLE_RULE 'centre' needs the continuous field, got {data.dtype} frames: {link}")
        field = data.astype(float)
        return (field > 0).astype(int), field

    data = data.astype('int')
    #data=1-np.where(data==-1, 0, data)
    data=np.where(data==-1, 0, data)
    return data, None

def contours_centre_rule(s, f):
    """
    0.5 contours of the binary field s (1 = positive) on the same square lattice, but with every ambiguous
    (checkerboard) 2x2 plaquette decided by the continuous field f: the positive diagonal is connected if the mean of
    the 4 corners of f is > 0, otherwise the negative diagonal (marching squares midpoint decider). fully_connected='high'
    alone would always connect the positive diagonal, which makes the positive phase percolate when the field is
    rough on the lattice scale.
    done exactly with find_contours on a 2x refined copy of s: every site becomes a 2x2 block, so plaquette (i, j)
    is the refined 2x2 at rows 2i+1..2i+2, cols 2j+1..2j+2 and no other refined plaquette is ambiguous. where the
    negative diagonal wins, one positive pixel of that 2x2 is set negative, then fully_connected='high' does the rest.
    return: contours as from find_contours on s, in lattice units (refined coordinates / 2, so a contour starting at
    row 0 still starts at 0), every 2nd point to keep the old point spacing
    """
    s = s.astype(bool)
    a, b, c, d = s[:-1, :-1], s[:-1, 1:], s[1:, :-1], s[1:, 1:]
    checker = (a == d) & (b == c) & (a != b)
    plus_wins = (f[:-1, :-1] + f[:-1, 1:] + f[1:, :-1] + f[1:, 1:]) > 0
    i, j = np.nonzero(checker & ~plus_wins)

    B = np.kron(s, np.ones((2, 2), dtype=bool))
    # the positive diagonal is a-d if a is positive (cut it at a's pixel), else b-c (cut it at b's pixel)
    B[2*i+1, 2*j+1+(~a[i, j]).astype(int)] = False

    contours = measure.find_contours(B.astype(float), 0.5, fully_connected='high')
    return [cont[::2]/2 for cont in contours]


def remove_loops(X_ALL_loops, Y_ALL_loops):
    """
    to remove contours that loop - by removing those that end at y=0 (implicit)
    """
    endsatinf = [True if loop[-1]!=0 else False for loop in Y_ALL_loops ]# x will end at 0 due to Draw
    X_ALL_loops = [loop for end, loop in zip(endsatinf, X_ALL_loops) if end]
    Y_ALL_loops = [loop for end, loop in zip(endsatinf, Y_ALL_loops) if end]
    
    return X_ALL_loops, Y_ALL_loops

def SLE_Trace(foldertypeanal, removeloops=True):
    folder, type_anal = foldertypeanal
    X_curve_final=[]
    Y_curve_final=[]

    Data_list=glob.glob(str(folder)+f"/{type_anal}/*")
    for i,link in enumerate(Data_list): # for file

        data, field = load_frame(link) # field is None unless SADDLE_RULE == 'centre'
        data2=data.copy()

        for angle in [0,90]: # do it at different rotations
            data3=data2.copy()
            data3=rotate_matrix(data3, angle)
            data3=Draw(data3)

            if field is None:
                contours = measure.find_contours(data3, 0.5, fully_connected='high') #strange way of doing things
            else:
                # continuous field rotated like data3, and set on the boundary to the signs Draw gave data3,
                # so the plaquettes touching the boundary are decided consistently with it
                field3 = rotate_matrix(field, angle).copy()
                fmax = np.abs(field3).max()
                edge = np.zeros(field3.shape, dtype=bool)
                edge[0] = edge[-1] = True
                edge[:, 0] = edge[:, -1] = True
                field3[edge] = np.where(data3[edge] == 1, fmax, -fmax)
                contours = contours_centre_rule(data3, field3)
            counter2=[counter for counter in contours if counter[0][0]==0] # if it has x=0 at i=0
            indices = np.flip(np.argsort([len(sublist) for sublist in counter2]))
            sorted_list = [counter2[i] for i in indices]
            for j,counter in enumerate(sorted_list):
                if j<1: # just take the first (longest)
                    X_curve_final.append(counter[:, 1]-counter[0, 1]) # why only subtract from x?? (maybe y[0] is already 0)
                    Y_curve_final.append(counter[:, 0])
            #print(link, len(X_curve_final), flush=True)
            del indices,sorted_list,contours
    if removeloops:
        X_curve_final,Y_curve_final = remove_loops(X_curve_final,Y_curve_final)
    return  X_curve_final,Y_curve_final

def chunks(lst, n):
    LIST=[]
    for i in range(0, len(lst), n):
        if i+n>len(lst):
            break
        LIST.append( lst[i:i + n])
    return LIST

def df_first(Tracex_emsemble,Tracey_emsemble):
    L_stick=10**np.arange(0.7, 5, 0.1)
    nummax=len(L_stick)
    To_save=[]
    for X_par,Y_par in zip(Tracex_emsemble,Tracey_emsemble):
        N=len(X_par)
        num_sticks_loop=np.zeros((nummax,), dtype=int)
        for j in range(len(L_stick)):
            num=0
            x0,y0=X_par[0],Y_par[0]
            l=L_stick[j]
            for i in range(N):
                x1,y1=X_par[i],Y_par[i]
                if((x0-x1)**2+(y0-y1)**2)**0.5>l:
                    x0,y0=x1,y1
                    num+=1
            num_sticks_loop[j]=num
        To_save.append(num_sticks_loop)
    return L_stick,To_save

def df_last(X_ALL_loops,Y_ALL_loops,cut):
    L_stick=10**np.arange(0.2,2, 0.1)
    num_total=len(L_stick)
    num_sticks_final=np.zeros((num_total,), dtype=int)
    To_save=[]
    lll=0
    for X,Y in zip(X_ALL_loops,Y_ALL_loops):
        X_list=[X]
        Y_list=[Y]
        for X_par,Y_par in zip(X_list,Y_list):
            num_sticks_loop=np.zeros((num_total,), dtype=int)
            X_par,Y_par=X_par[:cut],Y_par[:cut]
            N=len(X_par)
            for k in range(len(L_stick)):#ver todos os sticks
                num=0
                x0,y0=X_par[0],Y_par[0]
                l=L_stick[k]
                i=0
                while i<N-1:
                    j=N-1
                    while j>i:
                        x1,y1=X_par[j],Y_par[j]
                        if((x0-x1)**2+(y0-y1)**2)**0.5<l:
                            x0,y0=x1,y1
                            num+=1
                            i=j
                            break
                        j=j-1
                num_sticks_loop[k]=num
            if num_sticks_loop[0]>1 and num_sticks_loop[-1]>=0:
                lll+=1
                To_save.append(num_sticks_loop)
                if lll>100:
                    return L_stick,To_save
    return L_stick,To_save

def angle_conterclock(a,b):
    cosTh = np.dot(a,b)
    sinTh = np.cross(a,b)
    return np.arctan2(sinTh,cosTh)

def winding(X,Y):
    VEC=np.array((np.diff(X),np.diff(Y))).T
    thetai=0
    THETA=[]
    for j in range(len(VEC)-1): #this doesnt have to be a for loop
        A=VEC[j]
        B=VEC[j+1]
        alphai=angle_conterclock(A,B)
        if alphai>3.1415:
            alphai=-alphai
        thetai=thetai+alphai
        
        THETA.append(thetai)
    return np.array(THETA)
    

# def winding_statistics(loops_to_save,cut):
#     L_list=10**np.arange(1,3,0.1)
#     L_list =L_list.astype('int32')
#     THETA_list=[]
#     X_ALL_loops,Y_ALL_loops=loops_to_save
    

    
#     f=0
#     for X_par,Y_par in zip(X_ALL_loops,Y_ALL_loops):
        
#         N=len(X_par)
        
        
#         X_list=chunks(X_par, cut)
#         Y_list=chunks(Y_par, cut)
        
#         for X,Y in zip(X_list,Y_list):
#             N=len(X)
#             theta_prov=np.zeros((len(L_list),))
#             for j,L in enumerate(L_list):
                
#                 dist=0
#                 x0,y0=X[0],Y[0]
#                 X_wind=[x0]
#                 Y_wind=[y0]
            
#                 for i in range(N):
#                     x1,y1=X[i],Y[i]
#                     X_wind.append(x1)
#                     Y_wind.append(y1)
#                     dist0=((x1-x0)**2+(y1-y0)**2)**0.5
#                     dist=dist+dist0
#                     #print(dist)
#                     x0,y0=x1,y1
#                     if dist>=L:
#                         p=random.random()
#                         if p<0.5:  
#                             X_wind,Y_wind=X_wind[::-1],Y_wind[::-1] 
#                         winding_L=winding(X_wind,Y_wind)
#                         theta_prov[j]=np.var(winding_L)
#                         break
#             f+=1
#             THETA_list.append(theta_prov)
#         if f>1000:
#                 break
#     return L_list,np.array(THETA_list)

def winding_statistics(loops_to_save, cut, do_chunks):
    if do_chunks:
        evalLs = 10**np.arange(1,np.log10(cut),0.1)
    else:
        evalLs = 10**np.arange(1,4,0.1)

    dat = [[] for i in range(len(evalLs))]
    nloops = loops_to_save.shape[1]
    for i in range(nloops):
        trace = loops_to_save[:, i].T

        #chunking
        if do_chunks:
            #lennonnan = np.sum(~np.isnan(trace))
            nch = np.floor(len(trace)/cut).astype(int)
            trace_chunks = (np.array_split(trace, (np.arange(nch-1)+1)*cut))
        else:
            trace_chunks = [trace]
        for tr in trace_chunks:
            wang_, dist_ = sle.measure.winding_angle(tr)
            for j, L in enumerate(evalLs):
                va = np.var(wang_[dist_<=L])
                #if np.isnan(va): continue
                dat[j].append(va)
                #assert ~np.isnan(va), f'{L}, {j}'
    return evalLs, np.array(dat).T


def coarsegrain_first(X,Y,l):
    N=len(X)
    x0,y0=X[0],Y[0]
    X_new=[x0]
    Y_new=[y0]
    for i in range(N):
        x1,y1=X[i],Y[i]
        if((x0-x1)**2+(y0-y1)**2)**0.5>l:
            x0,y0=x1,y1
            X_new.append(x0)
            Y_new.append(y0)
    return X_new,Y_new


def winding_at_L(loops_to_save,L):
    X_ALL_loops,Y_ALL_loops=loops_to_save
    THETA_forL=[]
    f=0
    for X_par,Y_par in zip(X_ALL_loops,Y_ALL_loops):
        cut=200
        X_par,Y_par=coarsegrain_first(X_par,Y_par,3)
        X_list=chunks(X_par, cut)
        Y_list=chunks(Y_par, cut)

        
        for X,Y in zip(X_list,Y_list):
            N=len(X)
            dist=0
            f=f+1
            x0,y0=X[0],Y[0]
            X_wind=[x0]
            Y_wind=[y0]
            for i in range(1,N):
                x1,y1=X[i],Y[i]
                X_wind.append(x1)
                Y_wind.append(y1)
                dist0=((x1-x0)**2+(y1-y0)**2)**0.5
                dist=dist+dist0
                x0,y0=x1,y1
                if dist>=L:

                    p=random.random()

                    if p<0.5:

                        X_wind,Y_wind=X_wind[::-1],Y_wind[::-1]

                    winding_L=winding(X_wind,Y_wind)

                    THETA_forL.extend(winding_L-np.mean(winding_L))
                    dist=0
                    X_wind=[x0]
                    Y_wind=[y0]
                    break
        if f>1000:
                break
            
        

    return L,THETA_forL

def _inverse_sc_one(kwargs):
    """
    worker for inverse_sc_all_multi: transforms a single (X, Y) loop
    takes one dict so it works with pool.map, module level so it is picklable
    expects keys X, Y, lx, ly, cut, rescale
    """
    trace = np.vstack([kwargs['X'], kwargs['Y']]).T
    centretrace = trace - trace[0] # centering

    centretrace /= np.array([kwargs['lx'], kwargs['ly']]) # shrinking
    ctrace = centretrace[:, 0] + 1j*centretrace[:, 1] # complexification
    sc_ctrace = sle.measure.schwarz_christoffel_exact(ctrace) # magic happens here
    if kwargs['cut']:
        sc_ctrace = sc_ctrace[:kwargs['cut']]
    rescale = kwargs['rescale']
    return np.real(sc_ctrace)*rescale, np.imag(sc_ctrace)*rescale # realisation and rescaling

def inverse_sc_all_multi(X_ALL_loops, Y_ALL_loops, lx, ly, cut=5_000, rescale=100, ncpus=1):
    """
    params: X_ALL_loops, Y_ALL_loops, scalar box length lx, scalar box length ly
    perform an inverse Schwarz Christoffel transformation as defined in sle package
    includes scaling down to a box and back to size rescale
    ncpus: number of processes to spread the loops over (1 = serial)
    """
    work = [{'X': X, 'Y': Y, 'lx': lx, 'ly': ly, 'cut': cut, 'rescale': rescale}
            for X, Y in zip(X_ALL_loops, Y_ALL_loops)]

    nproc = min(ncpus, len(work))
    if nproc > 1:
        with Pool(nproc) as p:
            results = p.map(_inverse_sc_one, work)
    else:
        results = [_inverse_sc_one(w) for w in work]

    transformed_X_ALL = [x for x, y in results]
    transformed_Y_ALL = [y for x, y in results]
    return transformed_X_ALL, transformed_Y_ALL


def inverse_sc_all(X_ALL_loops, Y_ALL_loops, lx, ly, cut=5_000, rescale=100):
    """
    params: X_ALL_loops, Y_ALL_loops, scalar box length lx, scalar box length ly
    perform an inverse Schwarz Christoffel transformation as defined in sle package
    includes scaling down to a box and back to size rescale
    """
    transformed_X_ALL, transformed_Y_ALL = [], []
    for X, Y in zip(X_ALL_loops, Y_ALL_loops):
        trace = np.vstack([X, Y]).T
        centretrace = trace - trace[0] # centering

        centretrace /= np.array([lx, ly]) # shrinking
        ctrace = centretrace[:, 0] + 1j*centretrace[:, 1] # complexification
        sc_ctrace = sle.measure.schwarz_christoffel_exact(ctrace) # magic happens here
        if cut:
            sc_ctrace = sc_ctrace[:cut] 
        x, y = np.real(sc_ctrace)*rescale, np.imag(sc_ctrace)*rescale # realisation and rescaling
        transformed_X_ALL.append(x)
        transformed_Y_ALL.append(y)
    return transformed_X_ALL, transformed_Y_ALL

def cot(x):
    return 1/math.tan(x)


def P_k(k,phi):
    cotphi = 1/np.tan(phi) # np so phi can be an array
    return 1/2+(1/(math.pi**0.5))*gamma(4/k)/(gamma((8-k)/(2*k)))*cotphi*sc.hyp2f1(1/2, 4/k, 3/2, -(cotphi**2))

def number_at_y0(y0,X,Y):
    X_at0=[]
    for i in range(len(Y)-1):
        if (Y[i]>y0 and Y[i+1]<y0) or (Y[i]<y0 and Y[i+1]>y0):
            X_at0.append(X[i])
    return X_at0

def Pontosaavaliar(y0,Phase,n1):
    X_S=[]
    Y_S=np.linspace(y0,y0,n1)
    for i in range(len(Y_S)):
        X_S.append(Y_S[i]/np.tan(Phase[i]))
    return X_S,Y_S

def leftorright(y0,X_S,Y_S,X,Y):
    X_at0=number_at_y0(y0,X,Y)
    scoreleft=np.zeros(len(X_S))
    for i,xs in enumerate(X_S):
        n=0
        for x0 in X_at0:
            if xs>x0:
                n+=1
            if xs==x0:
                p=random.random()
                if p<0.5:
                    n+=1
        if n%2==0:
            scoreleft[i]=0
        else:
            scoreleft[i]=1
    return scoreleft

def _simulate_P_one(kwargs):
    """
    worker for simulate_P_list_multi: scores a single (X, Y) loop
    takes one dict so it works with pool.map, module level so it is picklable
    expects keys X, Y, y0, X_S, Y_S, flip, seed
    """
    random.seed(kwargs['seed']) # forked workers would otherwise share the parent RNG state
    X = kwargs['X']
    if kwargs['flip']:
        X = -X
    return leftorright(kwargs['y0'], kwargs['X_S'], kwargs['Y_S'], X, kwargs['Y'])

def simulate_P_list_multi(X_ALL_loops,Y_ALL_loops,y0,ncpu):
    n1=30
    PHASE=np.linspace(0.01,3.1315,n1)
    X_S,Y_S=Pontosaavaliar(y0,PHASE,n1)

    # same 1000 loop cap as the serial version
    pairs = list(zip(X_ALL_loops, Y_ALL_loops))[:1000]
    # draw the flips (and worker seeds) in the parent so the randomness stays in one stream
    work = [{'X': X, 'Y': Y, 'y0': y0, 'X_S': X_S, 'Y_S': Y_S,
             'flip': random.random() < 0.5, 'seed': random.randrange(2**32)}
            for X, Y in pairs]

    nproc = min(ncpu, len(work))
    if nproc > 1:
        with Pool(nproc) as p:
            Score = p.map(_simulate_P_one, work)
    else:
        Score = [_simulate_P_one(w) for w in work]

    return PHASE,np.array(Score)

def simulate_P_list(X_ALL_loops,Y_ALL_loops,y0):
    t=0
    Score=[]
    n1=30
    PHASE=np.linspace(0.01,3.1315,n1)
    X_S,Y_S=Pontosaavaliar(y0,PHASE,n1)

    for X,Y in zip(X_ALL_loops,Y_ALL_loops):
        n=random.random()
        if n<0.5:
            X=-X
        scoreleft=leftorright(y0,X_S,Y_S,X,Y)
        t+=1
        Score.append(scoreleft)
        if t>999:
            break
    return PHASE,np.array(Score)

def left_passage_points(X, Y, points):
    """
    for each complex point: 1 if the trace (X, Y) passes to its left, else 0
    same rule as sle.measure._left_passage, vectorised over points: odd number of crossings of the
    horizontal line through the point that lie to its left, crossings linearly interpolated
    X, Y must be finite (no nan padding)
    """
    below = Y[:, None] <= points.imag[None, :]
    seg, ip = np.nonzero(below[1:] != below[:-1])
    xcross = X[seg] + (X[seg+1]-X[seg])*(points.imag[ip]-Y[seg])/(Y[seg+1]-Y[seg])
    nleft = np.bincount(ip[xcross < points.real[ip]], minlength=len(points))
    return nleft % 2

def _simulate_P_annulus_one(kwargs):
    """
    worker for simulate_P_annulus: scores a single (X, Y) loop on every radius
    takes one dict so it works with pool.map, module level so it is picklable
    expects keys X, Y, PHASE, radii, flip
    """
    X, Y = kwargs['X'], kwargs['Y']
    ok = np.isfinite(X) & np.isfinite(Y) # drop the nan padding
    X, Y = X[ok], Y[ok]
    if kwargs['flip']:
        X = -X
    return np.array([left_passage_points(X, Y, r*np.exp(1j*kwargs['PHASE'])) for r in kwargs['radii']], dtype=np.uint8)

def simulate_P_annulus(X_ALL_loops, Y_ALL_loops, radii, ncpu=1):
    """
    left passage on a semi-annulus: points r*exp(i phi) for every r in radii, so every angle sees the same scales
    (the line version puts the grazing angles 1/sin(phi) times further out than phi=pi/2)
    same angles, 1000 loop cap and random mirror flip as simulate_P_list
    return: PHASE, Score with shape (nrad, nloops, n1)
    """
    n1=30
    PHASE=np.linspace(0.01,3.1315,n1)

    pairs = list(zip(X_ALL_loops, Y_ALL_loops))[:LPP_MAXLOOPS]
    work = [{'X': X, 'Y': Y, 'PHASE': PHASE, 'radii': radii, 'flip': random.random() < 0.5}
            for X, Y in pairs]

    nproc = min(ncpu, len(work))
    if nproc > 1:
        with Pool(nproc) as p:
            Score = p.map(_simulate_P_annulus_one, work)
    else:
        Score = [_simulate_P_annulus_one(w) for w in work]

    return PHASE, np.stack(Score, axis=1)

def correlation_length(folder, type_anal, nframes=10):
    """
    vortex size xi in pixels: first zero of the autocorrelation of the binary field (periodic, via fft),
    averaged over x and y and over the first nframes frames
    return: xi, np.inf if the correlation never goes negative (no structure in the box)
    """
    C = 0
    for link in sorted(glob.glob(str(folder)+f"/{type_anal}/*"))[:nframes]:
        data, _ = load_frame(link) # binary field as in SLE_Trace
        s = 2.*data - 1
        s -= s.mean()
        F = np.fft.fft2(s)
        C = C + np.real(np.fft.ifft2(F*np.conj(F)))
    if np.ndim(C) == 0 or C[0, 0] == 0:
        return np.inf
    n = min(C.shape)//2
    c = 0.5*(C[0, :n] + C[:n, 0])/C[0, 0]
    zero = np.nonzero(c < 0)[0]
    return float(zero[0]) if len(zero) else np.inf

def lpp_window(xi, L, rescale, nstart=10, nend=5):
    """
    radii [r0, r1] in the half plane where the annulus left passage is trusted:
    at least nstart*xi pixels from the start of the trace and nend*xi pixels from its end (top centre of the box)
    the inverse Schwarz Christoffel map is linear at the start, r = 2K*rescale*n/L,
    and has a pole at the end, r = rescale*L/(k*2K*n), with k = 3-2sqrt(2) for the square
    nstart=10, nend=5 are where kappa(r) is flat in pbcscan_gamma2_bfbenjamin (zeta 0.01 and 0.1)
    r0 > r1 means there is no window: xi is too big for the box
    """
    k = 3 - 2*np.sqrt(2)
    twoK = 2*sc.ellipk(k**2)
    return twoK*rescale*nstart*xi/L, rescale*L/(k*twoK*nend*xi)

def fit_kappa_lpp(PHASE, P, nloops):
    """
    least squares fit of P_k to a measured left passage probability P(PHASE)
    mirror-symmetrises first (P(phi) and 1-P(pi-phi), PHASE symmetric about pi/2) and skips the two grazing angles
    binomial weights, floored at 1/nloops so P=0 or 1 does not get infinite weight
    """
    P = 0.5*(P + 1 - P[::-1])
    sel = (PHASE > 0.05) & (PHASE < np.pi-0.05)
    var = np.maximum(P[sel]*(1-P[sel]), 1/nloops)
    def chi2(kappa):
        return np.sum((P[sel] - P_k(kappa, PHASE[sel]))**2/var)
    return optimize.minimize_scalar(chi2, bounds=(1, 7.9), method='bounded').x

def fit_kappa_window(folder, nstart=10, nend=5, nboot=200):
    """
    kappa from Left_passage_annulus_refined.npz, pooling the radii inside this run's lpp_window
    also kappa per radius in the window, which should agree within errors if the window is scale free
    errors from a bootstrap over traces (all radii of one trace stay together, they are correlated)
    return: dict of kappa, kappa_err, kappa_r, kappa_r_err (nan outside the window), r0, r1, xi, radii
    """
    d = np.load(str(folder)+"/Left_passage_annulus"+SUFFIX+".npz")
    PHASE, radii, Score = d['PHASE'], d['radii'], d['Score']
    xi = float(d['xi'])
    r0, r1 = lpp_window(xi, float(d['L']), float(d['rescale']), nstart, nend)
    inwin = (radii >= r0) & (radii <= r1)
    out = {'kappa': np.nan, 'kappa_err': np.nan, 'kappa_r': np.full(len(radii), np.nan),
           'kappa_r_err': np.full(len(radii), np.nan), 'r0': r0, 'r1': r1, 'xi': xi, 'radii': radii}
    if not inwin.any():
        return out

    S = Score[inwin].astype(float) # nwin x nloops x n1
    nloops = S.shape[1]
    def fits(idx):
        # pooled kappa, then kappa for each radius in the window
        Sb = S[:, idx]
        return [fit_kappa_lpp(PHASE, Sb.mean(axis=(0, 1)), nloops)] + [fit_kappa_lpp(PHASE, s.mean(axis=0), nloops) for s in Sb]

    rng = np.random.default_rng()
    best = fits(np.arange(nloops))
    boot = np.array([fits(rng.integers(0, nloops, nloops)) for _ in range(nboot)])
    out['kappa'], out['kappa_err'] = best[0], np.std(boot[:, 0])
    out['kappa_r'][inwin] = best[1:]
    out['kappa_r_err'][inwin] = np.std(boot[:, 1:], axis=0)
    return out

def link_unchanged_outputs(folder):
    """
    with SADDLE_RULE 'high' the traces are the old ones and DF, winding and winding pdf run the old code, so their
    _refined outputs would equal the runANALYSIS.py ones: link name_refined.npy -> name.npy instead of recomputing
    """
    assert SADDLE_RULE == 'high', 'the old DF/winding outputs belong to the old (high) traces'
    for name in ['df', 'winding', 'windingmormaml_L=80', 'windingmormaml_L=500']:
        link = str(folder)+"/"+name+SUFFIX+".npy"
        if os.path.isfile(str(folder)+"/"+name+".npy") and not os.path.lexists(link):
            os.symlink(name+".npy", link) # relative, so it survives moving the folder

def left_passage_annulus(folder, type_anal, radii, rescale, overwrite, ncpu=1, nstart=10, nend=5):
    """
    annulus left passage for one folder
    scores on every radius -> Left_passage_annulus_refined.npz (with xi, L, rescale), skipped if it exists and not overwrite
    kappa fitted inside this run's window -> kappa_lpp_refined.npz, always redone (cheap, depends on nstart, nend)
    """
    fname = str(folder)+"/Left_passage_annulus"+SUFFIX+".npz"
    if overwrite or not os.path.isfile(fname):
        print(f'start left passage annulus {folder}', flush=True)
        # only the first LPP_MAXLOOPS traces are scored, so only those are read and mapped (GRF trace files reach 14 GB)
        arr = np.load(str(folder)+"/SLE_Trace.npy", mmap_mode='r')
        X_ALL_loops, Y_ALL_loops = np.array(arr[0, :LPP_MAXLOOPS]), np.array(arr[1, :LPP_MAXLOOPS])
        del arr
        # hack for a rectangle, as in the line version
        ly = np.nanmax(Y_ALL_loops[0])+1
        lx = (np.nanmax(X_ALL_loops[0])+1)*2
        L = max(lx, ly)
        X_ALL_loops,Y_ALL_loops = inverse_sc_all_multi(X_ALL_loops,Y_ALL_loops, L, L, cut=False, rescale=rescale, ncpus=ncpu)
        PHASE,Score = simulate_P_annulus(X_ALL_loops,Y_ALL_loops,radii,ncpu)
        xi = correlation_length(folder, type_anal)
        np.savez(fname, PHASE=PHASE, radii=radii, Score=Score, xi=xi, L=L, rescale=rescale)

    fit = fit_kappa_window(folder, nstart, nend)
    np.savez(str(folder)+"/kappa_lpp"+SUFFIX+".npz", **fit)
    print(f"{folder}: xi {fit['xi']} px, window r in [{fit['r0']:.3g}, {fit['r1']:.3g}], "
          f"kappa {fit['kappa']:.2f} +- {fit['kappa_err']:.2f}", flush=True)

def g_t(z, x, y):
    return ne.evaluate("1j * sqrt(-(z - x) ** 2 - y * y)")

def directsle(X,Y,t_max):
    ok = np.isfinite(X) & np.isfinite(Y)
    if not ok.all(): # stop at the nan padding (and the end point the SC map sends to infinity): every zipper step is
        n = np.argmin(ok) # elementwise, so the driving up to t_max is unchanged, it just skips mapping the padding
        X, Y = X[:n], Y[:n]
    z=[]
    for x,y in zip(X,Y):
        z.append(complex(x,y))
    z=np.array(z)
    u_list=[]
    t_list=[]
    u=0
    t=0
    for i, w in enumerate(z[1:], start=1):
        z[i + 1:] = g_t(z[i + 1:], w.real, w.imag)
        u=u+w.real
        t=t+w.imag ** 2 * 0.25
        u_list.append(u)
        t_list.append(t)
        if t>t_max:
            break
    
    return t_list, u_list
"""
def noise_plot(X, Y, t_max):

    T_sample=[]
    W_T_sample=[]

    ctraces = X + 1j*Y
    for ctrace in ctraces:
        drive, drivetime = sle.measure.driving_function(ctrace)
        cut = np.min(np.argwhere(drivetime>t_max))
        T_sample.append(drivetime[:cut])
        W_T_sample.append(drive[:cut])
        
    return np.array(pad_ragged(T_sample)),np.array(pad_ragged(W_T_sample))
"""

def _noise_plot_one(kwargs):
    """
    worker for noise_plot_multi: drives a single (X, Y) curve
    takes one dict so it works with pool.map, module level so it is picklable
    expects keys X, Y, t_max
    """
    return directsle(kwargs['X'], kwargs['Y'], kwargs['t_max'])

def noise_plot_multi(loops_to_save_half_plane,t_max,ncpu=1):
    X_curve_final,Y_curve_final=loops_to_save_half_plane
    T_sample=[]
    W_T_sample=[]

    work = [{'X': X, 'Y': Y, 't_max': t_max}
            for X, Y in zip(X_curve_final, Y_curve_final)]

    nproc = min(ncpu, len(work))
    if nproc > 1:
        with Pool(nproc) as p:
            results = p.map(_noise_plot_one, work)
    else:
        results = [_noise_plot_one(w) for w in work]

    for T, W_T in results:
        if T[-1]>t_max: # ?
            T_sample.append(T)
            W_T_sample.append(W_T)
    return np.array(pad_ragged(T_sample)),np.array(pad_ragged(W_T_sample))

def noise_plot(loops_to_save_half_plane,t_max):
    X_curve_final,Y_curve_final=loops_to_save_half_plane
    T_sample=[]
    W_T_sample=[]

    for X,Y in zip(X_curve_final,Y_curve_final):

        
        T,W_T=directsle(X,Y,t_max)
        if T[-1]>t_max: # ? 
            T_sample.append(T)
            W_T_sample.append(W_T)
    return np.array(pad_ragged(T_sample)),np.array(pad_ragged(W_T_sample))


def c_auxiliar(a,b,c,d,e):
    return (a-b*c)/(((d-b**2)*(e-c**2))**0.5)


def c(Noise_lists,t,tau):
 
    List__t_tau=[]
    List__t=[]
    List__t__t=[]
    List__t_tau__t_tau=[]
    List__t__t_tau=[]
    
    for lst in Noise_lists:
        Noise_list_intervals=np.diff(lst)
        interalo__t=Noise_list_intervals[t]
        interalo__t_tau=Noise_list_intervals[t+tau]
    
        List__t_tau.append(interalo__t_tau)
        List__t.append(interalo__t)
        List__t__t.append(interalo__t**2)
        List__t_tau__t_tau.append(interalo__t_tau**2)
        List__t__t_tau.append(interalo__t_tau*interalo__t)
    
    Avg__t_tau=np.mean(List__t_tau)
    Avg__t=np.mean(List__t)
    Avg__t__t=np.mean(List__t__t)
    Avg__t_tau__t_tau=np.mean(List__t_tau__t_tau)
    Avg__t__t_tau=np.mean(List__t__t_tau)

    c=c_auxiliar(Avg__t__t_tau,Avg__t_tau,Avg__t,Avg__t_tau__t_tau,Avg__t__t)

    return c

def c_different_tau(t,lista_tau,Noise_lists):
    c_list=[]

    for tau in lista_tau:
        c1=c(Noise_lists,t,tau)
        c_list.append(c1)
    return c_list


def c_different_tau_average_in_t(list_t,lista_tau,Noise_lists):
    c_toT=[]
    c_list_final=np.zeros((len(lista_tau),))
    Error=np.zeros((len(lista_tau),))
    for t in list_t:
        c_list=c_different_tau(t,lista_tau,Noise_lists)
        c_list_final=c_list_final+c_list
        c_toT.append(c_list)
    c_toT_Trans=np.array(c_toT).T
    for i in range(len(Error)):
        Error[i]=sem(c_toT_Trans[i])
    return Error,c_list_final/len(list_t)

def W_tdescretize(T,W_T,T_save):
    W_Tnew=np.zeros(len(T_save))
   
    for k in range(len(T_save)):
        t=T_save[k]
        for j in range(len(T)-1):
            if T[j]<=t<T[j+1]:
                W_Tnew[k]=W_T[j]+((W_T[j+1]-W_T[j])/(T[j+1]-T[j]))*(t-T[j])
    return W_Tnew

def descretize_sample(T_sample,W_T_sample,T_save):
    W_T_sample_dis=[]

    for T,W_T in zip(T_sample,W_T_sample):
        W_Tnew=W_tdescretize(T,W_T,T_save)
        W_T_sample_dis.append(W_Tnew)
    return W_T_sample_dis


if __name__ == '__main__':

    ##OPTIONS
    multi = True # use multiprocessing?
    multi = 'per' # do frame by frame
    clean = False # clean out directories (fresh calculation)
    overwrite = False # overwrite existing files?
    
    do_chunks = True # subdivide long traces for statistics purposes (when low on data)
    removeloops = True
    do_inverse_schwarz_christoffel = True
    rescale = 100 # how to rescale trace after inverse schwarz christoffel
    scrange = range(2,100,10)
    lpp_method = 'annulus' # left passage points: 'line' (old, on Im w = y0 for y0 in scrange), 'annulus' (r*exp(i phi) for r in lpp_radii) or 'both'
    lpp_radii = np.geomspace(0.5, 5000, 17) # annulus radii in half plane units, the box centre sits at r = 2.41*rescale
    lpp_nstart, lpp_nend = 10, 5 # kappa is fitted on radii at least nstart*xi px from the trace start and nend*xi px from its end, see lpp_window
    assert do_inverse_schwarz_christoffel or lpp_method == 'line', 'the annulus radii and window assume the inverse Schwarz Christoffel map'
    t_max = 5000 #5000 # normally 1000 but i want more rn
    # ambiguous (checkerboard) plaquettes when tracing: 'high' (old: positive always connected) or 'centre' (decided by
    # the continuous field, see contours_centre_rule; frames must be continuous, e.g. a folder whose vorticity/ links to fullvorticitydata)
    SADDLE_RULE = 'high'
    # which steps to run (only in multi='per'); 'link' links the old DF/winding outputs instead of recomputing them (SADDLE_RULE 'high')
    ALL_STEPS = ['trace', 'df', 'winding', 'winding_pdf', 'lp', 'drive', 'correlation']
    steps = ALL_STEPS

    # command line overrides, so queued SLURM jobs do not depend on edits to this file (see run_runANALYSIS_refined.sh)
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--folders', help='text file with one folder per line, replaces names')
    parser.add_argument('--index', type=int, help='only the folder on this line of --folders (0-based, for array jobs)')
    parser.add_argument('--saddle-rule', choices=['high', 'centre'])
    parser.add_argument('--steps', help='comma separated, from '+','.join(ALL_STEPS+['link']))
    parser.add_argument('--t-max', type=float)
    parser.add_argument('--drive-maxloops', type=int, help='drive step: only the first N traces (read through mmap); default all')
    args = parser.parse_args()
    drive_maxloops = args.drive_maxloops
    if args.saddle_rule:
        SADDLE_RULE = args.saddle_rule
    if args.steps:
        steps = args.steps.split(',')
    if args.t_max:
        t_max = args.t_max
    assert SADDLE_RULE in ('high', 'centre'), SADDLE_RULE
    assert set(steps) <= set(ALL_STEPS+['link']), steps
    assert multi == 'per' or set(steps) == set(ALL_STEPS), 'steps are only honoured in multi=per'
    assert not ('link' in steps and {'df', 'winding', 'winding_pdf'} & set(steps)), 'link would make df/winding write through the links into the old files'
    print(f'SADDLE_RULE {SADDLE_RULE}, steps {steps}, t_max {t_max}, drive_maxloops {drive_maxloops}', flush=True)

    #type_anal - will look into folders with this name (so you could just as well look at pressure or anything)
    type_anal = 'vorticity'
    #type_anal = 'qcriterion'
    #type_anal = 'pressure'  
    #type_anal = 'binary_vorticity'
    #type_anal = 'epsilon'

    ##FILE ORIGIN
    # files should be as foldername/{type_anal}/*.npy 
    # glob folder/* will take all files in folder
    # otherwise do names = ['folder'] to do individual folders

    print('beginning globbing', flush=True)

    #names = glob.glob('/groups/astro/rsx187/isolinescaling/pressuredata/simon_data/*/*')
    #names = glob.glob('/lustre/astro/rsx187/isolinescalingdata/{type_anal}data/simon_data/isc_nematic_simulation2048/*')
    #names = glob.glob("/lustre/astro/rsx187/isolinescalingdata/vorticitydata/simon_data/isc_nematic_simulation2048/*counter_0")
    #names = glob.glob(f'/lustre/astro/rsx187/isolinescalingdata/{type_anal}data/simon_data/isc*/*')
    #names = glob.glob(f'/lustre/astro/rsx187/isolinescalingdata/{type_anal}data/olgadata/tianxiang*/*')
    #names = glob.glob(f'/lustre/astro/rsx187/isolinescalingdata/{type_anal}data/olgadata/test19_ss/*')
    #names = glob.glob(f'/lustre/astro/rsx187/isolinescalingdata/{type_anal}data/olgadata/lowpass/*')
    #names = glob.glob(f'/lustre/astro/rsx187/isolinescalingdata/{type_anal}data/olgadata/isc_test181920_ss/*/*')
    #names = glob.glob(f'/lustre/astro/rsx187/isolinescalingdata/{type_anal}data/sle_TM/active_fluid_BigSim/active_fluid_alpha/*')
    #names = glob.glob(f'/lustre/astro/rsx187/isolinescalingdata/{type_anal}data/sle_TM/active_fluid_2048Sim_Vort/*')
    #names = glob.glob(f'/lustre/astro/rsx187/isolinescalingdata/vorticitydata/q_scan/*')
    #names = glob.glob("/lustre/astro/rsx187/isolinescalingdata/vorticitydata/hillebrand_long/*")
    #names = glob.glob("/lustre/astro/rsx187/isolinescalingdata/vorticitydata/grf_difference/*")
    #names = glob.glob("/lustre/astro/rsx187/isolinescalingdata/vorticitydata/polar/warm_L2048_gam2/*")
    #names = glob.glob("/lustre/astro/rsx187/isolinescalingdata/vorticitydata/polar/juliapolar/*")
    #names = glob.glob("/lustre/astro/rsx187/isolinescalingdata/vorticitydata/Self_Propulsion_Bacteria/*")
    #names = glob.glob("/lustre/astro/rsx187/isolinescalingdata/vorticitydata/polar/pbcscan_gamma2_bfbenjamin/*")
    #names = glob.glob("/lustre/astro/rsx187/isolinescalingdata/vorticitydata/polar/pbcscan_gamma2_bfgiomi/*")
    #names = glob.glob("/lustre/astro/rsx187/isolinescalingdata/vorticitydata/polar/pbcscan_gamma2_bfbenjamin_grf/*")
    names = glob.glob("/lustre/astro/rsx187/isolinescalingdata/vorticitydata/polar/pbcscan_gamma2_bfbenjamin_grf_synthetic/*")
    #names = glob.glob("/lustre/astro/rsx187/isolinescalingdata/vorticitydata/ph_guangyin_synthetic/*")
    #names = glob.glob("/lustre/astro/rsx187/isolinescalingdata/vorticitydata/frictionscan/*")
    #names = glob.glob("/lustre/astro/rsx187/isolinescalingdata/vorticitydata/frictionscanlong/*")
    #names = glob.glob("/lustre/astro/rsx187/isolinescalingdata/vorticitydata/nadiaturbulence/initial/*")
    #names = glob.glob("/lustre/astro/rsx187/isolinescalingdata/vorticitydata/nadiaturbulence/cellular_forcing/*")
    #names = glob.glob("/lustre/astro/rsx187/isolinescalingdata/vorticitydata/nematicfalsepscan/*")

    #names = glob.glob('/lustre/astro/rsx187/isolinescalingdata/vorticitydata/wensink2012/3d_data_piv/*')
    #names = glob.glob('/lustre/astro/rsx187/isolinescalingdata/data-nematic')
    #names = glob.glob('/groups/astro/adoostmo/projects/SLE/data-nematic/')
    #names = glob.glob('/groups/astro/adoostmo/projects/SLE_Lasse/compressibleAN/*')
    #names = glob.glob('/lustre/astro/rsx187/isolinescalingdata/vorticitydata/Stress_Density_PIV_Tracking/*')
    #names = glob.glob('/lustre/astro/rsx187/isolinescalingdata/vorticitydata/guangyin/Oxygen_induced_turbulence_transision/*')
    #names = glob.glob('/lustre/astro/rsx187/isolinescalingdata/vorticitydata/guangyin/Antibiotic_Induced_Turbulence_Transition/*')
    #names = glob.glob('/lustre/astro/rsx187/isolinescalingdata/vorticitydata/simon_K_scan/*')
    #names = ["/lustre/astro/rsx187/isolinescalingdata/vorticitydata/critical_percolation/"]
    #names = ["/lustre/astro/rsx187/isolinescalingdata/vorticitydata/nadiaturbulence/whitecut05/"]
    #names = ["/lustre/astro/rsx187/isolinescalingdata/vorticitydata/nadiaturbulence/gaussian_forcing/"]

    # checks and cleaning
    assert len(names)>0, f'0 names: {names}'
    names = [name for name in names if 'README' not in name]
    names = [name for name in names if '.ipynb' not in name]
    names = [name for name in names if 'perimvsgyrout' not in name]
    names = [name for name in names if '.csv' not in name]
    #names = [name for name in names if not any(c in name for c in ('counter0', 'counter1', 'counter2'))]
    #names = [name for name in names if 'counter7' in name]
    #names = [name for name in names if 'smooth' in name]
    #names = [name for name in names if 'LX1024' in name]
    #names = [name for name in names if 'PIVlab_16_v' in name]
    #names = [name for name in names if 'collage' in name]

    if args.folders:
        with open(args.folders) as f:
            names = [line.strip() for line in f if line.strip()]
    if args.index is not None:
        names = [names[args.index]]

    if not do_inverse_schwarz_christoffel:
        assert 'isc' not in names[0], f'isc in chosen files but do_inverse_schwarz_christoffel=False!, filename: {names[0]}'
    #assert not do_inverse_schwarz_christoffel and not 'isc' in names[0], 
    #choosing specific files

    FOLDER = names
    print("folders:", FOLDER, flush=True)
    #sys.exit() 

    for f in FOLDER: # plain vorticity / pressure folders
        if f.endswith(type_anal):
            FOLDER.remove(f)
            print('removed:', f , flush=True)

    #if not overwrite:
    #    for n in FOLDER:
    #        if os.path.isfile(n+'/correlation.npy'):
    #            FOLDER.remove(n)
    #            print(n, flush=True)
    #print('n files:', len(FOLDER), flush=True)

    if clean:
        clean_func(FOLDER) # clean out dest folders

    print('todo:', flush=True)
    for f in FOLDER:
        print(f, flush=True)
    #sys.exit()
    print('start', flush=True)

    if not multi:
        #get trace
        for folder in FOLDER:
            if not overwrite: 
                if os.path.isfile(str(folder)+"/SLE_Trace.npy"): 
                    print(f'passed {folder} SLE_Trace')
                    continue
            Trace=SLE_Trace([folder, type_anal], removeloops=removeloops)
            # obviously the traces are not all the same length so np.array() doesn't work
            # I'm going to just pad with nan lets see.
            
            arTrace = np.array(trace_pad(Trace)) 
            np.save(str(folder)+"/SLE_Trace.npy",arTrace)
            del Trace
            del arTrace

        print('done traces', flush=True)
        #DF
        for folder in FOLDER:
           #print(folder)
           X_ALL_loops,Y_ALL_loops=np.load(str(folder)+"/SLE_Trace.npy",allow_pickle=True)
           L_stick,num_sticks_final=df_first(X_ALL_loops,Y_ALL_loops)
           np.save(str(folder)+"/df"+SUFFIX+".npy",np.array([L_stick, *num_sticks_final]))
           
           del X_ALL_loops,Y_ALL_loops
        print('done DF', flush=True)

        CUT=[400,400,400,400]
        #DF*
        for folder,cut in zip(FOLDER,CUT):
            #print(folder)
            X_ALL_loops,Y_ALL_loops=np.load(str(folder)+"/SLE_Trace.npy",allow_pickle=True)
            L_stick,num_sticks_final=df_last(X_ALL_loops,Y_ALL_loops,cut)
            np.save(str(folder)+"/df_last"+SUFFIX+".npy",np.array([L_stick, *num_sticks_final]))
            del X_ALL_loops,Y_ALL_loops
        print('done DF*', flush=True)

        cut = 1000
        

        #winding varianve with time
        for folder in FOLDER:
           loops_to_save=np.load(str(folder)+"/SLE_Trace.npy",allow_pickle=True)
           L_list,THETA_list=winding_statistics(loops_to_save, cut=cut, do_chunks=do_chunks)
           np.save(str(folder)+"/winding"+SUFFIX+".npy",np.array([L_list,*THETA_list]))
           del loops_to_save
        print('done wind', flush=True)

        for folder in FOLDER:
           L_list=[80,500]
           for L in L_list:
               loops_to_save=np.load(str(folder)+"/SLE_Trace.npy",allow_pickle=True)
               L,THETA_forL=winding_at_L(loops_to_save,L)
               np.save(str(folder)+"/windingmormaml_L="+str(L)+SUFFIX+".npy",np.array([L,*THETA_forL]))
               del loops_to_save
               del THETA_forL
        print('done wind pdf', flush=True)

        for folder in FOLDER:
            if lpp_method in ('annulus', 'both'):
                left_passage_annulus(folder, type_anal, lpp_radii, rescale, overwrite, nstart=lpp_nstart, nend=lpp_nend)
            if lpp_method == 'annulus':
                continue
            X_ALL_loops,Y_ALL_loops=np.load(str(folder)+"/SLE_Trace.npy",allow_pickle=True)
            if do_inverse_schwarz_christoffel:
                # for a square
                #ly = np.nanmax(Y_ALL_loops[0])+1
                #lx = ly
                # hack for a rectangle
                ly = np.nanmax(Y_ALL_loops[0])+1
                lx = (np.nanmax(X_ALL_loops[0])+1)*2
                lx = ly = max(lx, ly)
                X_ALL_loops,Y_ALL_loops = inverse_sc_all(X_ALL_loops,Y_ALL_loops, lx, ly, cut=False, rescale=rescale)
            Y_0=[]
            if do_inverse_schwarz_christoffel:
                yrange = scrange
            else:
                yrange = range(2,10,1)
            for i in yrange:
                Y_0.append(i+0.1)
            Score_final=[]
            for y0 in Y_0:
                PHASE,Score=simulate_P_list(X_ALL_loops,Y_ALL_loops,y0)
                Score_final.extend(Score)

            np.save(str(folder)+"/Left_passage"+SUFFIX+".npy",np.array([PHASE,*Score_final]))
            del PHASE,Score_final
            del X_ALL_loops
            del Y_ALL_loops
        print('done left passage', flush=True)

        for folder in FOLDER:
            loops_to_save_half_plane=np.load(str(folder)+"/SLE_Trace.npy",allow_pickle=True)
            if do_inverse_schwarz_christoffel:
                X_ALL_loops,Y_ALL_loops = loops_to_save_half_plane
                # for a square
                #ly = np.nanmax(Y_ALL_loops[0])+1
                #lx = ly
                # hack for a rectangle
                ly = np.nanmax(Y_ALL_loops[0])+1
                lx = (np.nanmax(X_ALL_loops[0])+1)*2
                lx = ly = max(lx, ly)
                X_ALL_loops,Y_ALL_loops = inverse_sc_all(X_ALL_loops,Y_ALL_loops, lx, ly, cut=False, rescale=rescale)
                loops_to_save_half_plane = X_ALL_loops,Y_ALL_loops
            #t_max=1000
            T_sample, W_T_sample= noise_plot(loops_to_save_half_plane,t_max)

            np.save(str(folder)+"/noise"+SUFFIX+".npy",np.array([T_sample,W_T_sample]))
            del T_sample,W_T_sample,loops_to_save_half_plane
        print('done drive', flush=True)

        for folder in FOLDER:
            list_t=np.arange(0,20,1)
            lista_tau=np.arange(0,19,1)
            T_sample,W_T_sample=np.load(str(folder)+"/noise"+SUFFIX+".npy",allow_pickle=True)
            
            t_max_save=1000
            T_save=np.linspace(0,t_max_save,50)

            W_T_sample_dis=descretize_sample(T_sample,W_T_sample,T_save)
            
            
            Error2,c_list_final=c_different_tau_average_in_t(list_t,lista_tau,W_T_sample_dis) 
            res = np.array(pad_ragged([T_save,Error2,c_list_final]))
            np.save(str(folder)+"/correlation"+SUFFIX+".npy", res)
        print('done correlation', flush=True)

    elif multi=='per':
        print('multiprocessing per')

        ncpu=int(os.environ['SLURM_CPUS_PER_TASK']) # LP and driving parallelise over traces, so not capped by the number of folders
        nfold=min(ncpu, len(FOLDER)) # the other steps parallelise over folders
        print(f'ncpu: {ncpu}', flush=True)

        if 'link' in steps:
            for folder in FOLDER:
                link_unchanged_outputs(folder)
            print('done link', flush=True)
        def do_trace(foldertypeanal):

            #print(foldertypeanal, flush=True)
            folder, type_anal = foldertypeanal
            if not overwrite:
                if os.path.isfile(str(folder)+"/SLE_Trace.npy"):
                    return
            print(f'start trace {foldertypeanal}', flush=True)

            Trace=SLE_Trace(foldertypeanal, removeloops=removeloops)
            #print(folder, flush=True)
            # obviously the traces are not all the same length so np.array() doesn't work
            # I'm going to just pad with nan lets see.
            #print(Trace, flush=True)
            try:
                arTrace = np.array(trace_pad(Trace)) 
            except ValueError:
                print(f'ValueError for padding {folder} trace, len trace {len(Trace)}', flush=True) # why? - no traces?
                return folder
            #arTrace = np.array([0])
            #FOLDER.remove(folder)
            print(f'done {folder}', flush=True)
            np.save(str(folder)+"/SLE_Trace.npy",arTrace)
            #del Trace
            #del arTrace

        if 'trace' in steps:
            with Pool(nfold) as p:
                res = p.map(do_trace, zip(FOLDER, [type_anal]*len(FOLDER)))
            if len(res)>0: #what is going on here
                for folder in res:
                    try:
                        FOLDER.remove(folder)
                    except:
                        pass
            print('done SLE', flush=True)


        def do_DF(folder):

            if not overwrite:
                if os.path.isfile(str(folder)+"/df"+SUFFIX+".npy"):
                    return
            print(f'start df {folder}')

            X_ALL_loops,Y_ALL_loops=np.load(str(folder)+"/SLE_Trace.npy",allow_pickle=True)
            L_stick,num_sticks_final=df_first(X_ALL_loops,Y_ALL_loops)
            np.save(str(folder)+"/df"+SUFFIX+".npy",np.array([L_stick, *num_sticks_final]))
            #del X_ALL_loops,Y_ALL_loops
        if 'df' in steps:
            with Pool(nfold) as p:
                p.map(do_DF, FOLDER)
            print('done DF', flush=True)

        cut = 1000
        def do_winding(folder, cut, do_chunks):

            if not overwrite:
                if os.path.isfile(str(folder)+"/winding"+SUFFIX+".npy"):
                    return
            print(f'start winding {folder}')

            loops_to_save=np.load(str(folder)+"/SLE_Trace.npy",allow_pickle=True)
            L_list,THETA_list=winding_statistics(loops_to_save, cut, do_chunks)
            np.save(str(folder)+"/winding"+SUFFIX+".npy",np.array([L_list,*THETA_list]))
            #del loops_to_save
        if 'winding' in steps:
            with Pool(nfold) as p:
                p.starmap(do_winding, zip(FOLDER, np.repeat(cut, len(FOLDER)), np.repeat(do_chunks, len(FOLDER)) ))
            print('done winding', flush=True)

        #winding gaussianity

        def do_winding_pdf(folder):
            print(f'start windng pdf {folder}')
            L_list=[80,500]
            for L in L_list:
                if not overwrite:
                    if os.path.isfile(str(folder)+"/windingmormaml_L="+str(L)+SUFFIX+".npy"):
                        continue
                loops_to_save=np.load(str(folder)+"/SLE_Trace.npy",allow_pickle=True)
                L,THETA_forL=winding_at_L(loops_to_save,L)
                np.save(str(folder)+"/windingmormaml_L="+str(L)+SUFFIX+".npy",np.array([L,*THETA_forL]))
                #del loops_to_save
                #del THETA_forL
        if 'winding_pdf' in steps:
            with Pool(nfold) as p:
                p.map(do_winding_pdf, FOLDER)
            print('done winding pdf', flush=True)


        # left passage
        if 'lp' in steps:
            for folder in FOLDER:
                if lpp_method in ('annulus', 'both'):
                    left_passage_annulus(folder, type_anal, lpp_radii, rescale, overwrite, ncpu=ncpu, nstart=lpp_nstart, nend=lpp_nend)
                if lpp_method == 'annulus':
                    continue
                X_ALL_loops,Y_ALL_loops=np.load(str(folder)+"/SLE_Trace.npy",allow_pickle=True)
                if do_inverse_schwarz_christoffel:
                    # for a square
                    #ly = np.nanmax(Y_ALL_loops[0])+1
                    #lx = ly
                    # hack for a rectangle
                    ly = np.nanmax(Y_ALL_loops[0])+1
                    lx = (np.nanmax(X_ALL_loops[0])+1)*2
                    lx = ly = max(lx, ly)
                    X_ALL_loops,Y_ALL_loops = inverse_sc_all_multi(X_ALL_loops,Y_ALL_loops, lx, ly, cut=False, rescale=rescale, ncpus=ncpu)
                Y_0=[]
                if do_inverse_schwarz_christoffel:
                    yrange = scrange
                else:
                    yrange = range(2,10,1)
                for i in yrange:
                    Y_0.append(i+0.1)
                Score_final=[]
                for y0 in Y_0:
                    PHASE,Score=simulate_P_list_multi(X_ALL_loops,Y_ALL_loops,y0, ncpu)
                    Score_final.extend(Score)

                np.save(str(folder)+"/Left_passage"+SUFFIX+".npy",np.array([PHASE,*Score_final]))
                del PHASE,Score_final
                del X_ALL_loops
                del Y_ALL_loops
            print('done left passage', flush=True)

        if 'drive' in steps:
            for folder in FOLDER:
                if drive_maxloops is None:
                    loops_to_save_half_plane=np.load(str(folder)+"/SLE_Trace.npy",allow_pickle=True)
                else: # first drive_maxloops traces only (the GRF files have 2000 and reach 14 GB)
                    arr = np.load(str(folder)+"/SLE_Trace.npy", mmap_mode='r')
                    loops_to_save_half_plane = np.array(arr[0, :drive_maxloops]), np.array(arr[1, :drive_maxloops])
                    del arr
                if do_inverse_schwarz_christoffel:
                    X_ALL_loops,Y_ALL_loops = loops_to_save_half_plane
                    # for a square
                    #ly = np.nanmax(Y_ALL_loops[0])+1
                    #lx = ly
                    # hack for a rectangle
                    ly = np.nanmax(Y_ALL_loops[0])+1
                    lx = (np.nanmax(X_ALL_loops[0])+1)*2
                    lx = ly = max(lx, ly)
                    X_ALL_loops,Y_ALL_loops = inverse_sc_all_multi(X_ALL_loops,Y_ALL_loops, lx, ly, cut=False, rescale=rescale, ncpus=ncpu)
                    loops_to_save_half_plane = X_ALL_loops,Y_ALL_loops
                #t_max=1000
                T_sample, W_T_sample= noise_plot_multi(loops_to_save_half_plane,t_max,ncpu=ncpu)

                np.save(str(folder)+"/noise"+SUFFIX+".npy",np.array([T_sample,W_T_sample]))
                del T_sample,W_T_sample,loops_to_save_half_plane
            print('done drive', flush=True)

        if 'correlation' in steps:
            for folder in FOLDER:
                list_t=np.arange(0,20,1)
                lista_tau=np.arange(0,19,1)
                T_sample,W_T_sample=np.load(str(folder)+"/noise"+SUFFIX+".npy",allow_pickle=True)

                t_max_save=1000
                T_save=np.linspace(0,t_max_save,50)

                W_T_sample_dis=descretize_sample(T_sample,W_T_sample,T_save)


                Error2,c_list_final=c_different_tau_average_in_t(list_t,lista_tau,W_T_sample_dis)
                res = np.array(pad_ragged([T_save,Error2,c_list_final]))
                np.save(str(folder)+"/correlation"+SUFFIX+".npy", res)
            print('done correlation', flush=True)


    else:
        ncpu=min(int(os.environ['SLURM_CPUS_PER_TASK']), len(FOLDER))
        print(f'ncpu: {ncpu}', flush=True)
        def do_trace(foldertypeanal):

            #print(foldertypeanal, flush=True)
            folder, type_anal = foldertypeanal
            if not overwrite:
                if os.path.isfile(str(folder)+"/SLE_Trace.npy"):
                    return
            print(f'start trace {foldertypeanal}', flush=True)

            Trace=SLE_Trace(foldertypeanal, removeloops=removeloops)
            #print(folder, flush=True)
            # obviously the traces are not all the same length so np.array() doesn't work
            # I'm going to just pad with nan lets see.
            #print(Trace, flush=True)
            try:
                arTrace = np.array(trace_pad(Trace)) 
            except ValueError:
                print(f'ValueError for padding {folder} trace, len trace {len(Trace)}', flush=True) # why? - no traces?
                return folder
            #arTrace = np.array([0])
            #FOLDER.remove(folder)
            print(f'done {folder}', flush=True)
            np.save(str(folder)+"/SLE_Trace.npy",arTrace)
            #del Trace
            #del arTrace

        with Pool(ncpu) as p:
            res = p.map(do_trace, zip(FOLDER, [type_anal]*len(FOLDER)))
        if len(res)>0: #what is going on here
            for folder in res:
                try:
                    FOLDER.remove(folder)
                except:
                    pass
        print('done SLE', flush=True)

        def do_DF(folder):

            if not overwrite:
                if os.path.isfile(str(folder)+"/df"+SUFFIX+".npy"):
                    return
            print(f'start df {folder}')

            X_ALL_loops,Y_ALL_loops=np.load(str(folder)+"/SLE_Trace.npy",allow_pickle=True)
            L_stick,num_sticks_final=df_first(X_ALL_loops,Y_ALL_loops)
            np.save(str(folder)+"/df"+SUFFIX+".npy",np.array([L_stick, *num_sticks_final]))
            #del X_ALL_loops,Y_ALL_loops
        with Pool(ncpu) as p:
            p.map(do_DF, FOLDER)
        print('done DF', flush=True)


        #CUT=[400,400,400,400]
        #DF*
        #def do_DFstar(folder, cut):
        #    if not overwrite:
        #        if os.path.isfile(str(folder)+"/df_last"+SUFFIX+".npy"):
        #            return
        #    X_ALL_loops,Y_ALL_loops=np.load(str(folder)+"/SLE_Trace.npy",allow_pickle=True)
        #    L_stick,num_sticks_final=df_last(X_ALL_loops,Y_ALL_loops,cut)
        #    np.save(str(folder)+"/df_last"+SUFFIX+".npy",np.array([L_stick, *num_sticks_final]))
            #del X_ALL_loops,Y_ALL_loops
        #with Pool(ncpu) as p:
        #    p.starmap(do_DFstar, zip(FOLDER, CUT))
        #print('done DF*')

        cut = 1000
        def do_winding(folder, cut, do_chunks):

            if not overwrite:
                if os.path.isfile(str(folder)+"/winding"+SUFFIX+".npy"):
                    return
            print(f'start winding {folder}')

            loops_to_save=np.load(str(folder)+"/SLE_Trace.npy",allow_pickle=True)
            L_list,THETA_list=winding_statistics(loops_to_save, cut, do_chunks)
            np.save(str(folder)+"/winding"+SUFFIX+".npy",np.array([L_list,*THETA_list]))
            #del loops_to_save
        with Pool(ncpu) as p:
            p.starmap(do_winding, zip(FOLDER, np.repeat(cut, len(FOLDER)), np.repeat(do_chunks, len(FOLDER)) ))
        print('done winding', flush=True)

        #winding gaussianity

        def do_winding_pdf(folder):
            print(f'start windng pdf {folder}')
            L_list=[80,500]
            for L in L_list:
                if not overwrite:
                    if os.path.isfile(str(folder)+"/windingmormaml_L="+str(L)+SUFFIX+".npy"):
                        continue
                loops_to_save=np.load(str(folder)+"/SLE_Trace.npy",allow_pickle=True)
                L,THETA_forL=winding_at_L(loops_to_save,L)
                np.save(str(folder)+"/windingmormaml_L="+str(L)+SUFFIX+".npy",np.array([L,*THETA_forL]))
                #del loops_to_save
                #del THETA_forL
        with Pool(ncpu) as p:
            p.map(do_winding_pdf, FOLDER)
        print('done winding pdf', flush=True)

        #left passage

        def do_left_passage(folder):
            if lpp_method in ('annulus', 'both'):
                left_passage_annulus(folder, type_anal, lpp_radii, rescale, overwrite, nstart=lpp_nstart, nend=lpp_nend)
            if lpp_method == 'annulus':
                return
            if not overwrite:
                if os.path.isfile(str(folder)+"/Left_passage"+SUFFIX+".npy"):
                    return
            print(f'start left passage {folder}')

            X_ALL_loops,Y_ALL_loops=np.load(str(folder)+"/SLE_Trace.npy",allow_pickle=True)
            if do_inverse_schwarz_christoffel:
                # for a square
                #ly = np.nanmax(Y_ALL_loops[0])+1
                #lx = ly
                # hack for a rectangle
                ly = np.nanmax(Y_ALL_loops[0])+1
                lx = (np.nanmax(X_ALL_loops[0])+1)*2
                lx = ly = max(lx, ly)
                X_ALL_loops,Y_ALL_loops = inverse_sc_all(X_ALL_loops,Y_ALL_loops, lx, ly, cut=False, rescale=rescale)
            Y_0=[]
            if do_inverse_schwarz_christoffel:
                yrange = scrange
            else:
                yrange = range(2,10,1)
            for i in yrange:
                Y_0.append(i+0.1)
            Score_final=[]
            for y0 in Y_0:
                PHASE,Score=simulate_P_list(X_ALL_loops,Y_ALL_loops,y0)
                Score_final.extend(Score)

            np.save(str(folder)+"/Left_passage"+SUFFIX+".npy",np.array([PHASE,*Score_final]))
            #del PHASE,Score_final
            #del X_ALL_loops
            #del Y_ALL_loops
        with Pool(ncpu) as p:
            p.map(do_left_passage, FOLDER)
        print('done left passage', flush=True)

        # drive and drivetimes
       
        def do_driving(folder):
            if not overwrite:
                if os.path.isfile(str(folder)+"/noise"+SUFFIX+".npy"):
                    return
            print(f'start driving {folder}')

            loops_to_save_half_plane=np.load(str(folder)+"/SLE_Trace.npy",allow_pickle=True)
            if do_inverse_schwarz_christoffel:
                X_ALL_loops,Y_ALL_loops = loops_to_save_half_plane
                # for a square
                #ly = np.nanmax(Y_ALL_loops[0])+1
                #lx = ly
                # hack for a rectangle
                ly = np.nanmax(Y_ALL_loops[0])+1
                lx = (np.nanmax(X_ALL_loops[0])+1)*2
                lx = ly = max(lx, ly)
                X_ALL_loops,Y_ALL_loops = inverse_sc_all(X_ALL_loops, Y_ALL_loops, lx, ly, cut=False, rescale=rescale)
                loops_to_save_half_plane = X_ALL_loops,Y_ALL_loops
            #t_max=1000
            T_sample, W_T_sample= noise_plot(loops_to_save_half_plane,t_max)

            np.save(str(folder)+"/noise"+SUFFIX+".npy",np.array([T_sample,W_T_sample]))
            #del T_sample,W_T_sample,loops_to_save_half_plane
        with Pool(ncpu) as p:
            p.map(do_driving, FOLDER)
        print('done drive', flush=True)


        # correlation time

        def do_correlation(folder):
            if not overwrite:
                if os.path.isfile(str(folder)+"/correlation"+SUFFIX+".npy"):
                    return
            print(f'start correlation {folder}')

            list_t=np.arange(0,20,1)
            lista_tau=np.arange(0,19,1)
            T_sample,W_T_sample=np.load(str(folder)+"/noise"+SUFFIX+".npy",allow_pickle=True)
            
            t_max_save=1000
            T_save=np.linspace(0,t_max_save,50)

            W_T_sample_dis=descretize_sample(T_sample,W_T_sample,T_save)
            
            
            Error2,c_list_final=c_different_tau_average_in_t(list_t,lista_tau,W_T_sample_dis) 
            try:
                res = np.array(pad_ragged([T_save,Error2,c_list_final]))
                np.save(str(folder)+"/correlation"+SUFFIX+".npy", res)
            except ValueError:
                print(f'pad_ragged gives ValueError for folder: {folder}')
            

        with Pool(ncpu) as p:
            p.map(do_correlation, FOLDER)

        print('done correlation', flush=True)
