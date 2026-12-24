"""HCheck: harmonic delay maps with time and orientation averaging for HLV BNS.

The score profiles amplitude, integrates orientation and sums 33 nearby
arrival times. The fixed exponent and sky proposal were tested on O3 HLV
triples. This is a separate estimator, not the paper's Eq. (25).
"""
import ctypes as ct
from pathlib import Path
from scipy.ndimage import maximum_filter1d
from functools import lru_cache

import healpy as hp
import lal
import numpy as np
from scipy.signal import resample
from scipy.special import spherical_jn

try:
    from scipy.special import sph_harm_y
except ImportError:
    from scipy.special import sph_harm

    def sph_harm_y(l, m, t, p):
        return sph_harm(m, l, p, t)


IFOS = ('H1', 'L1', 'V1')
NSIDE = 128
RATE = 2048
N = 438
UPSAMPLE = 32


@lru_cache(maxsize=1)
def _grid():
    return hp.pix2ang(NSIDE, np.arange(hp.nside2npix(NSIDE)))


@lru_cache(maxsize=3)
def _plans(reference):
    plans = []
    for k in IFOS:
        if k == reference:
            continue
        detectors = lal.cached_detector_by_prefix
        baseline = detectors[k].location - detectors[reference].location
        distance = np.linalg.norm(baseline) * RATE / lal.C_SI
        lmax = int(np.ceil(np.pi * distance)) + 40
        if lmax >= 3 * NSIDE:
            raise ValueError("Harmonic order exceeds the supported grid")
        t, p = hp.vec2ang(baseline)
        ell, m = hp.Alm.getlm(lmax)
        axis = sph_harm_y(ell, m, t[0], p[0]).conj()
        freq = np.fft.fftfreq(N)
        order = np.arange(lmax + 1)
        kernel = spherical_jn(order[None, :], 2 * np.pi * distance * abs(freq[:, None]))
        phase = np.where(freq[:, None] < 0, 1j, -1j) ** order[None, :]
        kernel = kernel * phase * (4 * np.pi / N)
        if not np.isfinite(kernel).all() or abs(kernel[:, -1]).max() >= 1e-9:
            raise FloatingPointError("Unresolved delay kernel")
        plans.append((IFOS.index(k), kernel, ell, m, axis))
    return plans


def _shift(x, origin, reference, gmst):
    f = np.fft.fft(x) * np.exp(2j * np.pi * np.fft.fftfreq(N) * origin)
    z = np.empty((len(IFOS), hp.nside2npix(NSIDE)), dtype=complex)
    idx = IFOS.index(reference)
    z[idx] = f[idx].mean()
    for i, kernel, ell, m, axis in _plans(reference):
        # Rotate the zonal expansion via the addition theorem.
        coeff = f[i] @ kernel
        rot = axis * np.exp(-1j * m * gmst)
        z[i] = (hp.alm2map(coeff.real[ell] * rot, NSIDE)
                + 1j * hp.alm2map(coeff.imag[ell] * rot, NSIDE))
    return z



K = 128  # Fourier oversampling for the local arrival-time scan
STEPS = np.arange(-16, 17)
TOL = 1.e-5
EXPONENT = .825
DELTA = .005


def localize(snr, trigger_snr, trigger_time, inverse_gains):
    """Return normalized HEALPix RING probabilities, NSIDE 128 or 256.

    Each mapping must have H1, L1 and V1 keys. Supply unscaled complex LAL
    time series (351 samples at 2048 Hz), trigger magnitudes, trigger GPS
    times and geometric-mean(sigma)/sigma from the BNS reference PSD.
    """
    for data in (snr, trigger_snr, trigger_time, inverse_gains):
        if set(data) != set(IFOS):
            raise ValueError("Only complete H1 L1 V1 triples are supported")
    epoch = snr[IFOS[0]].epoch
    if any(v.epoch != epoch or v.deltaT != 1/RATE for v in snr.values()):
        raise ValueError("Require synchronized 2048 Hz inputs")
    data = np.stack([snr[k].data.data for k in IFOS])
    if data.shape != (3, 351) or not np.iscomplexobj(data) or not np.isfinite(data).all():
        raise ValueError("Require 351 finite complex SNR samples per detector")
    gains = np.array([inverse_gains[k] for k in IFOS], dtype=float)
    rho = np.array([trigger_snr[k] for k in IFOS], dtype=float)
    times = np.array([trigger_time[k] for k in IFOS], dtype=float)
    if not np.isfinite([gains, rho, times]).all() or min(gains) <= 0 or min(rho) <= 0:
        raise ValueError("Invalid gains, trigger SNRs or epochs")
    if sum(rho > 8) < 2:
        raise ValueError("Outside the tested two-loud or three-loud sample")
    if np.any(abs(times - float(epoch) - 175/RATE) > 175/RATE):
        raise ValueError("Trigger times must be inside the common window")
    ref = int(np.argmax(rho))
    win = lal.CreateTukeyREAL8Window(351, .1)
    x = np.pad(data * win.data.data, ((0, 0), (44, 43)))
    at = epoch - 44/RATE + 219/RATE
    gmst = lal.GreenwichMeanSiderealTime(at)
    center = 44 + (times[ref] - float(epoch)) * RATE
    lo, hi = int((center - 20) * UPSAMPLE), int((center + 20) * UPSAMPLE)
    if lo < 44 * UPSAMPLE or hi > (44 + 351) * UPSAMPLE:
        raise ValueError("Loudest trigger is outside the usable data window")
    search = abs(resample(x[ref], N * UPSAMPLE)[lo:hi])
    if not search.max() > 0:
        raise ValueError("No reference signal in trigger window")
    origin = (lo + int(search.argmax())) / UPSAMPLE
    reference = IFOS[ref]
    w = _response(gmst, gains)
    z = _shift(x, origin, reference, gmst)
    return _hybrid(x, origin, reference, gmst, w, z, inverse_gains)


@lru_cache(None)
def vectors():
    return np.stack(hp.pix2vec(128,np.arange(12*128**2)))

def grid(n):
    # uniform cos(i), uniform polarization modulo pi/2 (overall sign)
    c,h=np.polynomial.legendre.leggauss(n)
    theta=np.arange(n)*np.pi/n
    b=np.repeat(2*c/(1+c*c),n)
    t=np.tile(theta,n)
    a=np.cos(t)+1j*b*np.sin(t)
    d=np.sin(t)-1j*b*np.cos(t)
    return np.stack([np.abs(a)**2,np.abs(d)**2,2*(a*d.conj()).real,-2*(a*d.conj()).imag],axis=1),np.log(np.repeat(h/(2*n),n))

def bound(w,z):
    null=np.cross(w.real,w.imag,axis=0)
    norm=(null**2).sum(0)
    energy=.5*(abs(z)**2).sum(0)
    loss=.5*abs((null*z).sum(0))**2
    # Rank-deficient antennas: use energy, never divide by a small norm.
    return energy-np.divide(loss,norm,out=np.zeros_like(loss),where=norm>1e-10)+1e-6

def _response(gmst,gains):
    # Retain absolute response, in common relative distance units.
    theta,phi=_grid()
    c,s=np.cos(phi-gmst),np.sin(phi-gmst)
    x=np.array([s,-c,np.zeros_like(s)])
    y=np.array([-np.cos(theta)*c,-np.cos(theta)*s,np.sin(theta)])
    u=x+1j*y
    det=lal.cached_detector_by_prefix
    return np.stack([np.sum(u*(det[k].response@u),axis=0)/g for k,g in zip(IFOS,gains)])

def integral(w,z,n):
    h,q=grid(n)
    mix=np.exp(q)
    f,g=w.real,w.imag
    a,d=(f*z).sum(0),(g*z).sum(0)
    ad=a*d.conj()
    num=np.stack([abs(a)**2,abs(d)**2,ad.real,ad.imag])
    den=np.stack([(f*f).sum(0),(g*g).sum(0),(f*g).sum(0)])
    out=np.empty(z.shape[1])
    chunk=max(16,65536//len(mix))
    for i in range(0,len(out),chunk):
        ix=slice(i,i+chunk)
        norm=h[:,:3]@den[:,ix]
        v=.5*(h@num[:,ix])/norm
        top=v.max(axis=0)
        v-=top
        np.exp(v,out=v)

        out[ix]=top+np.log(mix@v)
    return out


@lru_cache(maxsize=1)
def _library():
    # Resolve relative to this installed module, never the working directory.
    return ct.CDLL(str(Path(__file__).resolve().with_name("_hybrid.so")))


@lru_cache(None)
def projector():
    fn=_library().traverse
    fn.argtypes=[ct.c_int]+[ct.c_void_p]*7+[ct.c_double,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int]
    fn.restype=ct.c_long
    h,q=grid(24)
    reflect=lambda v:v.reshape(24,24,-1)[::-1].reshape(v.shape)
    np.testing.assert_allclose(reflect(h),h*np.array([1.,1.,1.,-1.]),atol=1.e-14)
    np.testing.assert_allclose(reflect(q),q,atol=1.e-14)
    return fn,np.ascontiguousarray(h.T),np.exp(q)

@lru_cache(None)
def compiled():
    fn=_library().integrate
    fn.argtypes=[ct.c_int]+[ct.c_void_p]*5+[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p]
    fn.restype=ct.c_long
    return fn

@lru_cache(None)
def half(order):
    h,q=grid(order)
    r=order**2//2
    np.testing.assert_allclose(h.reshape(order,order,4)[::-1].reshape(-1,4),
                               h*[1.,1.,1.,-1.],atol=1.e-13)
    return np.ascontiguousarray(h[:r].T),np.exp(q[:r])

def _hybrid(x,o,ref,gmst,w,z,g):
    f=np.fft.fft(x)
    u=np.zeros((3,N*K),complex)
    u[:,:N//2]=f[:,:N//2]
    u[:,-N//2:]=f[:,-N//2:]
    up=np.fft.ifft(u)*K
    pos=np.stack([lal.cached_detector_by_prefix[k].location for k in IFOS])
    c,s=np.cos(gmst),np.sin(gmst)
    rot=np.array([[c,s,0],[-s,c,0],[0,0,1.]])
    t=K*(o-((pos-pos[IFOS.index(ref)])@rot)@vectors()*(2048/lal.C_SI))
    ix=np.floor(t).astype(np.int32)
    if ix.min()<=2*K+2 or ix.max()+2*K+2>=N*K:
        raise ValueError("Detector delays extend outside the padded SNR window")
    top=np.argpartition(bound(w,z),-64)[-64:]
    seed=integral(w[:,top],z[:,top],24).max()
    err=(np.abs(f)@(2*np.pi*np.fft.fftfreq(N))**4)/(N*24*K**4)
    envelope=maximum_filter1d(np.abs(up),size=4*K+3,axis=1)
    a=envelope[np.arange(3)[:,None],ix]+err[:,None]
    energy=.5*(a*a).sum(0)+1.e-5
    # Reserve half the relative mass budget for the envelope pre-cut.
    n=len(energy)
    energy=np.maximum(energy,.5*(np.abs(z)**2).sum(0)+1.e-5)
    cutoff=seed-12+np.log((TOL/2)/n)/EXPONENT-np.log(len(STEPS))
    coarse,order,upper=_evaluate(w,z,up,t,energy,cutoff)
    if coarse.max()<.10:
        return coarse
    # Propose fine directions from the 33-time coherent upper envelope.
    # Retain 1-1e-8 of envelope weight and one neighbour ring. This is
    # NOT a bound on omitted child probability; compare to all sky.
    weight=np.exp(EXPONENT*(upper-upper[0]))
    j=1+np.searchsorted(weight.cumsum(),(1.-1.e-8)*weight.sum())
    p=order[:j]
    nb=hp.get_all_neighbours(128,p).ravel()
    parents=np.unique(np.r_[p,nb[nb>=0]])
    ids=hp.nest2ring(256,(4*hp.ring2nest(128,parents)[:,None]+np.arange(4)).ravel())
    theta,phi=hp.pix2ang(256,ids)
    n=len(ids)
    t=K*(o-((pos-pos[IFOS.index(ref)])@rot)@np.stack(hp.pix2vec(256,ids))*(2048/lal.C_SI))
    ix=np.floor(t).astype(np.int32)
    if ix.min()<=2*K+2 or ix.max()+2*K+2>=N*K:
        raise ValueError("Detector delays extend outside the padded SNR window")
    d=t-ix
    weights=(-d*(d-1)*(d-2)/6,(d+1)*(d-1)*(d-2)/2,-(d+1)*d*(d-2)/2,(d+1)*d*(d-1)/6)
    z=sum(q*up[np.arange(3)[:,None],ix+m] for q,m in zip(weights,(-1,0,1,2)))
    c,s=np.cos(phi-gmst),np.sin(phi-gmst)
    xaxis=np.array([s,-c,np.zeros_like(s)])
    yaxis=np.array([-np.cos(theta)*c,-np.cos(theta)*s,np.sin(theta)])
    u=xaxis+1j*yaxis
    w=np.stack([np.sum(u*(lal.cached_detector_by_prefix[k].response@u),axis=0)/g[k] for k in IFOS])
    # Evaluate every selected child in the time upper-bound pass.
    energy=np.zeros(n)
    cutoff=-1.
    fine,_,_=_evaluate(w,z,up,t,energy,cutoff)
    out=np.zeros(12*256**2)
    out[ids]=fine
    return out

def _evaluate(w,z,up,t,energy,cutoff):
    n=len(energy)
    acc=np.full(n,-np.inf)
    fn,h,mix=projector()
    args=[np.ascontiguousarray(v) for v in (w,z,up,t,energy,h,mix)]
    if not all(v.shape==shape and v.dtype==(np.complex128 if i<3 else np.float64)
               for i,(v,shape) in enumerate(zip(args,[(3,n)]*2+[(3,N*K),(3,n),(n,),(4,576),(576,)]))):
        raise ValueError("Incompatible projection array shape or dtype")
    if not np.isfinite(cutoff) or not all(np.isfinite(v).all() for v in args):
        raise ValueError("Non-finite projection inputs")
    ptr=[a.ctypes.data for a in args]
    ub=np.full(n,-np.inf)
    code=fn(n,*ptr,cutoff,ub.ctypes.data,None,0,n)
    if code != 0:
        raise RuntimeError("Coherent upper bound failed")
    sky=np.flatnonzero(energy>=cutoff)
    order=np.ascontiguousarray(sky[np.argsort(-ub[sky])],dtype=np.int32)
    upper=ub[order]
    if not len(order) or not np.isfinite(upper).all():
        raise FloatingPointError("No finite sky support")
    # The tail is bounded in the final, not the intermediate, exponent.
    refmax=upper[0]
    rem=np.cumsum(np.exp(EXPONENT*(upper-refmax))[::-1])[::-1]

    def update(px,k):
        h,q=half(k)
        out=np.empty(len(px))
        num=compiled()(n,*ptr[:4],px.ctypes.data,len(px),h.ctypes.data,q.ctypes.data,len(q),out.ctypes.data)
        if num<=0 or not np.isfinite(out).all() or (out>ub[px]+1.e-5).any():
            raise FloatingPointError("Invalid refined orientation integral")

        acc[px]=out
    # First pass: the frozen 24² SIMD kernel over the full screened tail.
    i=0
    mass=0.
    best=-np.inf
    while i<len(order):
        j=min(i+128,len(order))
        num=fn(n,*ptr,cutoff,acc.ctypes.data,order.ctypes.data,i,j)
        if num!=33*(j-i):
            raise FloatingPointError("Coarse orientation integration failed")
        vals=acc[order[i:j]]
        best=max(best,vals.max())
        mass+=np.exp(EXPONENT*(vals-refmax)).sum()
        i=j
        if i<len(order) and upper[i]<best and mass>0 and rem[i]<=TOL*.5*mass:break
    if not mass>0:
        raise FloatingPointError("No resolved probability mass")
    # Include the union of the high-mass 24² region and all directions
    # sufficiently close to the largest coherent upper bound.
    pixels=order[:i]
    p0=np.exp(EXPONENT*(acc[pixels]-refmax))/mass
    ix=np.argsort(-p0)
    keep=np.zeros(i,bool)
    keep[ix[:1+np.searchsorted(p0[ix].cumsum(),.999)]]=True
    keep|=upper[:i]>=best
    px=pixels[keep]

    for k in (48,96,192):
        prev=acc[px]
        update(px,k)
        unstable=np.abs(acc[px]-prev)>DELTA
        if k==192:break
        # Reassess tail membership after each refinement, retaining every
        # remaining pixel that could outrank the current best score.
        ranks=acc[pixels]
        ix=np.argsort(-ranks)
        weight=np.exp(EXPONENT*(ranks[ix]-ranks[ix[0]]))
        cut=ranks[ix[min(len(ix)-1,np.searchsorted(weight.cumsum(),.999*weight.sum()))]]
        active=(acc[px]>=cut) | (ub[px]>=ranks.max())
        px=px[active & (unstable | (ub[px]-acc[px]>10))]
        if not len(px):break
    mass=np.exp(EXPONENT*(acc[pixels]-refmax)).sum()
    sky_tail=(n-len(order))*np.exp(EXPONENT*(cutoff+np.log(len(STEPS))-refmax))
    budget=((rem[i] if i<len(order) else 0.)+sky_tail)/mass
    # Bound is local to the proposed grid; it cannot certify the proposal.
    if not budget<=TOL or not np.isfinite(acc[pixels]).all():
        raise FloatingPointError("Sky truncation or normalization failure")
    p=np.exp(EXPONENT*(acc-acc.max()))
    p/=p.sum()

    return p,order,upper
