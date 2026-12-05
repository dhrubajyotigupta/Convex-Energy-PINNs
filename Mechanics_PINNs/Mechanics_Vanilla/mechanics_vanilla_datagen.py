"""Fixed stratified collocation banks for the mixed mechanical PINN.
Coordinates are in meters. Region weights are physical volume or area fractions, not sampling fractions.
Reuse the same points at every increment to preserve the pointwise constitutive history.
"""
from __future__ import annotations
import numpy as np

## Geometry and sampling regions
DIMS=np.array([.040,.008,.004],dtype=float)
HOT_LO=np.array([.003,.002,.0035])
HOT_HI=np.array([.037,.006,.004])
MID_LO=np.array([.003,.0015,.0025])
MID_HI=np.array([.037,.0065,.0035])
# Top hot patch is the footprint of HOT_LO/HOT_HI.

## Spatial sampling
def _inside(x,lo,hi):
    return np.all((x>=lo)&(x<=hi),axis=-1)

def _uniform(n,lo,hi,rng):
    return lo+(hi-lo)*rng.random((n,3))

def _outside(n,rng):
    blocks=[];count=0
    while count<n:
        x=_uniform(max(64,int((n-count)*1.4)),np.zeros(3),DIMS,rng)
        good=x[~(_inside(x,HOT_LO,HOT_HI)|_inside(x,MID_LO,MID_HI))]
        if len(good):
            b=good[:n-count];blocks.append(b);count+=len(b)
    return np.concatenate(blocks)

def _boundary(n,axis,value,rng,lo=None,hi=None):
    lo=np.zeros(3) if lo is None else np.asarray(lo,float)
    hi=DIMS.copy() if hi is None else np.asarray(hi,float)
    x=_uniform(n,lo,hi,rng);x[:,axis]=value
    return x

def _top_other(n,rng):
    out=[];k=0
    while k<n:
        x=_boundary(max(64,int((n-k)*1.9)),2,DIMS[2],rng)
        p=x[~_inside(x, HOT_LO, HOT_HI)]
        if len(p):
            b=p[:n-k];out.append(b);k+=len(b)
    return np.concatenate(out)

def generate_points(seed=42,counts=None):
    """Generate fixed physical coordinates and region weights.
    Each point family uses an independent random stream. The point ordering is retained throughout the incremental solution. """
    cfg=dict(DEFAULT_COUNTS)
    if counts:cfg.update(counts)
    if set(cfg)!=set(DEFAULT_COUNTS) or any(int(v)<1 for v in cfg.values()):
        raise ValueError('Each required family must have at least one point')
    names=list(DEFAULT_COUNTS)
    streams=[np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(len(names))]
    r=dict(zip(names,streams))
    x={
      'vol_outside':_outside(cfg['vol_outside'],r['vol_outside']),
      'vol_hot':_uniform(cfg['vol_hot'],HOT_LO,HOT_HI,r['vol_hot']),
      'vol_mid':_uniform(cfg['vol_mid'],MID_LO,MID_HI,r['vol_mid']),
      'top_outside':_top_other(cfg['top_outside'],r['top_outside']),
      'top_hot':_boundary(cfg['top_hot'],2,DIMS[2],r['top_hot'],HOT_LO,HOT_HI),
      'xmin':_boundary(cfg['xmin'],0,0.,r['xmin']),
      'xmax':_boundary(cfg['xmax'],0,DIMS[0],r['xmax']),
      'ymin':_boundary(cfg['ymin'],1,0.,r['ymin']),
      'ymax':_boundary(cfg['ymax'],1,DIMS[1],r['ymax']),
      'bottom':_boundary(cfg['bottom'],2,0.,r['bottom'])}
    hotvol=np.prod(HOT_HI-HOT_LO)/np.prod(DIMS)
    midvol=np.prod(MID_HI-MID_LO)/np.prod(DIMS)
    hotarea=np.prod((HOT_HI-HOT_LO)[:2])/np.prod(DIMS[:2])
    # Four lateral face areas, relative to their total.
    a={k:DIMS[1]*DIMS[2] if k.startswith('x') else DIMS[0]*DIMS[2]
       for k in ('xmin','xmax','ymin','ymax')}
    sa=sum(a.values())
    mass={'vol_hot':hotvol,'vol_mid':midvol,'vol_outside':1.-hotvol-midvol,
          'top_hot':hotarea,'top_outside':1.-hotarea,
          **{k:v/sa for k,v in a.items()}}
    assert abs(sum(mass[k] for k in ('vol_hot','vol_mid','vol_outside'))-1.)<1e-12
    return x,mass


## Sampling counts and boundary normals
DEFAULT_COUNTS={
    'vol_outside':1200,'vol_hot':1600,'vol_mid':800,
    'top_outside':500,'top_hot':800,
    'xmin':180,'xmax':180,'ymin':180,'ymax':180,'bottom':128}

MONITOR_COUNTS={
    'vol_outside':400,'vol_hot':400,'vol_mid':240,
    'top_outside':200,'top_hot':240,
    'xmin':100,'xmax':100,'ymin':100,'ymax':100,'bottom':64}

# Full-batch training only. Each bank has independent fixed anchors.
VOLS = ('vol_outside','vol_hot','vol_mid')
TOPS = ('top_outside','top_hot')
SIDES = ('xmin','xmax','ymin','ymax')
FACES = (*TOPS,*SIDES,'bottom')
VOLUME_M3 = float(np.prod(DIMS))
NORMALS = {'top_outside':(2,1),'top_hot':(2,1),'xmin':(0,-1),'xmax':(0,1),
           'ymin':(1,-1),'ymax':(1,1),'bottom':(2,-1)}

## Independent training, monitoring and validation banks
def scaled_counts(factor=2):
    return {k:max(1,int(round(v*factor))) for k,v in DEFAULT_COUNTS.items()}

def generate_banks(seed=42,train_factor=2,monitor_counts=None,audit_counts=None):
    monitor_counts = MONITOR_COUNTS if monitor_counts is None else monitor_counts
    audit_counts = scaled_counts(1) if audit_counts is None else audit_counts
    specs = {'train':(seed,scaled_counts(train_factor)),
             'monitor':(seed+1000,monitor_counts),
             'validation_A':(seed+3000,audit_counts),
             'validation_B':(seed+4000,audit_counts)}
    banks={}; mass=None
    for name,(s,c) in specs.items():
        bank,m=generate_points(s,c)
        if mass is not None and m!=mass: raise RuntimeError('Inconsistent quadrature masses')
        mass=m; banks[name]=bank
    return banks,mass
