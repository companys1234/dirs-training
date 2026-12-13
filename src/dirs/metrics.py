"""Synchronized wall-clock timing and censored, observed TTQ."""
import csv
import math
import time
from dataclasses import dataclass,asdict
from pathlib import Path
import torch

@dataclass(frozen=True)
class Point:
    step:int
    depth:int
    loss:float
    seconds:float
    tokens:int=0

class Tracker:
    def __init__(self,device='cpu'):
        self.device=torch.device(device); self.points=[]; self.start=None
    def sync(self):
        if self.device.type=='cuda': torch.cuda.synchronize(self.device)
    def begin(self):
        self.sync(); self.start=time.perf_counter(); self.points=[]
    def record(self,step,depth,loss,tokens=0):
        if self.start is None: raise RuntimeError('call begin first')
        self.sync(); p=Point(step,depth,float(loss),time.perf_counter()-self.start,tokens)
        validate(self.points+[p]); self.points.append(p); return p
    def save(self,path):
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+'.tmp')
        with tmp.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(Point.__dataclass_fields__)); w.writeheader(); w.writerows(asdict(p) for p in self.points)
        tmp.replace(path)

def validate(points):
    for p in points:
        if not math.isfinite(p.loss) or not math.isfinite(p.seconds) or p.seconds<0 or p.step<0 or p.depth<1 or p.tokens<0: raise ValueError('invalid curve point')
    for a,b in zip(points,points[1:]):
        if b.step<=a.step or b.seconds<a.seconds or b.tokens<a.tokens: raise ValueError('nonmonotonic curve')

def read_curve(path):
    with open(path,newline='') as f:
        points=[Point(int(r['step']),int(r['depth']),float(r['loss']),float(r['seconds']),int(r.get('tokens',0))) for r in csv.DictReader(f)]
    validate(points); return points

def ttq(points,target,*,full_depth,stable=1,direction='min'):
    validate(points)
    if stable<1 or full_depth<1 or not math.isfinite(target) or direction not in ('min','max'): raise ValueError('invalid TTQ arguments')
    count=0
    for p in points:
        hit=p.depth==full_depth and (p.loss<=target if direction=='min' else p.loss>=target)
        count=count+1 if hit else 0
        if count>=stable: return p.seconds # confirmation time, not retrospective first hit
    return None

def compare(baseline,candidate,target,*,full_depth,stable=1,direction='min'):
    b=ttq(baseline,target,full_depth=full_depth,stable=stable,direction=direction)
    c=ttq(candidate,target,full_depth=full_depth,stable=stable,direction=direction)
    return {'target':target,'stable':stable,'direction':direction,'baseline_ttq':b,'candidate_ttq':c,'speedup':b/c if b is not None and c is not None and c>0 else None,'baseline_censored':b is None,'candidate_censored':c is None}
