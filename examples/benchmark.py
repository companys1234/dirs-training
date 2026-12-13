"""Paired synthetic regression smoke benchmark; not evidence of LM speedup."""
import argparse
from pathlib import Path
import torch
from torch import nn
from dirs import DIRS, Schedule, Tracker, compare

class Block(nn.Module):
    def __init__(self,width):
        super().__init__(); self.norm=nn.LayerNorm(width); self.up=nn.Linear(width,2*width); self.out=nn.Linear(2*width,width)
    def forward(self,x): return x+self.out(torch.nn.functional.gelu(self.up(self.norm(x))))

class Model(nn.Module):
    def __init__(self,width=64,depth=8):
        super().__init__(); self.layers=nn.ModuleList([Block(width) for _ in range(depth)]); self.head=nn.Linear(width,1)
    def forward(self,x):
        for b in self.layers: x=b(x)
        return self.head(x)

def run(mode,steps,device,seed,out):
    torch.manual_seed(seed); g=torch.Generator().manual_seed(seed+1)
    x=torch.randn(2048,64,generator=g).to(device); y=x[:,:4].sum(-1,keepdim=True)
    v=torch.randn(512,64,generator=g).to(device); vy=v[:,:4].sum(-1,keepdim=True)
    batches=torch.randint(len(x),(steps,32),generator=g)
    model=Model().to(device); opt=torch.optim.AdamW(model.parameters(),lr=.001)
    schedule=Schedule(((0,8),)) if mode=='adam' else Schedule.progressive(8,steps)
    ctrl=DIRS(model,schedule,layer_path='layers',projections=('out',),norm_weight=.005 if mode=='dirs' else 0)
    tracker=Tracker(device); tracker.begin()
    for step,ix in enumerate(batches):
        ctrl.advance(step,opt); opt.zero_grad(set_to_none=True)
        pred,aux=ctrl.forward(x[ix]); loss=(pred-y[ix]).square().mean(); (loss+aux).backward(); opt.step()
        if (step+1)%10==0 or step+1==steps:
            model.eval()
            with torch.no_grad(): pred,_=ctrl.forward(v,regularize=False); val=(pred-vy).square().mean().item()
            model.train(); tracker.record(step+1,ctrl.depth,val,(step+1)*32); tracker.save(out/f'{mode}.csv')
    return tracker.points

def main():
    p=argparse.ArgumentParser(); p.add_argument('--steps',type=int,default=100); p.add_argument('--seed',type=int,default=42); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--out',type=Path,default=Path('runs')); p.add_argument('--target',type=float,default=.5); a=p.parse_args(); torch.set_num_threads(1)
    curves={m:run(m,a.steps,a.device,a.seed,a.out) for m in ('adam','copy','dirs')}
    for m in ('copy','dirs'): print(m,compare(curves['adam'],curves[m],a.target,full_depth=8))
if __name__=='__main__': main()
