"""Explicit, single-process eager-mode depth controller."""
from dataclasses import dataclass
import math
import torch
from torch import nn

@dataclass(frozen=True)
class Schedule:
    stages: tuple[tuple[int, int], ...]
    def __post_init__(self):
        if not self.stages or self.stages[0][0] != 0:
            raise ValueError('schedule must start at step 0')
        if any(s < 0 or d < 1 for s,d in self.stages) or any(b[0]<=a[0] or b[1]<=a[1] for a,b in zip(self.stages,self.stages[1:])):
            raise ValueError('steps and depths must strictly increase')
    @classmethod
    def progressive(cls, depth, steps):
        if depth<1 or steps<3: raise ValueError('depth >= 1 and steps >= 3 required')
        stages=[(0,max(1,depth//4))]
        for s,d in [(int(.55*steps),max(1,depth//2)),(int(.8*steps),depth)]:
            if d>stages[-1][1]: stages.append((s,d))
        return cls(tuple(stages))
    def depth_at(self, step):
        if step<0: raise ValueError('negative step')
        return max(d for s,d in self.stages if s<=step)

def _resolve(obj,path):
    for key in path.split('.'): obj=getattr(obj,key)
    return obj

def zero_projections(block, paths):
    with torch.no_grad():
        for path in paths:
            p=_resolve(block,path)
            p.weight.zero_()
            if getattr(p,'bias',None) is not None: p.bias.zero_()

class DIRS:
    """All blocks remain registered except during synchronous forward.

    Construct optimizer over the full model. Call advance before forward, at
    optimizer-step boundaries only. No gradient checkpointing or torch.compile.
    """
    def __init__(self, model, schedule, *, layer_path=None, projections=None,
                 growth='copy', norm_weight=0.005, norm_layers=None):
        if growth not in ('copy','late'): raise ValueError('growth must be copy or late')
        if not math.isfinite(norm_weight) or norm_weight<0: raise ValueError('invalid norm weight')
        self.model=model; self.schedule=schedule; self.growth=growth; self.norm_weight=norm_weight
        if layer_path is None:
            kind=getattr(getattr(model,'config',None),'model_type',None)
            if kind=='gpt_neox': layer_path='gpt_neox.layers'; projections=projections or ('attention.dense','mlp.dense_4h_to_h')
            elif kind=='gpt2': layer_path='transformer.h'; projections=projections or ('attn.c_proj','mlp.c_proj')
            else: raise ValueError('provide layer_path and residual output projections for custom model')
        if not projections: raise ValueError('residual output projection paths required')
        self.projections=tuple(projections)
        parent,_,key=layer_path.rpartition('.'); self.parent=_resolve(model,parent) if parent else model; self.key=key
        self.blocks=getattr(self.parent,key)
        if not isinstance(self.blocks,nn.ModuleList): raise TypeError('expected ModuleList')
        self.full_depth=len(self.blocks)
        if schedule.stages[-1][1]!=self.full_depth: raise ValueError('schedule must end at full depth')
        self.depth=schedule.depth_at(0); self.step=0
        self.norm_layers=set(norm_layers if norm_layers is not None else [max(1,self.full_depth*i//4) for i in range(1,5)])
        if any(i<1 or i>self.full_depth for i in self.norm_layers): raise ValueError('norm_layers are 1-based')
        if getattr(model,'is_gradient_checkpointing',False): raise ValueError('disable gradient checkpointing')
        self.hf=hasattr(model,'config') and getattr(model.config,'model_type',None) in ('gpt_neox','gpt2')
    def advance(self, step, optimizer=None):
        if step<self.step: raise ValueError('step cannot decrease')
        new=self.schedule.depth_at(step); old=self.depth
        for i in range(old,new):
            b=self.blocks[i]
            if self.growth=='copy': b.load_state_dict(self.blocks[old-1].state_dict())
            zero_projections(b,self.projections)
            for p in b.parameters():
                p.grad=None
                if optimizer is not None: optimizer.state.pop(p,None)
        self.depth=new; self.step=step
        return old,new
    def forward(self,*args,regularize=True,token_mask=None,**kwargs):
        if getattr(self.model,'is_gradient_checkpointing',False): raise ValueError('disable gradient checkpointing')
        if self.hf:
            if kwargs.get('past_key_values') is not None: raise ValueError('KV cache unsupported')
            kwargs['use_cache']=False
        penalties=[]; handles=[]
        def hook(m,inputs,out):
            h=out[0] if isinstance(out,(tuple,list)) else out
            if token_mask is not None:
                h=h[token_mask.bool()]
            penalties.append(h.float().square().mean() if h.numel() else h.float().sum()*0)
        try:
            if regularize and self.norm_weight and torch.is_grad_enabled():
                for i in sorted(self.norm_layers):
                    if i<=self.depth: handles.append(self.blocks[i-1].register_forward_hook(hook))
            setattr(self.parent,self.key,nn.ModuleList(list(self.blocks)[:self.depth]))
            output=self.model(*args,**kwargs)
        finally:
            setattr(self.parent,self.key,self.blocks)
            for h in handles: h.remove()
        aux=self.norm_weight*torch.stack(penalties).mean() if penalties else next(self.model.parameters()).new_zeros(())
        return output,aux
    def state_dict(self): return {'step':self.step,'depth':self.depth,'schedule':self.schedule.stages,'growth':self.growth,'norm_weight':self.norm_weight,'norm_layers':sorted(self.norm_layers)}
    def load_state_dict(self,state):
        if any(state[k]!=v for k,v in self.state_dict().items() if k not in ('step','depth')): raise ValueError('controller configuration mismatch')
        if self.schedule.depth_at(state['step'])!=state['depth']: raise ValueError('invalid saved depth')
        self.step=state['step']; self.depth=state['depth']
