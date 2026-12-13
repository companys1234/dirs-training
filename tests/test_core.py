import pytest
import torch
from torch import nn
from dirs import DIRS, Schedule, Point, Tracker, ttq, compare, read_curve

class Block(nn.Module):
    def __init__(self): super().__init__(); self.out=nn.Linear(4,4)
    def forward(self,x): return x+self.out(x)
class Model(nn.Module):
    def __init__(self): super().__init__(); self.layers=nn.ModuleList([Block() for _ in range(4)])
    def forward(self,x):
        for b in self.layers: x=b(x)
        return x

@pytest.mark.parametrize('growth',['copy','late'])
def test_growth(growth):
    m=Model(); c=DIRS(m,Schedule(((0,2),(3,4))),layer_path='layers',projections=('out',),growth=growth)
    opt=torch.optim.AdamW(m.parameters()); x=torch.randn(3,4)
    y,aux=c.forward(x); (y.square().mean()+aux).backward(); assert m.layers[2].out.weight.grad is None; opt.step(); opt.zero_grad(set_to_none=True)
    before,_=c.forward(x); old_state=opt.state[m.layers[0].out.weight]['step'].clone(); c.advance(3,opt); after,_=c.forward(x)
    torch.testing.assert_close(before,after,rtol=0,atol=0); assert len(m.layers)==4; assert opt.state[m.layers[0].out.weight]['step']==old_state
    after.sum().backward(); assert m.layers[2].out.weight.grad is not None

def test_checkpoint():
    m=Model(); s=Schedule(((0,1),(3,4))); c=DIRS(m,s,layer_path='layers',projections=('out',)); c.advance(3); n=Model(); n.load_state_dict(m.state_dict()); d=DIRS(n,s,layer_path='layers',projections=('out',)); d.load_state_dict(c.state_dict()); x=torch.randn(2,4); torch.testing.assert_close(c.forward(x)[0],d.forward(x)[0])

def test_ttq():
    a=[Point(1,2,.1,1),Point(2,4,.3,2),Point(3,4,.1,3),Point(4,4,.2,4)]
    assert ttq(a,.2,full_depth=4)==3; assert ttq(a,.2,full_depth=4,stable=2)==4; assert ttq(a,.05,full_depth=4) is None
    assert compare(a,a,.2,full_depth=4)['speedup']==1

def test_csv(tmp_path):
    t=Tracker(); t.begin(); t.record(1,4,2.,10); t.save(tmp_path/'a.csv'); assert read_curve(tmp_path/'a.csv')==t.points

def test_schedule():
    assert Schedule.progressive(12,1000).stages==((0,3),(550,6),(800,12))
    with pytest.raises(ValueError): Schedule(((0,3),(1,2)))

def test_restoration_on_error():
    m=Model(); c=DIRS(m,Schedule(((0,2),(3,4))),layer_path='layers',projections=('out',));
    with pytest.raises(RuntimeError): c.forward(torch.randn(2,5))
    assert len(m.layers)==4; assert not m.layers[1]._forward_hooks
