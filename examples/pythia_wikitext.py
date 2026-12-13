"""Optional HF benchmark, random initialization, paired data and fixed TTQ target."""
import argparse
import json
from pathlib import Path
import torch
from dirs import DIRS, Schedule, Tracker, compare

def main():
    from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
    from datasets import load_dataset
    p=argparse.ArgumentParser(); p.add_argument('--model',default='EleutherAI/pythia-70m'); p.add_argument('--steps',type=int,default=600); p.add_argument('--seed',type=int,default=42); p.add_argument('--ctx',type=int,default=128); p.add_argument('--batch',type=int,default=2); p.add_argument('--eval-every',type=int,default=50); p.add_argument('--eval-tokens',type=int,default=16384); p.add_argument('--target',type=float,required=True); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--out',type=Path,default=Path('runs/pythia')); a=p.parse_args()
    if min(a.ctx,a.batch,a.eval_every,a.eval_tokens)<1 or a.steps<3: p.error('invalid sizes')
    a.out.mkdir(parents=True,exist_ok=True); tok=AutoTokenizer.from_pretrained(a.model)
    def data(split,limit):
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1",split=split,streaming=True)
        ids=[]
        for row in ds:
            if row['text'].strip(): ids.extend(tok.encode(row['text'],add_special_tokens=False)); ids.append(tok.eos_token_id)
            if len(ids)>=limit: break
        return torch.tensor(ids[:limit],dtype=torch.long)
    train=data('train',2_000_000); val=data('validation',a.eval_tokens+a.ctx); test=data('test',a.eval_tokens+a.ctx)
    cfg=AutoConfig.from_pretrained(a.model); cfg.use_cache=False
    if cfg.model_type!='gpt_neox': p.error('use Pythia/GPT-NeoX')
    for key in ('attention_dropout','hidden_dropout'): setattr(cfg,key,0.)
    depth=cfg.num_hidden_layers; device=torch.device(a.device); g=torch.Generator().manual_seed(a.seed+1); starts=torch.randint(len(train)-a.ctx,(a.steps,a.batch),generator=g)
    def batch(pool,ix): return pool[ix[:,None]+torch.arange(a.ctx+1)].to(device)
    curves={}; summary={}
    for mode in ('adam','copy','dirs'):
        torch.manual_seed(a.seed); model=AutoModelForCausalLM.from_config(cfg).to(device); opt=torch.optim.AdamW(model.parameters(),lr=3e-4)
        c=DIRS(model,Schedule(((0,depth),)) if mode=='adam' else Schedule.progressive(depth,a.steps),norm_weight=.005 if mode=='dirs' else 0)
        def evaluate(pool):
            model.eval(); total=n=0
            try:
                with torch.no_grad():
                    for ix in torch.arange(0,len(pool)-a.ctx,a.ctx).split(a.batch):
                        z=batch(pool,ix); o,_=c.forward(input_ids=z,labels=z,regularize=False); count=z.shape[0]*a.ctx; total+=o.loss.item()*count; n+=count
            finally: model.train()
            return total/n
        tracker=Tracker(device); tracker.begin()
        for step,ix in enumerate(starts):
            c.advance(step,opt); opt.zero_grad(set_to_none=True); z=batch(train,ix); o,aux=c.forward(input_ids=z,labels=z); (o.loss+aux).backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
            if (step+1)%a.eval_every==0 or step+1==a.steps:
                point=tracker.record(step+1,c.depth,evaluate(val),(step+1)*a.batch*a.ctx); tracker.save(a.out/f'{mode}.csv'); print(mode,point,flush=True)
        curves[mode]=tracker.points; summary[mode]={'test_loss':evaluate(test),'wall_seconds':tracker.points[-1].seconds}; del o,aux,opt,c,model
        if device.type=='cuda': torch.cuda.empty_cache()
    for mode in ('copy','dirs'): summary[mode]['ttq']=compare(curves['adam'],curves[mode],a.target,full_depth=depth)
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
