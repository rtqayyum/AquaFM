"""Resumable pooled/adapted/specialist pilot. All test windows shared by models."""
import argparse, os, random, time, math, copy
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from .common import ROOT, config, run_dir, digest, read_json, write_json, progress, rank, filehash
from .data import window_indices, split_plan, test_start
from .models import build_model, BACKBONES


def haar_denoise(x):
    """Two-level Haar soft-thresholding within each history only; pilot choice."""
    y=np.asarray(x,dtype=np.float32); L=y.shape[-1]; padded=np.pad(y,[(0,0)]*(y.ndim-1)+[(0,(-L)%4)],mode='edge')
    a=(padded[...,0::2]+padded[...,1::2])/np.sqrt(2); d=(padded[...,0::2]-padded[...,1::2])/np.sqrt(2)
    aa=(a[...,0::2]+a[...,1::2])/np.sqrt(2); dd=(a[...,0::2]-a[...,1::2])/np.sqrt(2)
    sigma=np.median(np.abs(d),axis=-1,keepdims=True)/0.67448975; t=sigma*np.sqrt(2*np.log(max(2,L)))
    soft=lambda q:np.sign(q)*np.maximum(np.abs(q)-t,0)
    d=soft(d); dd=soft(dd); a2=np.empty_like(a); a2[...,0::2]=(aa+dd)/np.sqrt(2); a2[...,1::2]=(aa-dd)/np.sqrt(2)
    out=np.empty_like(padded); out[...,0::2]=(a2+d)/np.sqrt(2); out[...,1::2]=(a2-d)/np.sqrt(2)
    return out[...,:L].astype(np.float32)


def scaler(x,a,b):
    lo=np.nanmin(x[a:b],axis=0); hi=np.nanmax(x[a:b],axis=0); scale=hi-lo
    if not np.isfinite(lo).all() or not np.isfinite(hi).all(): raise ValueError('Empty scaler training interval')
    scale[scale==0]=1; return lo.astype(np.float32),scale.astype(np.float32)

class Windows(Dataset):
    def __init__(self,x,idx,L,stats,denoise=False): self.x=x; self.idx=idx; self.L=L; self.lo,self.scale=stats; self.denoise=denoise
    def __len__(self): return len(self.idx)
    def __getitem__(self,i):
        t=int(self.idx[i]); h=((self.x[t-self.L:t]-self.lo)/self.scale).T.copy(); y=((self.x[t]-self.lo)/self.scale).copy()
        return h,haar_denoise(h) if self.denoise else h,y


def load_tasks(c):
    mpath=ROOT/'data/manifest'/c['name']/'tasks.json'; m=read_json(mpath)
    if m['config_hash']!=digest(c): raise RuntimeError('Manifest config mismatch')
    return m,filehash(mpath)


def array(t):
    p=ROOT/t['path']
    if filehash(p)!=t['sha256']: raise RuntimeError(f'Task checksum mismatch: {t["id"]}')
    return np.load(p)['x']


def loader(x,start,stop,c,stats,train=False,denoise=False,seed=42):
    cap=c['max_train_windows'] if train else c['max_validation_windows']; idx=window_indices(x,c['lookback'],start,stop,cap)
    if len(idx)==0: raise RuntimeError('No valid windows for train/validation')
    return DataLoader(Windows(x,idx,c['lookback'],stats,denoise),batch_size=c['batch_size'],shuffle=train,generator=torch.Generator().manual_seed(seed),num_workers=0)


def stage_sets(c,tasks,regime,stage,strategy):
    result=[]
    for task in tasks:
        x=array(task); T=len(x); a,b,v,w,sa,sb=split_plan(T,regime,stage,strategy)
        if regime=='fewshot' and stage=='pooled' and strategy=='S2': a,b,v,w,sa,sb=split_plan(T,regime,'adapt','S3')
        result.append((x,(a,b,v,w),scaler(x,sa,sb)))
    return result


def torch_atomic(obj,path):
    path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix('.part'); torch.save(obj,tmp); os.replace(tmp,path)


def train_stage(model,c,sets,seed,device,ckpt,identity,denoise):
    """Epoch-boundary recovery; return best validation weights, never test-selected."""
    if not sets: raise RuntimeError('No tasks in stage')
    model.to(device); opt=torch.optim.Adam((p for p in model.parameters() if p.requires_grad),lr=c['lr']); start=0; best=float('inf'); best_state=None; stale=0; elapsed=0.
    if ckpt.exists():
        state=torch.load(ckpt,map_location=device,weights_only=False)
        if state['identity']!=identity: raise RuntimeError('Checkpoint provenance mismatch; do not overwrite')
        start=state['epoch']+1; best=state['best']; best_state=state['best_model']; stale=state['stale']; elapsed=state['seconds']
        if state['complete']: model.load_state_dict(best_state); return best,elapsed
        model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer'])
        progress(f'RESUME {ckpt.name} epoch={start}')
    for epoch in range(start,c['epochs']):
        begin=time.monotonic(); torch.manual_seed(seed+epoch); random.seed(seed+epoch); model.train(); loaders=[loader(x,a,b,c,st,True,denoise,seed+epoch+i) for i,(x,(a,b,v,w),st) in enumerate(sets)]
        # Task-balanced round robin, one task per batch; no mismatched node axes.
        active=[iter(l) for l in loaders]; rng=random.Random(seed+epoch); loss_sum=0.; steps=0
        while active:
            rng.shuffle(active); keep=[]
            for it in active:
                try: h,s,y=next(it)
                except StopIteration: continue
                h,s,y=[v.to(device) for v in (h,s,y)]; opt.zero_grad(set_to_none=True); pred=model(h,s); loss=(pred-y).square().mean()
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite training loss')
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); loss_sum+=loss.item(); steps+=1; keep.append(it)
            active=keep
        model.eval(); per_task=[]
        with torch.no_grad():
            for x,(a,b,v,w),st in sets:
                loss_total=0.; count=0
                for h,s,y in loader(x,v,w,c,st,False,False):
                    h,s,y=[v.to(device) for v in (h,s,y)]; err=(model(h,s)-y).square(); loss_total+=err.sum().item(); count+=err.numel()
                per_task.append(loss_total/count)
        val=float(np.mean(per_task)); elapsed+=time.monotonic()-begin
        if not math.isfinite(val): raise FloatingPointError('Nonfinite validation loss')
        if val<best: best=val; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; stale=0
        else: stale+=1
        complete=stale>=c['patience'] or epoch+1>=c['epochs']; state={'identity':identity,'epoch':epoch,'best_model':best_state,'best':best,'stale':stale,'complete':complete,'seconds':elapsed}
        if not complete: state.update(model=model.state_dict(),optimizer=opt.state_dict())
        torch_atomic(state,ckpt)
        progress(f'EPOCH {ckpt.parent.name}/{ckpt.stem} {epoch+1}/{c["epochs"]} train_mse={loss_sum/max(1,steps):.7g} val_mse={val:.7g}')
        if complete: break
    model.load_state_dict(best_state); return best,elapsed


def evaluate(model,x,c,regime,stats,device,baseline=None):
    idx=window_indices(x,c['lookback'],test_start(len(x),regime),len(x),c['max_eval_windows']);
    if not len(idx): raise RuntimeError('No test windows')
    lo,scale=stats; ae=sse=denom=persist=0.; n=0; start=time.monotonic()
    if model is not None: model.eval()
    with torch.no_grad():
        for k in range(0,len(idx),c['batch_size']):
            ids=idx[k:k+c['batch_size']]; actual=x[ids]; last=x[ids-1]
            if baseline=='persistence': pred=last
            elif baseline=='seasonal':
                period=24*60//c['cadence_min']; prev=x[np.maximum(ids-period,0)]; pred=np.where((ids>=period)[:,None]&np.isfinite(prev),prev,last)
            else:
                h=np.stack([((x[t-c['lookback']:t]-lo)/scale).T for t in ids]); ten=torch.as_tensor(h,dtype=torch.float32,device=device); pred=model(ten,ten).cpu().numpy()*scale+lo
            if not np.isfinite(pred).all(): raise FloatingPointError('Nonfinite predictions on common test labels')
            error=pred-actual; ae+=np.abs(error).sum(dtype=np.float64); sse+=np.square(error.astype(np.float64)).sum(); denom+=np.abs(actual).sum(dtype=np.float64); persist+=np.abs(last-actual).sum(dtype=np.float64); n+=actual.size
    return {'mae':ae/n,'rmse':math.sqrt(sse/n),'wmape':100*ae/denom if denom else None,'persistence_skill':1-ae/persist if persist else None,'evaluated_windows':len(idx),'observations':n,'inference_seconds':time.monotonic()-start}


def group(c,manifest_hash,tasks,kind,depth,seed,regime,device,revision):
    gid=f'{kind}_d{depth}_{regime}_s{seed}'; rd=run_dir(c)/'experiments'/gid; ck=ROOT/'checkpoints'/c['name']/gid; rd.mkdir(parents=True,exist_ok=True)
    identity={'config':digest(c),'manifest':manifest_hash,'code':code_identity(),'model':kind,'depth':depth,'seed':seed,'regime':regime,'revision':revision}
    done=rd/'done.json'
    if done.exists():
        if read_json(done)['identity']!=identity: raise RuntimeError('Completed experiment provenance mismatch')
        progress(f'SKIP completed {gid}'); return
    targets=[t for t in tasks if t['cohort'] in ('C07','C08')] if regime=='transfer' else tasks
    sources=[t for t in tasks if t['cohort'] in ('C03','C04')] if regime=='transfer' else tasks
    if not targets or not sources: raise RuntimeError('No source or target tasks')
    def new():
        torch.manual_seed(seed); return build_model(c,kind,depth,revision)
    if kind in ('persistence','seasonal'):
        for t in targets:
            p=rd/(t['id']+'_baseline.json')
            if p.exists(): continue
            x=array(t); stats=(np.zeros(x.shape[1],dtype=np.float32),np.ones(x.shape[1],dtype=np.float32)); metrics=evaluate(None,x,c,regime,stats,device,kind)
            write_json(p,{**identity,'strategy':'baseline','task':t['id'],'cohort':t['cohort'],'parameter':t['parameter'],'unit':t['unit'],**metrics})
        write_json(done,{'identity':identity,'expected_results':len(targets)}); return
    pool=new(); best,seconds=train_stage(pool,c,stage_sets(c,sources,regime,'pooled','S1'),seed,device,ck/'pool_S1.pt',{**identity,'stage':'pool_S1'},True)
    s2=pool
    if regime=='fewshot':
        s2=new(); train_stage(s2,c,stage_sets(c,sources,regime,'pooled','S2'),seed,device,ck/'pool_S2.pt',{**identity,'stage':'pool_S2'},True)
    for t in targets:
        x=array(t); T=len(x)
        for strategy in (['S1','S3'] if regime=='transfer' else ['S1','S2','S3']):
            path=rd/f'{t["id"]}_{strategy}.json'
            if path.exists():
                old=read_json(path)
                if any(old.get(k)!=v for k,v in identity.items()): raise RuntimeError('Metric provenance mismatch')
                continue
            sets=stage_sets(c,[t],regime,'adapt',strategy); stats=sets[0][2]
            if strategy=='S2':
                model=s2; plan=split_plan(T,regime,'pooled','S2') if regime!='fewshot' else split_plan(T,regime,'adapt','S3'); stats=scaler(x,plan[4],plan[5]); val=None; dur=0.
            else:
                model=copy.deepcopy(pool) if strategy=='S1' else new()
                if strategy=='S1': model.freeze_attention()
                val,dur=train_stage(model,c,sets,seed,device,ck/f'{t["id"]}_{strategy}.pt',{**identity,'stage':strategy,'task':t['id']},False if strategy=='S1' else True)
            metrics=evaluate(model,x,c,regime,stats,device)
            write_json(path,{**identity,'strategy':strategy,'task':t['id'],'cohort':t['cohort'],'parameter':t['parameter'],'unit':t['unit'],'validation_mse':val,'train_seconds':dur,'pooled_train_seconds':seconds if strategy!='S3' else 0.,'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),**metrics}); progress(f'COMPLETED {gid} {t["id"]} {strategy} MAE={metrics["mae"]:.6g}')
    write_json(done,{'identity':identity,'expected_results':len(targets)*(2 if regime=='transfer' else 3)})


def code_identity():
    return digest({p.name:filehash(p) for p in sorted((ROOT/'aquafm').glob('*.py'))})


def experiments(c,mode):
    if mode=='cpu': return [(model,0,s,r) for model in c['cpu_models'] for s in c['seeds'] for r in c['regimes']]+[(model,0,0,r) for model in ['persistence','seasonal'] for r in c['regimes']]
    return [(model,d,s,r) for model in c['gpu_models'] for d in c['gpu_depths'] for s in c['seeds'] for r in c['regimes']]


@contextmanager
def group_lock(rd):
    lock=rd/'run.lock.d'
    lock.mkdir()
    try:
        write_json(lock/'owner.json',{'job':os.getenv('SLURM_JOB_ID'),'pid':os.getpid()})
        yield
    finally:
        (lock/'owner.json').unlink(missing_ok=True)
        lock.rmdir()


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--mode',choices=['cpu','gpu'],required=True); parser.add_argument('--index',type=int); a=parser.parse_args(); c=config(); m,mhash=load_tasks(c); i,n=rank(); torch.set_num_threads(max(1,int(os.environ.get('SLURM_CPUS_PER_TASK','1')))); torch.set_num_interop_threads(1)
    device=torch.device('cuda' if a.mode=='gpu' else 'cpu');
    if a.mode=='gpu' and not torch.cuda.is_available(): raise RuntimeError('GPU requested but CUDA unavailable')
    revs=read_json(ROOT/'data/manifest'/c['name']/'backbones.json') if a.mode=='gpu' else {}
    failed=[]
    plan=experiments(c,a.mode)
    if a.index is not None and not 0<=a.index<len(plan): raise ValueError('Invalid experiment index')
    for model,d,s,r in ([plan[a.index]] if a.index is not None else plan[i::n]):
        gid=f'{model}_d{d}_{r}_s{s}'; rd=run_dir(c)/'experiments'/gid; rd.mkdir(parents=True,exist_ok=True)
        try:
            with group_lock(rd):
                progress(f'START {gid} job={os.getenv("SLURM_JOB_ID")} array={os.getenv("SLURM_ARRAY_TASK_ID")}')
                group(c,mhash,m['tasks'],model,d,s,r,device,revs.get(BACKBONES.get(model)))
                (rd/'failure.json').unlink(missing_ok=True)
        except Exception as e:
            import traceback; traceback.print_exc(); write_json(rd/'failure.json',{'error':str(e),'group':gid}); failed.append(gid)
    progress(f'WORKER_FINISHED rank={i} failures={len(failed)}');
    if failed: raise SystemExit(1)
if __name__=='__main__': main()
