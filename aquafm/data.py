"""Build immutable 15-minute task arrays from approved USGS continuous records."""
import io, json, os
from collections import defaultdict
import numpy as np
import pandas as pd
from .common import ROOT, config, read_json, write_json, digest, atomic, filehash, run_dir, progress


def resample(df, c):
    t=pd.to_datetime(df.time,utc=True,errors='coerce'); v=pd.to_numeric(df.value,errors='coerce')
    s=pd.Series(v.to_numpy(),index=t).dropna().sort_index(); s=s[~s.index.isna()]; s=s[np.isfinite(s)]
    s=s[~s.index.duplicated(keep=False)]
    delta=s.index.to_series().diff().dt.total_seconds().dropna()/60
    if len(delta)==0: return None,'insufficient_data'
    native=float(delta.median())
    if native<=0 or native>c['cadence_min']: return None,'native_cadence_too_slow'
    if (s.index.max()-s.index.min()).days < c['min_months']*30: return None,'short_duration'
    freq=f"{c['cadence_min']}min"; ix=pd.date_range(c['start'],c['end'],freq=freq,tz='UTC',inclusive='left')
    g=s.resample(freq,label='right',closed='right'); a=g.median().reindex(ix); counts=g.count().reindex(ix,fill_value=0)
    a[counts<max(1,int(np.ceil(0.7*c['cadence_min']/native)))]=np.nan
    cov=float(a.notna().mean())
    if cov<c['min_coverage']: return None,f'coverage={cov:.4f}'
    return a.astype('float32'),{'native_cadence_min':native,'coverage':cov}


def window_indices(x, lookback, start, stop, cap=0):
    # Label times [start,stop); history may precede split but never use future observations.
    valid=np.isfinite(x).all(axis=1)
    bad=np.concatenate(([0],np.cumsum(~valid,dtype=np.int64)))
    idx=np.arange(max(lookback,start),stop,dtype=np.int64)
    idx=idx[(bad[idx+1]-bad[idx-lookback])==0]
    if cap and len(idx)>cap: idx=idx[np.linspace(0,len(idx)-1,cap,dtype=int)]
    return idx


def split_plan(T, regime, stage, strategy='S1'):
    if regime=='full':
        a,b,d=int(T*.6),int(T*.7),int(T*.8)
        if stage=='pooled': return (0,a, b,d, 0,a)
        if strategy=='S3': return (0,b,b,d,0,b)
        return (a,b,b,d,0,a)
    # For few-shot and transfer, validation is carved from permitted training budgets.
    if regime=='fewshot':
        a,b=int(T*.1),int(T*.2)
        if stage=='pooled': return (0,int(a*.8),int(a*.8),a,0,int(a*.8))
        if strategy=='S3': return (0,int(b*.8),int(b*.8),b,0,int(b*.8))
        v=a+int((b-a)*.8); return (a,v,v,b,0,int(a*.8))
    if regime=='transfer':
        b=int(T*.1); v=int(b*.8); return (0,v,v,b,0,v)
    raise ValueError(regime)


def test_start(T, regime): return int(T*{'full':.8,'fewshot':.2,'transfer':.1}[regime])


def build():
    c=config(); state=ROOT/'data/manifest'/c['name']; rd=run_dir(c); rd.mkdir(parents=True,exist_ok=True)
    statuses=[]; groups=defaultdict(list); rejected=[]
    for provider in ['C03','C04','C07','C08','NEON','NTL','NOAA']:
        p=state/'acquisition'/f'{provider}.json'
        v=read_json(p) if p.exists() else {'provider':provider,'status':'missing'}
        statuses.append({k:value for k,value in v.items() if k not in ('records','inventory')})
        if provider in c['required_cohorts'] and (v.get('status')!='downloaded' or v.get('config_hash')!=digest(c)): continue
        for record in v.get('records',[]):
            # No assumptions about cross-provider unit equivalence; group by exact observed unit + method.
            groups[(record['cohort'],record['parameter'],record['observed_unit'],record['method'])].append(record)
    manifest_path=state/'tasks.json'
    write_json(state/'provider_status.json',statuses)
    if manifest_path.exists():
        m=read_json(manifest_path)
        if m['config_hash']!=digest(c): raise RuntimeError('Frozen manifest config differs; use new run name')
        for t in m['tasks']:
            if filehash(ROOT/t['path'])!=t['sha256']: raise RuntimeError('Frozen task checksum mismatch')
        progress(f"Frozen manifest reused: {len(m['tasks'])} tasks"); return m
    tasks=[]
    for key,rows in sorted(groups.items()):
        cohort,parameter,unit,method=key; columns=[]; stations=[]; meta=[]
        for r in sorted(rows,key=lambda v:(v['lat'],v['lon'],v['station'],v['series'])):
            if r['station'] in stations: continue
            p=ROOT/r['path'];
            if filehash(p)!=r['sha256']: raise RuntimeError(f'Raw normalized file hash mismatch: {p}')
            series,info=resample(pd.read_csv(p),c)
            if series is None: rejected.append({'series':r['series'],'reason':info}); continue
            stations.append(r['station']); columns.append(series.to_numpy()); meta.append({**r,**info})
        if len(columns)<c['min_nodes']:
            rejected.append({'task':key,'reason':'insufficient_nodes','nodes':len(columns)}); continue
        x=np.stack(columns,axis=1); T=len(x); counts={}
        for regime in c['regimes']:
            a,b,v,w,*_=split_plan(T,regime,'pooled'); aa,bb,vv,ww,*_=split_plan(T,regime,'adapt')
            counts[regime]=[len(window_indices(x,c['lookback'],a,b)),len(window_indices(x,c['lookback'],v,w)),len(window_indices(x,c['lookback'],aa,bb)),len(window_indices(x,c['lookback'],vv,ww)),len(window_indices(x,c['lookback'],test_start(T,regime),T))]
        if any(min(k)<32 for k in counts.values()): rejected.append({'task':key,'reason':'insufficient_complete_windows','counts':counts}); continue
        ident=f'{cohort}_{parameter}_{digest(key)[:10]}'; out=state/'arrays'/f'{ident}.npz'; buf=io.BytesIO(); np.savez_compressed(buf,x=x); atomic(out,buf.getvalue())
        tasks.append({'id':ident,'cohort':cohort,'parameter':parameter,'unit':unit,'method':method,'stations':stations,'series_metadata':meta,'path':str(out.relative_to(ROOT)),'sha256':filehash(out),'windows':counts,'shape':list(x.shape)})
    found={t['cohort'] for t in tasks}; missing=sorted(set(c['required_cohorts'])-found)
    report={'status':'passed_pilot' if not missing and tasks else 'failed_pilot_gate','required_cohorts_missing':missing,'eligible_tasks':len(tasks),'provider_status':statuses,'rejected':rejected,'scope':'USGS-only pilot; not the proposed full 11-cohort benchmark'}
    write_json(rd/'data_audit.json',report)
    atomic(rd/'data_audit.md',('# AquaFM data audit\n\n'+f"Status: {report['status']}\n\nEligible tasks: {len(tasks)}\n\nMissing required pilot cohorts: {missing}\n\n"+'\n'.join(f"- {v['provider']}: {v['status']} — {v.get('reason',v.get('error',''))}" for v in statuses)+'\n\nNo model accuracy is reported here.\n').encode())
    if missing or not tasks: raise RuntimeError(f'Pilot data gate failed; see {rd}/data_audit.json')
    m={'config_hash':digest(c),'tasks':tasks,'scope':report['scope']}; write_json(manifest_path,m); progress(f'Eligible tasks: {len(tasks)}'); return m

if __name__=='__main__': build()
