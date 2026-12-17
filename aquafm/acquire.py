"""Compute-node-only download adapters; raw bytes and source metadata are retained.
USGS is the only automatically harmonized provider in v0.1. Other archives are
acquired for schema audit, not misrepresented as research-ready observations.
"""
import argparse, json, os, re, time
from pathlib import Path
from urllib.parse import urlparse, urljoin
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import pandas as pd
from .common import ROOT, config, atomic, write_json, read_json, filehash, digest, rank, progress

USGS='https://api.waterdata.usgs.gov/ogcapi/v1/collections'
NEON='https://data.neonscience.org/api/v0'
EDI='https://pasta.lternet.edu/package'
HUC={'C03':'02','C04':'05','C07':'08','C08':'17'}
PROVIDERS=list(HUC)+['NEON','NTL','NOAA']

def session():
    s=requests.Session(); s.headers['User-Agent']='AquaFM-research-pilot/0.1 (academic water-quality forecasting)'
    s.mount('https://',HTTPAdapter(max_retries=Retry(total=4,backoff_factor=2,status_forcelist=[429,500,502,503,504],respect_retry_after_header=True,allowed_methods=['GET'])))
    return s

def get(s,url,path,params=None,headers=None,sha=None):
    path=Path(path); side=path.with_name(path.name+'.receipt.json')
    if path.is_file() and side.is_file():
        r=read_json(side)
        if filehash(path)!=r['sha256']: raise RuntimeError(f'Cached checksum mismatch: {path}')
        return path
    path.parent.mkdir(parents=True,exist_ok=True); temp=path.with_name(path.name+'.part')
    # Never print authenticated/signed query strings or response bodies.
    try:
        with s.get(url,params=params,headers=headers,timeout=(30,180),stream=True) as r:
            r.raise_for_status()
            with temp.open('wb') as f:
                for b in r.iter_content(1024*1024): f.write(b)
    except requests.RequestException as e:
        status=getattr(getattr(e,'response',None),'status_code',None)
        fields=','.join(sorted(params or {})) if urlparse(url).hostname=='api.waterdata.usgs.gov' else ''
        raise RuntimeError(f'Download failed ({type(e).__name__}, HTTP {status}): {urlparse(url).hostname}{urlparse(url).path}; query_fields={fields}') from None
    if sha:
        import hashlib
        h=hashlib.md5()
        with temp.open('rb') as f:
            for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
        if h.hexdigest()!=sha.lower(): raise RuntimeError(f'Provider MD5 mismatch: {path}')
    os.replace(temp,path)
    write_json(side,{'url_path':urlparse(url).scheme+'://'+urlparse(url).netloc+urlparse(url).path,'sha256':filehash(path),'bytes':path.stat().st_size,'retrieved_utc':pd.Timestamp.now(tz='UTC').isoformat()})
    return path

def pages(s,url,params,base,max_pages=None):
    all_features=[]; seen=set(); i=0
    # USGS key passed as header, never embedded into cached config or logs.
    headers={'X-Api-Key':os.environ['USGS_API_KEY']} if os.getenv('USGS_API_KEY') else {}
    while url:
        if max_pages is not None and i>=max_pages: raise RuntimeError('Pagination safety cap reached; narrow query or increase reviewed cap')
        p=get(s,url,base/f'{i:05}.json',params,headers); d=read_json(p)
        if not isinstance(d.get('features'),list): raise RuntimeError(f'Unexpected USGS schema: {p}')
        all_features.extend(d['features']); i+=1
        nxt=next((x['href'] for x in d.get('links',[]) if x.get('rel')=='next'),None)
        url=urljoin(url,nxt) if nxt else None; params=None
        if url:
            if urlparse(url).hostname!='api.waterdata.usgs.gov' or url in seen: raise RuntimeError('Unsafe or repeating pagination URL')
            seen.add(url)
        time.sleep(1.0)
    return all_features

def usgs_metadata_params(cohort, code):
    # V1 removed location/HUC fields from time-series-metadata. The combined
    # endpoint exposes both site and time-series properties, including data_type.
    return {'f':'json','hydrologic_unit_code':HUC[cohort],'parameter_code':code,
            'data_type':'Continuous values','site_type_code':'ST',
            'computation_identifier':'Instantaneous','limit':1000}


def usgs_candidates(features, c, cohort, code):
    candidates=[]
    for f in features:
        p=f.get('properties',{}); sid=p.get('id') or p.get('time_series_id')
        loc=p.get('monitoring_location_id'); start=p.get('begin'); end=p.get('end')
        coords=(f.get('geometry') or {}).get('coordinates') or []
        if (not sid or not loc or not start or not end or len(coords)<2
            or not str(p.get('hydrologic_unit_code','')).startswith(HUC[cohort])
            or p.get('parameter_code')!=code or p.get('site_type_code')!='ST'
            or p.get('data_type')!='Continuous values'
            or p.get('computation_identifier')!='Instantaneous'):
            continue
        try:
            if pd.to_datetime(start,utc=True)>pd.to_datetime(c['start'],utc=True) or pd.to_datetime(end,utc=True)<pd.to_datetime(c['end'],utc=True)-pd.Timedelta(days=1): continue
        except (TypeError,ValueError): continue
        candidates.append((str(loc),str(sid),p,coords))
    return sorted(candidates,key=lambda x:(x[0],x[1]))


def usgs(c,cohort,s):
    if not os.getenv('USGS_API_KEY','').strip():
        return {'status':'blocked','reason':'Bulk acquisition requires a USGS API key; set .secrets/usgs_api_key (see README).'}
    base=ROOT/'data/raw/usgs'/'v1-combined'/digest({k:c[k] for k in ['start','end','max_sites_per_parameter','usgs_parameters','max_metadata_pages']})[:16]/cohort
    from .data import resample
    records=[]; outcomes=[]
    for code in c['usgs_parameters']:
        progress(f'{cohort} code={code} requesting V1 combined metadata')
        md=pages(s,f'{USGS}/combined-metadata/items',usgs_metadata_params(cohort,code),base/code/'metadata',c['max_metadata_pages'])
        candidates=usgs_candidates(md,c,cohort,code)
        progress(f'{cohort} code={code} metadata_candidates={len(candidates)}')
        chosen=set(); groups={}; attempted=0
        for loc,sid,p,coords in candidates:
            if any(len(v)>=c['max_sites_per_parameter'] for v in groups.values()): break
            if loc in chosen: continue
            if attempted>=64: break
            attempted+=1
            sub=base/code/digest(sid)[:20]; chunks=[]
            edges=list(pd.date_range(c['start'],c['end'],freq='QS'))
            if not edges or edges[0]!=pd.Timestamp(c['start']): edges.insert(0,pd.Timestamp(c['start']))
            if edges[-1]!=pd.Timestamp(c['end']): edges.append(pd.Timestamp(c['end']))
            for a,b in zip(edges,edges[1:]):
                fs=pages(s,f'{USGS}/continuous/items',{'f':'json','time_series_id':sid,'datetime':a.strftime('%Y-%m-%dT00:00:00Z')+'/'+b.strftime('%Y-%m-%dT00:00:00Z'),'limit':10000},sub/a.strftime('%Y%m%d'),200)
                rows=[q.get('properties',{}) for q in fs]; chunks.extend(rows)
                progress(f'{cohort} code={code} station={loc} quarter={a:%Y%m%d} rows={len(rows)}')
            # The raw pages are authoritative; never silently merge distinct series or methods.
            if chunks:
                df=pd.DataFrame(chunks)
                need={'time','value','approval_status','unit_of_measure','time_series_id','qualifier'}
                if not need.issubset(df.columns): raise RuntimeError(f'Unexpected continuous fields for {sid}: {sorted(need-set(df.columns))}')
                df=df[(df['time_series_id'].astype(str)==sid)&(df['approval_status']=='Approved')]
                if df.empty:
                    outcomes.append({'code':code,'site':loc,'series':sid,'status':'no_approved_rows'}); continue
                mask=df['qualifier'].map(lambda x:x is None or (isinstance(x,float) and pd.isna(x)) or str(x).strip() in ('','[]','None')).astype(bool)
                df=df.loc[mask].copy()
                if df.empty:
                    outcomes.append({'code':code,'site':loc,'series':sid,'status':'no_unflagged_rows'}); continue
                df['value']=pd.to_numeric(df['value'],errors='coerce'); df['time']=pd.to_datetime(df['time'],utc=True,errors='coerce'); df=df.dropna(subset=['value','time','unit_of_measure'])
                df=df[(df.time>=pd.Timestamp(c['start'],tz='UTC'))&(df.time<pd.Timestamp(c['end'],tz='UTC'))]
                # Reject conflicting timestamps. Identical boundary duplicates are allowed.
                df=df.drop_duplicates(subset=['time','value','unit_of_measure','method_category'] if 'method_category' in df else ['time','value','unit_of_measure'])
                df=df[~df.time.duplicated(keep=False)]
                if df.unit_of_measure.nunique()!=1: outcomes.append({'code':code,'site':loc,'status':'mixed_or_missing_units'}); continue
                if 'method_category' in df and df.method_category.nunique(dropna=False)>1: outcomes.append({'code':code,'site':loc,'status':'mixed_methods'}); continue
                method=str(df.method_category.iloc[0]) if 'method_category' in df and len(df) else 'unreported'
                if df.empty: continue
                observed_unit=str(df.unit_of_measure.iloc[0]); df=df[['time','value']].sort_values('time'); out=sub/'approved.csv.gz'
                out.parent.mkdir(parents=True,exist_ok=True)
                temp=out.with_name('approved.part.gz'); df.to_csv(temp,index=False,compression='gzip'); os.replace(temp,out)
                eligible,info=resample(df,c)
                if eligible is None:
                    outcomes.append({'code':code,'site':loc,'series':sid,'status':'rejected','reason':info}); continue
                chosen.add(loc)
                groups.setdefault((observed_unit,method),set()).add(loc)
                records.append({'cohort':cohort,'provider':'USGS','station':loc,'series':sid,'parameter':code,'unit':str(p.get('unit_of_measure') or ''),'observed_unit':observed_unit,'method':method,'lat':coords[1],'lon':coords[0],'path':str(out.relative_to(ROOT)),'sha256':filehash(out),'n':len(df)})
            progress(f'{cohort} code={code} station={loc} series={sid} approved={len(df) if chunks else 0}')
        outcomes.append({'code':code,'metadata_candidates':len(candidates),'attempted':attempted,'selected':len(chosen),'selection_cap':64})
    return {'status':'downloaded' if records else 'no_eligible_records','records':records,'inventory':outcomes}

def neon(c,s):
    base=ROOT/'data/raw/neon'/c['neon_release']; token=os.getenv('NEON_API_TOKEN')
    if not token: return {'status':'blocked','reason':'NEON monthly data endpoints require NEON_API_TOKEN; obtain it from NEON Data Portal. No synthetic replacement.'}
    headers={'X-API-Token':token}; count=0
    for product in c['neon_products']:
        catalog=read_json(get(s,f'{NEON}/products/{product}',base/product/'catalog.json',{'release':c['neon_release']}))
        for site in catalog.get('data',{}).get('siteCodes',[]):
            sc=site['siteCode']
            if sc not in c['neon_sites']: continue
            for month in site.get('availableMonths',[]):
                if not c['start'][:7]<=month<c['end'][:7]: continue
                path=base/product/sc/month/'expanded.zip'
                get(s,f'{NEON}/data/package/{product}/{sc}/{month}',path,{'release':c['neon_release'],'package':'expanded'},headers)
                import zipfile
                if not zipfile.is_zipfile(path): raise RuntimeError(f'NEON response is not a ZIP: {path}')
                count+=1; progress(f'NEON {product} {sc} {month} downloaded')
    return {'status':'raw_downloaded_pending_schema_QA' if count else 'no_packages','packages':count}

def edi(c,s):
    base=ROOT/'data/raw/ntl'; count=0; packages=[]
    for ident in c['edi_packages']:
        scope='knb-lter-ntl'; root=base/str(ident); latest=get(s,f'{EDI}/eml/{scope}/{ident}',root/'revision.txt',{'filter':'newest'}).read_text().strip()
        if not re.fullmatch(r'\d+',latest): raise RuntimeError(f'Unexpected EDI revision response for {ident}')
        spec=f'{scope}/{ident}/{latest}'; folder=root/latest
        get(s,f'{EDI}/metadata/eml/{spec}',folder/'metadata.xml')
        entities=get(s,f'{EDI}/data/eml/{spec}',folder/'entities.txt').read_text().splitlines()
        for entity in entities:
            entity=entity.strip()
            if not entity: continue
            if not re.fullmatch(r'[A-Za-z0-9_-]+',entity): raise RuntimeError(f'Unexpected EDI entity ID for {ident}')
            get(s,f'{EDI}/data/eml/{spec}/{entity}',folder/(entity+'.data')); count+=1
        packages.append({'package':spec,'entities':len(entities)}); progress(f'NTL {spec}: {len(entities)} entities')
    return {'status':'raw_downloaded_pending_schema_QA','entities':count,'packages':packages}

def noaa(c,s):
    manifest=ROOT/'.secrets/noaa_downloads.json'
    if not manifest.exists(): return {'status':'blocked','reason':'NCEI accession 0200366 restricted; CDMO automated access requires authorization and static IP. Supply authorized HTTPS export URLs in .secrets/noaa_downloads.json.'}
    items=read_json(manifest); count=0
    for item in items:
        url=item['url']; name=item['name']
        if urlparse(url).scheme!='https' or not re.fullmatch(r'[A-Za-z0-9_.-]+',name) or name in ('.','..'): raise ValueError('Unsafe NOAA manifest item')
        get(s,url,ROOT/'data/raw/noaa'/name); count+=1
    return {'status':'raw_downloaded_pending_schema_QA' if count else 'blocked','files':count}

def main():
    if not os.environ.get('SLURM_JOB_ID'): raise SystemExit('Network acquisition must run inside a Slurm job.')
    c=config(); i,n=rank(); state=ROOT/'data/manifest'/c['name']/'acquisition'; state.mkdir(parents=True,exist_ok=True)
    failed=False
    # Keep USGS requests serial; USGS cautions against HPC-scale parallel downloads.
    shards=[list(HUC),['NEON'],['NTL'],['NOAA']]
    for provider in [p for shard in shards[i::n] for p in shard]:
        p=state/(provider+'.json'); old=read_json(p) if p.exists() else {}
        if old.get('config_hash')==digest(c) and old.get('status') in ('downloaded','raw_downloaded_pending_schema_QA') and (provider not in HUC or old.get('selection_version')==2):
            progress(f'SKIP completed {provider}'); continue
        try:
            s=session(); result=usgs(c,provider,s) if provider in HUC else {'NEON':neon,'NTL':edi,'NOAA':noaa}[provider](c,s)
            result.update(provider=provider,config_hash=digest(c),selection_version=2); write_json(p,result); progress(f'{provider}: {result["status"]}')
            if provider in HUC and result['status']!='downloaded': failed=True
        except Exception as e:
            write_json(p,{'provider':provider,'config_hash':digest(c),'status':'failed','error':str(e)}); progress(f'FAILED {provider}: {e}')
            if provider in HUC: failed=True
    if failed: raise SystemExit(1)
if __name__=='__main__': main()
