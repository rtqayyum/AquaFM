import argparse, csv, io, json
from collections import defaultdict
from .common import config, run_dir, write_json, read_json, atomic, ROOT, progress
from .train import experiments, load_tasks

def main():
    p=argparse.ArgumentParser(); p.add_argument('--mode',choices=['cpu','gpu'],required=True); a=p.parse_args(); c=config(); rd=run_dir(c); expected=experiments(c,a.mode); rows=[]; incomplete=[]; failures=[]
    if not (ROOT/'data/manifest'/c['name']/'tasks.json').exists():
        audit=read_json(rd/'data_audit.json') if (rd/'data_audit.json').exists() else {}
        summary={'mode':a.mode,'status':'blocked_data_gate','expected_groups':len(expected),'completed_groups':0,'metric_rows':0,'eligible_tasks':audit.get('eligible_tasks'),'missing_cohorts':audit.get('required_cohorts_missing')}
        write_json(rd/f'{a.mode}_summary.json',summary)
        atomic(rd/f'{a.mode}_report.md',('# AquaFM pilot report\n\nTraining blocked: no validated task manifest. See data_audit.json. No scientific metrics generated.\n').encode())
        progress(json.dumps(summary)); return
    m,mh=load_tasks(c)
    for model,d,s,r in expected:
        gid=f'{model}_d{d}_{r}_s{s}'; folder=rd/'experiments'/gid; done=folder/'done.json'; metrics=[]
        for f in sorted(folder.glob('*.json')):
            if f.name in ('done.json','failure.json'): continue
            try:
                v=read_json(f)
                if 'mae' in v: metrics.append(v)
            except (ValueError, OSError): failures.append(str(f))
        rows.extend(metrics)
        if not done.exists() or len(metrics)!=read_json(done).get('expected_results'): incomplete.append(gid)
    fields=sorted({k for row in rows for k in row}); buf=io.StringIO(); w=csv.DictWriter(buf,fieldnames=fields); w.writeheader(); w.writerows(rows); atomic(rd/f'{a.mode}_metrics.csv',buf.getvalue().encode())
    summary={'mode':a.mode,'scope':'REAL-DATA PILOT ONLY; not an 11-cohort or confirmatory benchmark','expected_groups':len(expected),'completed_groups':len(expected)-len(incomplete),'incomplete_groups':incomplete,'invalid_metrics':failures,'metric_rows':len(rows),'eligible_tasks':len(m['tasks']),'status':'complete' if not incomplete and not failures else 'incomplete'}; write_json(rd/f'{a.mode}_summary.json',summary)
    groups=defaultdict(list)
    for r in rows:
        if r.get('persistence_skill') is not None: groups[(r['model'],r['regime'],r['strategy'])].append(r['persistence_skill'])
    import numpy as np
    lines=['# AquaFM pilot report', '',f"Status: {summary['status']}",f"Completed experiment groups: {summary['completed_groups']}/{summary['expected_groups']}",f"Metric rows: {len(rows)}",f"Eligible tasks: {len(m['tasks'])}",'','This is a bounded 2023–2024 USGS pilot. All native-unit MAE/RMSE remain separated by task in the CSV. Transfer uses 2 source and 2 target cohorts, not the proposed 6→5 experiment. Uniformly spaced test-window subsampling is a pilot compute limit.','', '| Model | Regime | Strategy | Median persistence skill | Metric rows |','|---|---|---|---:|---:|']
    for k,v in sorted(groups.items()): lines.append('| '+' | '.join(k)+f' | {np.median(v):.4f} | {len(v)} |')
    lines+=['','Incomplete groups: '+(', '.join(incomplete) or 'None'),'','Not publication-ready: no independent statistical inference, reference-code parity or full four-network harmonization has been established.']
    atomic(rd/f'{a.mode}_report.md',('\n'.join(lines)+'\n').encode()); progress(json.dumps(summary))
    if rows and groups:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        full={k:np.median(v) for k,v in groups.items() if k[1]=='full'}
        if full:
            folder=ROOT/'figures'/c['name']; folder.mkdir(parents=True,exist_ok=True); labels=[' / '.join([k[0],k[2]]) for k in full]; fig,ax=plt.subplots(figsize=(8,max(3,.35*len(labels)))); ax.barh(labels,list(full.values())); ax.axvline(0,color='black',linewidth=.8); ax.set_xlabel('Median skill vs persistence (pilot)'); fig.tight_layout(); fig.savefig(folder/f'{a.mode}_skill.png',dpi=180); plt.close(fig)
    if incomplete or failures: raise SystemExit(1)
if __name__=='__main__': main()
