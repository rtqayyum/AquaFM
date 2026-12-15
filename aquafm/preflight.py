"""Bounded live API check; diagnostic samples are never used for training."""
import argparse
import os
from datetime import datetime, timedelta, timezone
import requests
from .common import config, run_dir, write_json, progress

META = {'id', 'monitoring_location_id', 'begin', 'end', 'hydrologic_unit_code',
        'parameter_code', 'site_type_code', 'data_type', 'computation_identifier'}
OBS = {'time', 'value', 'approval_status', 'unit_of_measure', 'time_series_id', 'qualifier'}


def page(s, url, params, key):
    """One small request, no pagination or redirects; never log credentials or bodies."""
    result = {'query_fields': sorted(params), 'http_status': None}
    try:
        with s.get(url, params=params, headers={'X-Api-Key': key} if key else {},
                   timeout=(15, 40), allow_redirects=False) as r:
            result['http_status'] = r.status_code
            for name in ('X-RateLimit-Limit', 'X-RateLimit-Remaining', 'Retry-After'):
                value = r.headers.get(name, '')
                if value.isdigit(): result[name] = int(value)
            if r.status_code != 200:
                result['status'] = 'http_error'; return result, []
            data = r.json()
            features = data.get('features') if isinstance(data, dict) else None
            if not isinstance(features, list) or len(features) > params['limit']:
                result['status'] = 'unexpected_schema'; return result, []
            if any(not isinstance(f, dict) or not isinstance(f.get('properties'), dict) for f in features):
                result['status'] = 'unexpected_schema'; return result, []
            result.update(status='ok', returned=len(features),
                          fields=sorted({k for f in features for k in f['properties']}))
            return result, features
    except (requests.RequestException, ValueError) as exc:
        result.update(status='request_or_json_error', error_type=type(exc).__name__)
        return result, []


def probe(s, base, metadata_params, cohorts, c, key):
    report = {'scope': 'API diagnostic only; not scientific data', 'key_present': bool(key), 'checks': []}
    candidates = []
    failures = False
    start = datetime.fromisoformat(c['start']).replace(tzinfo=timezone.utc)
    end = datetime.fromisoformat(c['end']).replace(tzinfo=timezone.utc)
    for cohort in cohorts:
        params = metadata_params(cohort, '00010')
        params.update(limit=10)
        result, rows = page(s, base+'/combined-metadata/items', params, key)
        result.update(cohort=cohort, endpoint='combined-metadata')
        report['checks'].append(result)
        if result['status'] != 'ok':
            failures = True
            if result['http_status'] in (401, 403, 429): break
            continue
        for row in rows:
            p = row['properties']
            if not META.issubset(p):
                failures = True; result['status'] = 'metadata_fields_missing'; continue
            if (not str(p['hydrologic_unit_code']).startswith(params['hydrologic_unit_code']) or
                any(p.get(k) != params[k] for k in ('parameter_code','site_type_code','data_type','computation_identifier'))):
                failures = True; result['status'] = 'filter_mismatch'; continue
            try:
                first = datetime.fromisoformat(p['begin'].replace('Z','+00:00'))
                last = datetime.fromisoformat(p['end'].replace('Z','+00:00'))
                a, b = max(first,start), min(last,end)
                if a < b and p['id']: candidates.append((str(p['id']), a, b))
            except (TypeError, ValueError, AttributeError):
                continue
    observation_ok = False
    if not failures:
        for sid, a, b in candidates[:3]:
            t = a + (b-a)/2
            result, rows = page(s, base+'/continuous/items',
                {'f':'json','time_series_id':sid,'datetime':t.isoformat()+'/'+min(b,t+timedelta(days=1)).isoformat(),'limit':5}, key)
            result.update(endpoint='continuous')
            report['checks'].append(result)
            if result['status'] != 'ok': failures = True; break
            if rows:
                if all(OBS.issubset(r['properties']) and str(r['properties']['time_series_id']) == sid for r in rows):
                    observation_ok = True; break
                result['status'] = 'observation_fields_or_series_mismatch'; failures = True; break
    report['status'] = 'failed' if failures else ('passed' if observation_ok else 'inconclusive')
    if not observation_ok: report['note'] = 'No compatible nonempty continuous sample was confirmed; inspect checks before bulk requests.'
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--require-key', action='store_true')
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'): raise SystemExit('API probe must run in an allocated Slurm job.')
    from .acquire import USGS, HUC, usgs_metadata_params
    c = config(); key = os.getenv('USGS_API_KEY','').strip()
    if args.require_key and not key:
        result = {'status':'blocked','key_present':False,'scope':'API diagnostic only','note':'Store USGS key in .secrets/usgs_api_key or submit probe mode.'}
    else:
        with requests.Session() as s:
            s.headers['User-Agent'] = 'AquaFM-research/0.1 bounded API diagnostic'
            result = probe(s, USGS, usgs_metadata_params, HUC, c, key)
    result['job_id'] = os.environ['SLURM_JOB_ID']
    path = run_dir(c)/('api_preflight_'+result['job_id']+'.json')
    write_json(path,result)
    progress(f"API preflight: {result['status']} — {path}")
    # An empty small sample does not prove that the full benchmark is unavailable.
    if args.require_key and result['status'] == 'inconclusive':
        progress('Probe inconclusive; full eligibility audit will decide whether training can proceed.')
    elif result['status'] != 'passed': raise SystemExit(1)


if __name__ == '__main__': main()
