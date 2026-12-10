import unittest, tempfile, os, subprocess, json, shutil, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from aquafm.data import window_indices, resample, split_plan
from aquafm.train import haar_denoise, scaler, evaluate
from aquafm.models import AquaFM,LSTM,CNN
from aquafm.common import digest,filehash

ROOT=Path(__file__).resolve().parents[1]

class TestPilot(unittest.TestCase):
    def test_window_split_no_leak(self):
        x=np.ones((30,2),dtype=np.float32); x[9,0]=np.nan
        idx=window_indices(x,4,10,20)
        self.assertEqual(idx.tolist(),list(range(14,20)))
        self.assertEqual(split_plan(100,'full','pooled'),(0,60,70,80,0,60))
        self.assertEqual(split_plan(100,'fewshot','adapt'),(10,18,18,20,0,8))
        self.assertEqual(split_plan(100,'transfer','adapt'),(0,8,8,10,0,8))
    def test_scaler_training_only(self):
        x=np.array([[0.,3.],[1.,3.],[100.,999.]])
        lo,s=scaler(x,0,2); np.testing.assert_equal(lo,[0,3]); np.testing.assert_equal(s,[1,1])
    def test_wavelet_shape_and_constant(self):
        x=np.ones((3,5,12),dtype=np.float32); np.testing.assert_allclose(haar_denoise(x),x,atol=1e-6)
        self.assertEqual(haar_denoise(np.random.default_rng(42).normal(size=(2,5,13))).shape,(2,5,13))
    def test_no_upsampling(self):
        c={'start':'2023-01-01','end':'2023-01-03','cadence_min':15,'min_months':0,'min_coverage':0.7}
        df=pd.DataFrame({'time':pd.date_range(c['start'],c['end'],freq='h',tz='UTC'),'value':1.})
        self.assertEqual(resample(df,c)[1],'native_cadence_too_slow')
    def test_variable_node_shapes(self):
        torch.set_num_threads(1)
        for model in [AquaFM(12),LSTM(12),CNN(12)]:
            for n in (5,8):
                x=torch.randn(2,n,12); y=model(x,x); self.assertEqual(tuple(y.shape),(2,n)); y.mean().backward()
    def test_native_metric(self):
        x=np.arange(40,dtype=np.float32).reshape(20,2); c={'lookback':2,'batch_size':4,'cadence_min':15,'max_eval_windows':0}
        m=evaluate(None,x,c,'full',(np.zeros(2),np.ones(2)),'cpu','persistence'); self.assertAlmostEqual(m['mae'],2); self.assertAlmostEqual(m['rmse'],2); self.assertAlmostEqual(m['persistence_skill'],0)
    def test_synthetic_end_to_end_and_resume(self):
        with tempfile.TemporaryDirectory(prefix='aquafm_SYNTHETIC_TEST_') as d:
            root=Path(d); shutil.copytree(ROOT/'aquafm',root/'aquafm',ignore=shutil.ignore_patterns('__pycache__'))
            c=json.loads((ROOT/'configs/pilot.json').read_text()); c.update(name='SYNTHETIC_TEST_ONLY',start='2023-01-01',end='2023-01-21',min_months=0,seeds=[42],epochs=1,patience=1,max_train_windows=16,max_validation_windows=16,max_eval_windows=16,batch_size=8)
            cfg=root/'synthetic.json'; cfg.write_text(json.dumps(c)); state=root/'data/manifest'/c['name']/'acquisition'; state.mkdir(parents=True)
            t=pd.date_range(c['start'],c['end'],freq='15min',tz='UTC',inclusive='left'); rng=np.random.default_rng(42)
            for cohort in c['required_cohorts']:
                records=[]
                for i in range(5):
                    f=root/f'data/{cohort}_{i}.csv'; pd.DataFrame({'time':t,'value':np.sin(np.arange(len(t))/25+i)+10+rng.normal(0,.03,len(t))}).to_csv(f,index=False)
                    records.append(dict(cohort=cohort,provider='USGS',station=f'{cohort}_{i}',series=f'{cohort}_s{i}',parameter='00010',unit='degC',observed_unit='degC',method='SYNTHETIC',lat=i,lon=i,path=str(f.relative_to(root)),sha256=filehash(f),n=len(t)))
                (state/f'{cohort}.json').write_text(json.dumps(dict(provider=cohort,status='downloaded',config_hash=digest(c),records=records)))
            for p in ['NEON','NTL','NOAA']:(state/f'{p}.json').write_text(json.dumps(dict(provider=p,status='blocked',reason='synthetic fixture')))
            env={**os.environ,'AQUAFM_ROOT':str(root),'AQUAFM_CONFIG':str(cfg),'SLURM_NTASKS':'1','SLURM_PROCID':'0','SLURM_CPUS_PER_TASK':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONPATH':str(root)}
            def run(*args):
                p=subprocess.run([sys.executable,'-m',*args],cwd=root,env=env,capture_output=True,text=True,timeout=120)
                self.assertEqual(p.returncode,0,p.stdout[-4000:]+'\n'+p.stderr[-4000:]); return p.stdout
            run('aquafm.data'); run('aquafm.train','--mode','cpu'); run('aquafm.report','--mode','cpu')
            summary=json.loads((root/'results'/c['name']/'cpu_summary.json').read_text()); self.assertEqual(summary['status'],'complete'); self.assertEqual(summary['expected_groups'],15)
            first=next((root/'results'/c['name']/'experiments').rglob('C*.json')); stamp=first.stat().st_mtime_ns
            self.assertIn('SKIP completed',run('aquafm.train','--mode','cpu')); self.assertEqual(first.stat().st_mtime_ns,stamp)

if __name__=='__main__': unittest.main()
