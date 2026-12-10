"""Resolve and cache exact public model revisions on allocated compute nodes."""
import os
from .common import ROOT,config,read_json,write_json,progress
from .models import BACKBONES

def main():
    if not os.environ.get('SLURM_JOB_ID'): raise SystemExit('Use Slurm for weight downloads.')
    from huggingface_hub import HfApi,snapshot_download
    c=config(); p=ROOT/'data/manifest'/c['name']/'backbones.json'; revs=read_json(p) if p.exists() else {}
    for name in sorted({BACKBONES[k] for k in c['gpu_models']}):
        rev=revs.get(name)
        if not rev: rev=HfApi().model_info(name).sha; revs[name]=rev; write_json(p,revs)
        snapshot_download(name,revision=rev,allow_patterns=['config.json','model.safetensors','model-*.safetensors','model.safetensors.index.json'],max_workers=2)
        progress(f'Pinned {name} {rev}')
if __name__=='__main__': main()
