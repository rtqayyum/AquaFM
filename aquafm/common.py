import hashlib, json, os, re, tempfile
from pathlib import Path

ROOT = Path(os.environ.get('AQUAFM_ROOT', Path(__file__).resolve().parents[1])).resolve()
CONFIG = Path(os.environ.get('AQUAFM_CONFIG', ROOT/'configs/pilot.json')).resolve()

def config():
    c = json.loads(CONFIG.read_text())
    if c.get('research_mode') != 'pilot_only':
        raise ValueError('Only the audited-pilot implementation is enabled in this release.')
    if not re.fullmatch(r'[A-Za-z0-9_-]+',c['name']): raise ValueError('Unsafe run name')
    if c['cadence_min'] != 15: raise ValueError('This pilot validates only the 15-minute grid')
    return c

def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,default=str).encode()).hexdigest()

def filehash(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def atomic(path, data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp=Path(f.name); f.write(data); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)

def write_json(path,obj):
    atomic(path,(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False,default=str)+'\n').encode())

def read_json(path): return json.loads(Path(path).read_text())

def run_dir(c=None): return ROOT/'results'/(c or config())['name']

def rank(): return int(os.environ.get('SLURM_PROCID','0')),int(os.environ.get('SLURM_NTASKS','1'))

def progress(msg): print(msg,flush=True)
