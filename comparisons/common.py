from pathlib import Path
import importlib.util, json, hashlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
def load(path, name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def program():
    p=load(ROOT/'code/paper_algorithm.py','paper_baseline_core')
    p.OPEN_VIEWER=False;p.ENABLE_SURFACE_CLOSURE_GATE=False;p.GUARD_OPEN_COMPONENTS=True;p.ALLOW_COMPONENT_BAND_EXPANSION=False
    p.THICKNESS=.02;p.D_SHORT=.005;p.TOP_BAND_WIDTH=.01
    return p
def save(path,value):
    def default(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        raise TypeError(type(x).__name__)
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,default=default),encoding='utf-8')
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
