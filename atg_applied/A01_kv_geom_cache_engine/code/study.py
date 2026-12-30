"""Frozen CPU cohort and model controls. All paths local; no remote model code."""
import os
os.environ.update(OMP_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='', PYTORCH_ENABLE_MPS_FALLBACK='0',
                  OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1',
                  HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
import hashlib
import json
import platform
import resource
import sys
from pathlib import Path
from time import perf_counter as clock

import torch
import torch.nn.functional as F
from kv_geom_cache import Gauge, KVGeomCache
from kv_geom_cache.calibration import fit, capture
from kv_geom_cache.gauge import hadamard
from kv_geom_cache.quant import quantize

def sha(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def signature(x):
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()

def setup():
    import transformers
    import pyarrow.parquet as pq
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.random.default_generator.manual_seed(713)
    base = Path(os.environ['QWEN_DIR'])
    tok = transformers.AutoTokenizer.from_pretrained(base, local_files_only=True)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        base, local_files_only=True, dtype=torch.float32, attn_implementation='sdpa').eval()
    assert all(p.device.type=='cpu' for p in model.parameters())
    meta = dict(torch=str(torch.__version__), transformers=transformers.__version__,
                platform=platform.system(), device='cpu', threads=torch.get_num_threads(),
                layers=len(model.model.layers), width=model.model.layers[0].self_attn.head_dim,
                assets={p.name:sha(p) for p in sorted(base.iterdir()) if p.suffix in ('.safetensors','.json')},
                streams={})
    data = {}
    for split,n in [('train',1024),('validation',62000),('test',130000)]:
        path, = Path(os.environ['WIKI_DIR']).glob('**/wikitext-2-raw-v1/'+split+'-*.parquet')
        text = ''.join(pq.read_table(path, columns=['text'],use_threads=False)['text'].to_pylist())
        ids = torch.tensor([tok.encode(text[:max(50000,10*n)], add_special_tokens=False)[:n]])
        assert ids.shape==(1,n)
        data[split] = ids
        meta['streams'][split] = [sha(path), n, signature(ids)]
    return tok,model,data,meta

def save(path,d):
    p=Path(path)
    p.write_text(json.dumps(d,allow_nan=False,indent=1)+'\n')
    print(p.name,p.stat().st_size,sha(p),flush=True)

def plans(model,data,meta):
    start = clock()
    blocks = model.model.layers
    trace = capture(model,data['train'],tuple(range(len(blocks))))
    maps = []
    for i,b in enumerate(blocks):
        a=b.self_attn
        g,labels=fit(trace[i],a,gain=True)
        d=g.key.size(-1)
        eye=torch.eye(d,dtype=torch.double).expand_as(g.key)
        norm=g.key.norm(dim=-2,keepdim=True)
        keys=[eye,torch.diag_embed(norm.squeeze(-2)),g.key/norm,g.key]
        fixed=Gauge.fit(*(t[...,:512,:] for t in trace[i]),a.o_proj.weight)
        values=[eye,hadamard(d).expand_as(eye),fixed.value,g.value]
        maps.append((keys,values,labels))
    meta.update(fit_s=clock()-start,modes=[a[2] for a in maps])
    return maps

def fold(model,maps,key=2,value=3):
    for b,(keys,vals,_) in zip(model.model.layers,maps):
        Gauge(keys[key],vals[value]).fold_(b.self_attn)

def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)

def att(q,k,v):
    b,h,n,d=k.shape
    w=q.double().reshape(b,h,-1,d) @ k.double().mT / d**.5
    return (w.softmax(-1) @ v.double()).reshape_as(q)

# No label selection. First two validation offsets are diagnostic replays;
# the next five windows do not intersect either diagnostic interval.
WINDOWS=[0,9216,18432,26640,34848,43056,51264]
@torch.inference_mode()
def sweep(path):
    tok,model,data,meta=setup()
    maps=plans(model,data,meta)
    layers=range(len(maps))
    rows=[]
    for start in WINDOWS:
        x=data['validation'][:,start:start+8208]
        trace=capture(model,x,tuple(layers))
        for i in layers:
            query,k,v=trace.pop(i)
            keys,vals,_=maps[i]
            proj=model.model.layers[i].self_attn.o_proj.weight.double()
            for n in (512,2048,4096,8192):
                q=query[...,n:n+16,:]
                kk,vv=k[...,:n,:],v[...,:n,:]
                ref=att(q,kk,vv)
                # Cross split, refinement, plane gain, phase, and four V maps.
                # All cells share 32 uncompressed rows and the same backend.
                grid=[(0,0,0,0),(1,1,0,0),(1,1,2,3),(1,1,3,3)]
                if start==18432 and n==8192:
                    from itertools import product
                    grid=list(product(range(2),range(2),range(4),range(4)))
                for split,refine,a,b in grid:
                    g=Gauge(keys[a],vals[b])
                    qq,kt,vt=g.transform(q,kk,vv)
                    c=KVGeomCache(sinks=4*split,residual=32-4*split,refine=bool(refine),preallocate=False)
                    c.update(kt,vt,0)
                    err=g.restore_values(att(qq,*c.layers[0].read()))-ref
                    y=err.transpose(1,2).flatten(2) @ proj.T
                    rows.append(dict(start=start,layer=i,n=n,cell=f'{split}{refine}{a}{b}',
                                     mse=err.square().mean().item(),energy=ref.square().mean().item(),
                                     relative=(err.norm()/ref.norm()).item(),out=y.square().mean().item(),
                                     query=err.square().mean((0,1,3)).tolist(),bytes=c.storage()['total']))
        print('window',start,len(rows),rss(),flush=True)
        save(path,dict(meta=meta,rows=rows))

if __name__=='__main__':
    sweep(sys.argv[1])
