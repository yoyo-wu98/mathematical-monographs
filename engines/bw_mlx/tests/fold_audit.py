"""Measure non-quantized full-vocabulary logit drift, including continuous baselines."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import mlx.core as mx
from cases import CACHE, SMALL, BIG, PARITY_TEXT, ROOT
from bw_mlx.data import corpus
from bw_mlx.model import cleanup, load_model, memory_policy
from bw_mlx.tokenizer import Tokenizer
from bw_mlx.precond import convert


def run():
    memory_policy()
    report={'prompt':PARITY_TEXT,'rows':[]}
    for path in (SMALL,BIG):
        tok=Tokenizer(path)
        ids=mx.array([tok.encode(PARITY_TEXT)])
        cal,_,_=corpus(tok,CACHE)
        for method,mode in [('sq_fold','mxfp4'),('sq_weight','mxfp4'),
                            ('bw_cs_diag','mxfp4'),('cs_weight','mxfp4'),
                            ('bw_fold','mxfp4'),('bw_fold','nvfp4'),('bw_fold','affine')]:
            if path==BIG and method in ('bw_cs_diag','cs_weight'):
                continue
            cleanup()
            mx.reset_peak_memory()
            net=load_model(path)
            ref=net(ids)
            mx.eval(ref)
            meta=convert(net,cal,method,mode,pack=False)
            diff=mx.abs(net(ids).astype(mx.float32)-ref.astype(mx.float32))
            row=dict(model=path.name, method=method, mode=mode if method=='bw_fold' else None,
                     max_logit_delta=diff.max().item(),mean_logit_delta=diff.mean().item(),
                     peak_gb=mx.get_peak_memory()/1e9)
            assert row['peak_gb']<9
            print(row,flush=True)
            report['rows'].append(row)
            del net,ref,diff
            cleanup()
    out=ROOT/'benchmarks/fold_audit.json'
    out.write_text(json.dumps(report,indent=2)+'\n')
    assert all(r['max_logit_delta']<.05 for r in report['rows'] if r['method']=='bw_fold')


if __name__=='__main__':
    run()
