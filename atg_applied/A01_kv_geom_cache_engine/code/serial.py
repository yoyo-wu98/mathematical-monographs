"""Single worker, successive fresh processes. No tail exclusion or timing thresholds."""
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from time import process_time, perf_counter

METHODS=['FP','K','Bridge','Exact','Slim','Safe','Mass','Off']

def worker(folder,kernel,m,full,rep):
    from study import setup,plans,fold,rss,torch,KVGeomCache
    from kv_geom_cache.controls import control
    import psutil
    proc=psutil.Process()
    n=2048
    steps=128
    def make():
        if m in ('Bridge','Exact','Slim'):
            split=4 if m!='Bridge' else 0
            return KVGeomCache(sinks=split,residual=32-split,refine=bool(split),
                preallocate=True,kernel=kernel,exact=m!='Slim')
        return control(m,n,rows=True)
    fit=0.
    with torch.inference_mode():
        load0=os.getloadavg()
        if full:
            tok,model,data,meta=setup()
            x=data['test'][:,104448:106624]
            if m not in ('FP','K','Bridge'):
                start=perf_counter()
                fold(model,plans(model,data,meta))
                fit=perf_counter()-start
            def step(i,j):
                return model(x[:,i:j],cache=c,use_cache=True,logits_to_keep=1).logits
        else:
            from page_bench import raw
            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
            triple=raw(folder)
            model=None
            def step(i,j):
                return c.sdpa(*(t[:,:,i:j] for t in triple))
        c=make()
        from contextlib import nullcontext
        with c.observe(model) if full else nullcontext():
            step(0,128)
            step(128,129)
        del c
        c=make()
        def measure(i,j):
            t=perf_counter()
            cpu=process_time()
            y=step(i,j)
            wall=1000*(perf_counter()-t)
            work=1000*(process_time()-cpu)
            assert y.isfinite().all()
            a=c.layers[0]
            return dict(ms=wall,cpu=work,rss=proc.memory_info().rss,retained=c.storage()['total'],
                        live=a.live,growths=a.arena.growths if a.arena else 0)
        with c.observe(model) if full else nullcontext():
            before=proc.memory_info().rss
            load=os.getloadavg()
            pre=measure(0,n)
            samples=[measure(j,j+1) for j in range(n,n+steps)]
        if c.native:
            assert c.native.calls==steps*(24 if full else 1)
        return dict(method=m,rep=rep,full=full,n=n,before=before,peak=rss(),load_init=load0,
            fit_s=fit,load=load,end_load=os.getloadavg(),prefill=pre,steps=samples,
            system=platform.system(),cores=os.cpu_count(),threads=torch.get_num_threads())

def transmit(pipe,args):
    pipe.send(worker(*args))
    pipe.close()

if __name__=='__main__':
    if sys.argv[1]=='worker':
        _,_,folder,kernel,m,full,rep=sys.argv
        print(json.dumps(worker(Path(folder),kernel,m,bool(int(full)),int(rep))))
    else:
        env=dict(os.environ,OMP_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',PYTORCH_ENABLE_MPS_FALLBACK='0',
                 VECLIB_MAXIMUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        here=Path(__file__).resolve().parent
        folder=Path(sys.argv[1]).resolve()
        full='--model' in sys.argv
        dest=folder/('model_serial.json' if full else 'serial.json')
        data=dict(cpu=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip()
                  if sys.platform=='darwin' else platform.machine(),
                  compiler=subprocess.check_output(['cc','--version'],text=True).splitlines()[0],
                  affinity='OS scheduled',thermal='not instrumented',rows=[])
        with tempfile.TemporaryDirectory() as tmp:
            kernel=Path(tmp)/'cpu.so'
            subprocess.run(['cc','-O3','-std=c11','-ffp-contract=off','-shared','-fPIC',
                            here/'kv_geom_cache/decode.c','-o',kernel,'-lm'],env=env,check=True)
            import multiprocessing as mp
            os.environ.update(env)
            os.environ['PYTHONPATH']=str(here)
            mp.set_forkserver_preload(['torch','psutil','kv_geom_cache.controls','study','page_bench'])
            ctx=mp.get_context('forkserver')
            for rep in range(3):
                order=METHODS[3*rep:]+METHODS[:3*rep]
                if rep==1:
                    order.reverse()
                for m in order:
                    read,send=ctx.Pipe(duplex=False)
                    proc=ctx.Process(target=transmit,args=(send,(folder,kernel,m,full,rep)))
                    proc.start()
                    send.close()
                    r=read.recv()
                    proc.join()
                    assert proc.exitcode==0
                    read.close()
                    data['rows'].append(r)
                    dest.write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')
                    print(rep,m,round(r['load'][0],1),round(sum(t['ms'] for t in r['steps'])/128,3),
                          dest.stat().st_size,flush=True)
