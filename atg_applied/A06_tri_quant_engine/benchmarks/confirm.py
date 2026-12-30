"""Disjoint article confirmation of the discovery projection interaction."""
from .intervene import (inputs,torch,Layers,safe_open,teacher,fit,folded,pullback,
                         mix,run,save,ALL,GROUPS,ZERO,clock,describe,rel,local,weight_log)


@torch.inference_mode()
def main():
    from .fast import enable
    enable()
    path,x,_=inputs()
    with safe_open(path/'model.safetensors',framework='pt',device='cpu') as f:
        net=Layers(path,f)
        ids=x['test']
        train=net.embed(x['train'][:1,:256])
        pos=net.rope(train)
        init=net.embed(ids)
        r=net.rope(init)
        states={'fp':init}
        details=[]
        for i in range(24):
            t=clock()
            l=net.layer(i)
            cal,train=teacher(l,train,pos)
            raw=folded(l,cal,'rtn',(None,None))[0]
            def step(k,layer):
                states[k]=run(layer,states.get(k,init),r)
            step('rtn',raw)
            logs={}
            for name in ('lr','rl','joint'):
                maps,diag=fit(l,cal,name)
                q=folded(l,cal,name,maps)[0]
                ref=states['fp'][:1]
                inp=states.get(name,init)[:1]
                step(name,q)
                a=run(q,ref,r)
                clean=folded(l,cal,name,maps,None)[0]
                diag['weights']=weight_log(clean,q)
                diag['scales']=describe(maps)
                del clean
                pullback(q,maps,[ZERO,ZERO],l)
                diag['pullback']=rel(run(q,ref,r),a)
                diag['local']=local(l,q,ref,r)
                diag['propagated']=local(l,q,inp,r)
                for group in GROUPS:
                    step(name+'_'+group,mix(raw,q,GROUPS[group]))
                if name=='joint':
                    # In the failed decoder rescue just V/O on previously implicated layers.
                    for tag,layers in [('early0',[0]),('early1',[1]),('early01',[0,1]),
                                       ('late',[4,6,11]),('all',range(24))]:
                        step('repair_'+tag,mix(q,raw,('v','o')) if i in layers else q)
                logs[name]=diag
                del q
            step('fp',l)
            details.append(logs)
            print('confirmation',i,clock()-t,flush=True)
        save('confirm.json',dict(loss=net.finish(states,ids),layers=details))


if __name__=='__main__':
    main()
