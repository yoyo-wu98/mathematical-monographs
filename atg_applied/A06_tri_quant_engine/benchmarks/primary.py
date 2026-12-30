"""Fresh validation, test and calibration sensitivity. Shared FP source traces."""
from .intervene import (torch, F, np, clock, BASE, EXTRA, ZERO, tq, folded, fit,
                         teacher, run, describe, vary, project, rel, save, pullback)
from .fast import enable
from itertools import product
from copy import deepcopy


def reconstruct(l,cal,train,pos):
    # Full calibration projection-output reconstruction on exactly the same grid.
    captured=[]
    h=l.self_attn.o_proj.register_forward_pre_hook(lambda m,args:captured.append(args[0]))
    l.self_attn(l.input_layernorm(train),position_embeddings=pos,attention_mask=None)
    h.remove()
    g,u=l.mlp.gate_proj(cal[1]),l.mlp.up_proj(cal[1])
    xs=[cal[0]]*3+[captured[0].flatten(0,1)]+[cal[1]]*2+[F.silu(g)*u]
    tables=[]
    for p,x in zip(project(l).values(),xs):
        den=F.linear(x,p.weight).square().sum()
        table={}
        for j in range(-4,4):
            scale=2.**(j/8)
            delta=tq.quantize(p.weight*scale)/scale-p.weight
            table[j%8]=float(F.linear(x,delta).square().sum()/den)
        tables.append(table)
    def choose(ts):
        costs=[]
        opts=range(-4,4)
        for a,b,t in product(opts,opts,opts if len(ts)==4 else [0]):
            s=(t-a,-t-a,b-a,-b) if len(ts)==4 else (-a,b-a,-b)
            costs.append((sum(tab[j%8] for tab,j in zip(ts,s)),abs(a)+abs(b)+abs(t),(a/8,b/8,t/8)))
        return min(costs)[2]
    return [choose(tables[:4]),choose(tables[4:])]


def check_clean(net,clean,ids):
    target={}
    baseline=net.norm(clean.pop('fp'))
    # Only the unchanged twin has matching labels.
    ref=net.finish({'fp':clean['ref'][:1]},ids[:1])['fp']
    del clean['ref']
    for k,x in clean.items():
        y=net.norm(x)
        a,b=0.,0.
        for j in range(0,len(net.word),16384):
            w=net.word[j:j+16384].float()
            q=F.linear(y[:1],w)
            fp=F.linear(baseline[:1],w)
            a+=float((q-fp).square().sum())
            b+=float(fp.square().sum())
        nll=net.finish({k:x[:1]},ids)[k]
        target[k]=dict(logits=(a/b)**.5,causal=rel(y[:1,:64],y[1:,:64]),
                       nll=float(np.mean(nll)-np.mean(ref[0])),loss=nll[0])
    return target


def primary(net,x):
    ids=torch.cat([x['validation'],x['test']])
    init=net.embed(ids)
    pos=net.rope(init)
    train=net.embed(x['train'][:1,:256])
    trpos=net.rope(train)
    states={'fp':init}
    # Duplicate one window, changing exactly the second half.
    twins=init[:1].repeat(2,1,1)
    twins[1,64:]=init[1,64:]
    clean={'fp':twins}
    details=[]
    for i in range(24):
        start=clock()
        l=net.layer(i)
        cal,next_train=teacher(l,train,trpos)
        logs={'source_s':clock()-start,'rows':{}}
        source=clean['fp']
        ref=run(l,source,pos)
        cache=[]
        for name in BASE+EXTRA:
            t=clock()
            fixed=None
            policy=name
            if name=='reconstruct':
                fixed=reconstruct(l,cal,train,trpos)
                policy='rtn'
                maps,log=fit(l,cal,policy)
            elif name in tq.VALUE:
                maps,log=vary(joint,name,cache),{}
            else:
                maps,log=fit(l,cal,name,cache=cache if name=="joint" else None)
                if name=='joint':
                    joint=maps
            estimate=clock()-t
            for search in ([False,True] if name in BASE else [False]):
                k=name+('_grid' if search else '')
                t=clock()
                q,s,grid=folded(l,cal,policy,maps,search=search,fixed=fixed)
                elapsed=clock()-t
                r=dict(solve=estimate,apply=elapsed,shifts=s,grid=grid,
                       scales=describe(maps),solver=log)
                if name=='orient':
                    r['metric']=max(float(np.linalg.norm(a@a.T-b@b.T)/np.linalg.norm(b@b.T))
                                  for (_,a),(_,b) in zip(maps[0],joint[0]))
                states[k]=run(q,states.get(k,init),pos)
                if name in ('joint','orient','bounded'):
                    local=run(q,source[:1],pos)
                    pullback(q,maps,s,l)
                    r['pullback']=rel(run(q,source[:1],pos),local)
                del q
                c=folded(l,cal,policy,maps,None,fixed=s)[0]
                r['clean_local']=rel(run(c,source[:1],pos),ref[:1])
                clean[k]=run(c,clean.get(k,twins),pos)
                del c
                logs['rows'][k]=r
        clean['fp']=ref
        states['fp']=run(l,states['fp'],pos)
        train=next_train
        details.append(logs)
        print('primary layer',i,clock()-start,flush=True)
    clean['ref']=clean['fp']
    sanity=check_clean(net,clean,ids[:2])
    # Validation is reduced and policy selected before test labels are scored.
    val=net.finish({k:t[:2] for k,t in states.items()},ids[:2])
    picked=min(('safe','rtn','smooth'),key=lambda k:np.mean(val[k]))
    test=net.finish({k:t[2:] for k,t in states.items()},ids[2:])
    save('primary.json',dict(layers=details,validation=val,test=test,selected=picked,clean=sanity))


def sensitivity(net,x):
    ids=x['test']
    init=net.embed(ids)
    rope=net.rope(init)
    # All 10 calibration configurations; duplicate the primary row independently.
    rows=[]
    for count in (256,1024):
        for draw in range(5):
            train=net.embed(x['train'][draw:draw+1,:count])
            pos=net.rope(train)
            states={}
            logs=[]
            start=clock()
            for i in range(24):
                l=net.layer(i)
                cal,train=teacher(l,train,pos)
                cache=[]
                maps,stats=fit(l,cal,'joint',cache=cache)
                logs.append(stats)
                for name,v in [('joint',maps),('safe',vary(maps,'safe',cache)),('smooth',(None,None))]:
                    q=folded(l,cal,name,v)[0]
                    states[name]=run(q,states.get(name,init),rope)
                    del q
            losses=net.finish(states,ids)
            rows.append(dict(count=count,draw=draw,seconds=clock()-start,layers=logs,test=losses))
            print('sensitivity',count,draw,clock()-start,flush=True)
            save('sensitivity.json',rows)


def study(net,x,job):
    enable()
    {'primary':primary,'sensitivity':sensitivity}[job](net,x)
