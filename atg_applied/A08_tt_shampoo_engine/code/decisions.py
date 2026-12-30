"""Decision-time validation, separate from systems clocks."""
from study import (train,TEST,BOOKS,save,np,json,PATH,fit,unit,time,score_inflation,LIMIT)
from archive import diagnose as legacy
from tt_shampoo.optimizer import route
import bench


def measure(g,event,dense):
    w,m,n=g.shape
    g=np.asarray(g,dtype=float)
    old=legacy(g)[0]
    tick=time()
    info,terms=fit(g,estimate=True)
    ratio_time=time()-tick
    tick=time()
    decision=score_inflation(g,alpha=1.,limit=LIMIT)
    screen_time=time()-tick
    quarter=score_inflation(g,alpha=.25,limit=1.05)
    full=score_inflation(g,alpha=1.)
    q=score_inflation(g,alpha=.25)
    expected=route({**info,**decision},'auto',.5,'muon',LIMIT)
    if event:
        assert event['choice']==expected
        if 'ratio' in event:
            assert event['ratio']==info['ratio']
        else:
            # Live fallback skipped this sketch; the audit still computes it.
            assert expected=='muon' and decision['above']
        assert event['above']==decision['above']
    g=unit(g,m*n)
    z=g.reshape(w,-1)
    realigned=np.einsum('tij,tkl->ikjl',g,g).reshape(m*m,n*n)
    s=np.linalg.svd(realigned,compute_uv=False)
    row=dict(r=float(s[1]/s[0]),gap=float((s[1]-s[2])/s[0]),
             legacy=old['ratio'],proxy=old['proxy'],rhat=info['ratio'],
             I=full['ratios'][0],Q=q['ratios'][0],raw=full['raw'],choice=expected,
             above=decision['above'],screen=decision['screen'],qabove=quarter['above'],
             qscreen=quarter['screen'],shrink=info['shrink'],skew=info['skew'],
             fit_s=ratio_time,screen_s=screen_time)
    if dense:
        H=z.T@z+.1*np.eye(m*n)
        def cond(p):
            inv=np.linalg.inv(np.linalg.cholesky(p))
            e=np.linalg.eigvalsh(inv@H@inv.T)
            return float(e[-1]/e[0])
        a,b=terms[0]
        c,d=terms[1]
        p=np.kron(a,b)
        def power(x):
            e,v=np.linalg.eigh(x)
            return (v*e**.25)@v.T
        raw=np.linalg.eigvalsh(H)
        T=float(raw[-1]/raw[0])
        row.update(T=T,dense1=cond(p)/T,dense2=cond(p+np.kron(c,d))/T,
                   denseQ=cond(np.kron(power(a),power(b)))/T)
    return row


def main():
    fresh=[]
    for book in BOOKS:
        for seed in TEST:
            def observe(g,event):
                fresh.append(dict(book=book,seed=seed,step=event['step'],**measure(g,event,True)))
            train(book,seed,'Gate',.01,False,d=16,audit=observe)
            print(book,seed,len(fresh),flush=True)
    save('decisions',fresh)
    old=[]
    original=bench.diagnose
    def terminal(g):
        old.append(dict(task=r['task'],seed=r['seed'],layer=next(layers),**measure(np.asarray(g),None,False)))
        return original(g)
    bench.diagnose=terminal
    for r in json.loads((PATH/'net_test.json').read_bytes())['records']:
        if r['method']=='TT2':
            layers=iter(('qkv','out','up','down') if r['task']=='attention' else ('left','right','mix'))
            a=bench.train(r['task'],r['seed'],'TT2',r['lr'],bench.corpus('test'))
            assert a['loss']==r['loss'] and a['diag']==r['diag']
            print('terminal',len(old),flush=True)
    save('terminal',old)


if __name__=='__main__':
    main()
