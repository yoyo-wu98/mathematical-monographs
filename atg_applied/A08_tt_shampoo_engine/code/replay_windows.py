"""Numerical replay of all 280 online windows on the current kernels."""
import json
from unittest.mock import patch
import attention
from tt_shampoo import TTShampoo
import decisions
import study
from study import BOOKS, TEST, PATH, torch, Layer, train


def check(name,rows):
    saved=json.loads((PATH/(name+'.json')).read_bytes())
    assert len(rows)==len(saved)
    keys='r rhat dense1 dense2 denseQ I Q'.split()
    delta={k:max(abs(a[k]-b[k]) for a,b in zip(rows,saved)) for k in keys}
    for a,b in zip(rows,saved):
        for k in 'book seed step layer choice above screen qabove qscreen'.split():
            assert a.get(k)==b.get(k),(k,a,b)
        assert a['above']==(a['dense1']>12) and a['qabove']==(a['denseQ']>1.05)
        assert (a['r']>=.5)==(a['rhat']>=.5)
        assert (a['dense2']<a['dense1'])==(b['dense2']<b['dense1'])
    print(name,len(rows),'max absolute changes',delta,flush=True)
    assert max(delta.values())<1e-7


def shadow(history,event):
    # A disposable optimizer, not another training run. At w+1 slot zero
    # is overwritten with itself, exposing the original ordered window.
    w=len(history)
    p=torch.nn.Parameter(torch.zeros_like(torch.from_numpy(history[0])))
    opt=TTShampoo([p],window=w,refresh=w,fallback='muon',limit=12.)
    for t in range(w+1):
        p.grad=torch.from_numpy(history[t%w])
        opt.step()
    state=opt.state[p]
    assert state['choice']==event['choice'] and not state['rejects']
    assert ('ratio' in state['info'])==(state['choice']!='muon')


def scheduled():
    for action in ('muon',1,2):
        p=torch.nn.Parameter(torch.eye(2))
        p.grad=torch.eye(2)
        o=Layer(p,'Shuffle',.003,[action])
        with patch.object(study,'fit',wraps=study.fit) as spy:
            o.step(0)
            if action=='muon':
                spy.assert_not_called()
            else:
                assert spy.call_args.kwargs['kind']==('anchor' if action==1 else 'both')


if __name__=='__main__':
    scheduled()
    rows=[]
    for book in BOOKS:
        for seed in TEST:
            def observe(g,e):
                shadow(g,e)
                rows.append(dict(book=book,seed=seed,step=e['step'],**decisions.measure(g,e,True)))
            train(book,seed,'Gate',.01,False,d=16,audit=observe)
    check('decisions',rows)
    print("Pair: 120 shadow optimizer choices matched")
    with patch.object(attention,'save',check):
        attention.run()
