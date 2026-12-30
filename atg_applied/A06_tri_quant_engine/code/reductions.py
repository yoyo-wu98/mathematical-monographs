"""Explicit reduction contracts; no model access."""
import hashlib
import math
import re
import json
import statistics as st
from report import ROOT, require, read, FMTS, valid_shift, PINS

E=ROOT/'evidence'
BASE='rtn smooth had norm lr rl joint reverse'.split()
EXTRA='identity orient polar diagonal cap shrink ridge safe bounded reconstruct'.split()
PRIMARY=['fp',*BASE,*[k+'_grid' for k in BASE],*EXTRA]
SINGLE='q k v o gate up down'.split()
MASKS=SINGLE+'qk vo att mlp hidden'.split()
PASSES=['lr','rl','joint']
TRANSFER='fp rtn smooth had joint orient cap safe bounded'.split()
HIST=['fp','rtn','clean','orient','cap','safe','bounded','identity','norm_only','hidden_only',
      *PASSES,*['fp_'+m for m in SINGLE],*['joint_'+m for m in MASKS],
      *[k+'_'+m for k in ['lr','rl'] for m in ('qk','vo','att','mlp')]]
CONFIRM=['fp','rtn',*PASSES,*[k+'_'+m for k in PASSES for m in MASKS],
         *['repair_'+m for m in ('early0','early1','early01','late','all')]]


def keys(d,names):
    expected=set(names.split() if isinstance(names,str) else names)
    require(isinstance(d,dict) and set(d)==expected,'schema '+str(expected.symmetric_difference(d)))


def finite(x):
    if isinstance(x,dict):
        for v in x.values():
            finite(v)
    elif isinstance(x,list):
        for v in x:
            finite(v)
    elif type(x) in (float,int):
        require(math.isfinite(x),'nonfinite number')
    else:
        require(type(x) in (str,bool),'invalid field')


def vector(v,size,lo=0,hi=math.inf):
    require(type(v)==list and len(v)==size and
            all(type(t) in (int,float) and lo<=t<=hi and math.isfinite(t) for t in v),'vector')


def reduce(rows,names,n):
    keys(rows,names)
    for row in rows.values():
        require(len(row)==n,'document count')
        for loss in row:
            vector(loss,96,0,1000)
    return {k:list(map(st.fmean,v)) for k,v in rows.items()}


def ordered_digest(rows):
    """Keep target order and article boundaries, independent of JSON whitespace."""
    buf=json.dumps(rows,sort_keys=True,separators=(',',':'),allow_nan=False)
    return hashlib.sha256(buf.encode('ascii')).hexdigest()


def census(fits):
    records=[s for fit in fits for s in [*fit['head'],fit['mlp']]]
    counts=[s['iterations'] for s in records]
    return dict(count=len(records),minimum=min(counts),maximum=max(counts),
                caps=sum(s['cap'] for s in records),floors=sum(s['floors'] for s in records),
                residual=max(s['residual'] for s in records),
                backward=max(s.get('backward',0.) for s in records))


def diagnostic(d,mlp=False,once=False):
    keys(d,'iterations residual cap variances floors'+('' if mlp else ' backward'))
    vector(d['variances'],3 if mlp else 4,1e-20)
    require(type(d['iterations']) is int and type(d['cap']) is bool and
            type(d['residual']) in (float,int) and type(d['floors']) is int,'solver types')
    if once:
        require(d['iterations']==1,'one-pass count')
    elif d['iterations']<48:
        require(d['residual']<1e-8,'premature solver stop')
    require(d['floors']==d['variances'].count(1e-20) and 1<=d['iterations']<=48
        and d['residual']>=0 and d['cap']==(d['iterations']==48 and d['residual']>=1e-8)
        and 0<=d.get('backward',0)<=1e-8,'solver diagnostics')


def solver(d,enabled=True,once=False):
    keys(d,'head mlp')
    if not enabled:
        require(d==dict(head=[],mlp={}),'inactive solver')
        return
    require(len(d['head'])==2,'head count')
    for h in d['head']:
        diagnostic(h,once=once)
    diagnostic(d['mlp'],True,once)


def scales(d):
    keys(d,'heads x z')
    require(len(d['heads'])==2,'KV groups')
    for h in d['heads']:
        keys(h,'s inverse plane')
        vector(h['plane'],5)
        vector(h['s'],64)
        require(h['s']==sorted(h['s'],reverse=True) and
                abs(h['inverse']*h['s'][-1]-1)<1e-9,'spectrum')
    for k in ('x','z'):
        vector(d[k],5)


def layer(d,discovery,once=False):
    keys(d,'head mlp scales weights local propagated pullback'+(' drift orient cap' if discovery else ''))
    solver({k:d[k] for k in ('head','mlp')},once=once)
    scales(d['scales'])
    keys(d['weights'],SINGLE)
    for w in d['weights'].values():
        keys(w,'exp zero lost saturated relative')
        vector(w['exp'],5,-127,127)
        require(all(0<=w[k]<=1 for k in ('zero','lost','saturated')) and w['relative']>=0,'weight data')
    for k in ['local','propagated']+(['orient','cap'] if discovery else []):
        keys(d[k],'kl margin delta_margin v o fixed released gate_fixed gate_released')
    require(0<=d['pullback']<.001,'inverse transform check')


def validate_primary(p):
    keys(p,'layers validation test selected clean')
    require(len(p['layers'])==24,'layer count')
    val=reduce(p['validation'],PRIMARY,2)
    require(p['selected']==min(('safe','rtn','smooth'),key=lambda k:st.mean(val[k])),'selection')
    test=reduce(p['test'],PRIMARY,12)
    keys(p['clean'],PRIMARY[1:])
    for c in p['clean'].values():
        keys(c,'logits causal nll loss')
        vector(c['loss'],96)
        require(0<=c['logits']<.001 and abs(c['nll'])<.001 and c['causal']==0,'clean parity')
        require(abs(st.mean(c['loss'])-val['fp'][0]-c['nll'])<1e-4,'clean NLL')
    for l in p['layers']:
        keys(l,'rows source_s')
        keys(l['rows'],PRIMARY[1:])
        require(l['source_s']>0,'trace time')
        for k,row in l['rows'].items():
            method=k.removesuffix('_grid')
            grid=k.endswith('_grid')
            fields='solve apply shifts grid scales solver clean_local'
            if method=='orient':
                fields+=' metric'
                require(0<=row['metric']<1e-10,'metric drift')
            if method in ('joint','bounded','orient'):
                fields+=' pullback'
                require(0<=row['pullback']<.001,'inverse parity')
            keys(row,fields)
            require(row['solve']>=0 and row['apply']>0 and 0<=row['clean_local']<.001,'cost / local')
            scales(row['scales'])
            if method in BASE+['reconstruct']:
                solver(row['solver'],method in PASSES+['reverse'],method in ('lr','rl'))
            else:
                keys(row['solver'],[])
            require(len(row['shifts'])==len(row['grid'])==2,'two subblocks')
            for j,(t,g) in enumerate(zip(row['shifts'],row['grid'])):
                valid_shift(t,j==0,grid or method=='reconstruct')
                if not grid:
                    keys(g,[])
                    continue
                keys(g,'full stride stratified zero')
                for s in ['full','stride','stratified']:
                    keys(g[s],'score evaluated shift')
                    valid_shift(g[s]['shift'],j==0,True)
                    require(g[s]['score']>=0 and g[s]['evaluated']>=g['full']['score']-1.01e-7,'regret')
                require(t==g['full']['shift'] and g['full']['evaluated']==g['full']['score']
                         and g['zero']>=g['full']['score']-1.01e-7,'full grid')
        rows=l['rows']
        joint=rows['joint']['scales']
        orient=rows['orient']['scales']
        require(all(orient[k]==joint[k] for k in ('x','z')),'changed MLP summaries')
        for a,b in zip(joint['heads'],orient['heads'],strict=True):
            require(a['plane']==b['plane'],'changed plane')
            require(all(math.isclose(x,y,rel_tol=1e-11) for x,y in
                        zip(a['s'],b['s'],strict=True)),'changed Orient spectrum')
        for k in BASE:
            require(all(rows[k][f]==rows[k+'_grid'][f] for f in ('solver','scales')),
                    'cached grid fit mismatch')
    stats=primary_census(p)
    require([stats[k] for k in ('count','minimum','maximum','caps','floors')]==[144,5,15,0,0],
            'primary solver census')
    return val,test


def primary_census(p):
    return census(l['rows'][k]['solver'] for l in p['layers'] for k in ('joint','reverse'))


def parity(p,aux):
    return dict(local=max(r['clean_local'] for l in p['layers'] for r in l['rows'].values()),
                logits=max(c['logits'] for c in p['clean'].values()),
                nll=max(abs(c['nll']) for c in p['clean'].values()),
                prefix=max(c['causal'] for c in p['clean'].values()),
                explicit=max(l['explicit'] for l in aux['layers']),
                metric=max(l['rows']['orient']['metric'] for l in p['layers']))


def full(name,n,ordered):
    rows=[]
    with (E/('full_'+name+'.jsonl')).open() as f:
        for i,line in enumerate(f):
            row=json.loads(line)
            keys(row,'offset loss')
            require(row['offset']==i*512,'context index')
            v=row['loss']
            vector(v,min(n-i*512,512)-1,0,1000)
            rows.extend(v)
    require(len(rows)==n-math.ceil(n/512),'full denominator')
    ordered['full_'+name]=ordered_digest(rows)
    return [len(rows),st.fmean(rows),math.exp(st.fmean(rows))]


def paired(a,b):
    ds=[x-y for x,y in zip(a,b,strict=True)]
    return [st.mean(ds),st.stdev(ds)/math.sqrt(len(ds)),sum(t<0 for t in ds)]


def ppl(v):
    return math.exp(st.mean(v))


def controls(meta, confirmation):
    raw=read('paired')
    finite(raw)
    keys(raw,'layers documents loss validation')
    docs=raw['documents']
    end=meta['splits']['validation']['documents'][-1]['end']
    seen={d['tokens'] for split in meta['splits'].values() for d in split['documents']}
    require(len(docs)==12 and len(raw['layers'])==24,'control denominators')
    for d in docs:
        keys(d,'start end count tokens prefix')
        require(end<=d['start']<d['end'] and d['count']==128 and
                d['prefix']==d['tokens'] and re.fullmatch('[0-9a-f]{64}',d['tokens'])
                and d['tokens'] not in seen,'extra validation binding')
        seen.add(d['tokens'])
        end=d['end']
    changes=0
    for l,b in zip(raw['layers'],confirmation['layers'],strict=True):
        keys(l,'weights safe bounded')
        keys(l['weights'],SINGLE)
        for k in ('safe','bounded'):
            keys(l[k],'cached direct')
            require(l[k]['cached']==l[k]['direct'] and re.fullmatch('[0-9a-f]{64}',l[k]['cached']),
                    'decoded weight mismatch')
        for k,w in l['weights'].items():
            prior=b['joint']['weights'][k]
            keys(w,prior)
            require(all(w[t]==prior[t] for t in ('zero','lost','relative')),'decoded diagnostics')
            vector(w['exp'],5,-127,127)
            require(0<=w['saturated']<=1,'endpoint rate')
            changes+=any(w[t]!=prior[t] for t in ('exp','saturated'))
    names=['joint']+[k for k in CONFIRM if k.startswith('repair_')]
    loss=reduce(raw['loss'],names+['pulled','safe','bounded'],12)
    for k in names:
        require(raw['loss'][k]==confirmation['loss'][k],'repair replay')
    val=reduce(raw['validation'],'safe smooth rtn',12)
    return dict(loss=loss,validation=val,changed_diagnostics=changes,
                documents=ordered_digest(docs),weights=ordered_digest(raw['layers']),
                ordered=ordered_digest([raw['loss'],raw['validation']]),
                delta={k:paired(loss[k],loss['pulled']) for k in names})


def collect():
    raw={k:read(k) for k in ['cross','inputs','transfer','discovery','confirm','primary','sensitivity']}
    finite(raw)
    i=raw['inputs']
    keys(i,'dataset checkpoint model splits protocol overlap32 full')
    require(i['model']==PINS['model'] and i['overlap32']==0 and i['full']['count']==299078,
            'input bindings')
    keys(i['splits'],'train validation test')
    for k,n in zip(('train','validation','test'),(5,2,12)):
        docs=i['splits'][k]['documents']
        require(len(docs)==n and all(512<d['start']<d['end'] and d['count']==
            (1024 if k=='train' else 128) for d in docs),'article boundaries')
    c=raw['cross']
    keys(c,'rows stress')
    require([r['seed'] for r in c['rows']]==list(range(4100,4116)) and
            len(c['stress'])==16 and sum(x['status']=='rejected' for x in c['stress'])==8,'seed grid')
    for row in c['rows']:
        keys(row,['seed','risk',*FMTS])
        keys(row['risk'],'rtn had lr rl joint canonical random')
        require(all(abs(row['risk'][k]-3.171352576)<1e-9 for k in ('joint','canonical','random')),'orbit')
        for fmt in FMTS:
            a=row[fmt]
            keys(a,'chain gated chain_gap gated_gap')
            keys(a['chain'],row['risk'])
            keys(a['gated'],BASE+[m+'_grid' for m in BASE])
            for kind,winner in [('chain','canonical'),('gated','joint_grid')]:
                diff=a[kind][winner]-min(v for k,v in a[kind].items() if k!=winner and
                                          (kind=='chain' or k.endswith('_grid')))
                require(diff==a[kind+'_gap'] and (kind!='chain' or diff<0),'paired gap')
    d,b,p=raw['discovery'],raw['confirm'],raw['primary']
    keys(d,'loss layers one_window')
    keys(b,'loss layers')
    require(len(d['layers'])==len(b['layers'])==24,'depth')
    for l in d['layers']:
        layer(l,True)
    for l in b['layers']:
        keys(l,PASSES)
        for k,a in l.items():
            layer(a,False,k!='joint')
    old=reduce(d['loss'],HIST,8)
    one=reduce(d['one_window'],'insert restore',24)
    confirm=reduce(b['loss'],CONFIRM,12)
    val,test=validate_primary(p)
    for k in ['fp','rtn',*PASSES]:
        require(p['test'][k]==b['loss'][k],'ordered primary/confirmation mismatch')
    for row,l in zip(b['layers'],p['layers'],strict=True):
        for k in PASSES:
            require(l['rows'][k]['solver']=={f:row[k][f] for f in ('head','mlp')},
                    'confirmation solve mismatch')
    aux=read('independent')
    keys(aux,'layers loss')
    channel=reduce(aux['loss'],['channel'],12)['channel']
    require(len(aux['layers'])==24,'explicit depth')
    for j,l in enumerate(aux['layers']):
        keys(l,'shifts explicit channel seconds')
        require(l['shifts']==p['layers'][j]['rows']['joint_grid']['shifts'] and
                0<=l['explicit']<1e-4 and l['seconds']>0 and len(l['channel'])==2,'explicit fold')
        for arm in l['channel']:
            keys(arm,'best relative')
            vector(arm['relative'],8)
            require(arm['best']==arm['relative'].index(min(arm['relative'])),'channel index')
    transfer=raw['transfer']
    keys(transfer,'checkpoint model loss fit_s tokens plan overlap32')
    keys(transfer['fit_s'],TRANSFER)
    require(transfer['overlap32']==0 and len(transfer['tokens']['test'])==12,'second split')
    small=reduce(transfer['loss'],TRANSFER,12)
    draws=raw['sensitivity']
    require([(r['count'],r['draw']) for r in draws]==[(n,i) for n in (256,1024)
            for i in range(5)],'draw matrix')
    res=[]
    for r in draws:
        keys(r,'count draw layers seconds test')
        require(len(r['layers'])==24 and r['seconds']>0,'sensitivity trace')
        for l in r['layers']:
            solver(l)
        res.append(reduce(r['test'],'joint safe smooth',12))
    require(all(v==p['test'][k] for k,v in draws[0]['test'].items()),'ordered draw zero')
    require(all(l['rows']['joint']['solver']==r for l,r in
                zip(p['layers'],draws[0]['layers'],strict=True)),'draw zero solve mismatch')
    sens=census(l for draw in draws for l in draw['layers'])
    require(sens['count']==720 and sens['caps']==sens['floors']==0,'draw census')
    ordered={k:ordered_digest(v) for k,v in {
        'discovery':[d['loss'],d['one_window']], 'confirmation':b['loss'],
        'primary':[p['validation'],p['test'],{k:r['loss'] for k,r in p['clean'].items()}],
        'sensitivity':[r['test'] for r in draws], 'independent':aux['loss'],
        'transfer':transfer['loss']}.items()}
    # Per-document oracle contrast is descriptive: no new policy is selected.
    margins={}
    for suffix in ('','_grid'):
        family=[k+suffix for k in BASE]
        for k in family:
            margins[k]=[a-min(test[m][j] for m in family if m!=k)
                        for j,a in enumerate(test[k])]
    with (E/'full_safe.jsonl').open() as fsafe,(E/'full_smooth.jsonl').open() as fsmooth:
        chunk_wins=sum(st.mean(json.loads(x)['loss'])<st.mean(json.loads(y)['loss'])
                       for x,y in zip(fsafe,fsmooth,strict=True))
    return dict(ordered=ordered,primary_census=primary_census(p),sensitivity_census=sens,
        parity=parity(p,aux),controls=controls(i,b),chunk_wins=chunk_wins,channel=channel,channel_paired=paired(channel,test['smooth']),
        matched_gaps=margins,old=old,one=one,confirm=confirm,val=val,test=test,small=small,draws=res,
        full={k:full(k,i['full']['count'],ordered) for k in ('fp','smooth','safe')},
        paired={k:paired(v,test['smooth']) for k,v in test.items()},
        transfer_paired={k:paired(v,small['smooth']) for k,v in small.items()})

def empirical(r):
    """Rendered table bodies; raw paired deltas retained in observations."""
    tables={}
    def add(key,*cells):
        tables.setdefault(key,[]).append(' & '.join(map(str,cells))+r' \\')
    c=read('cross')
    for f in FMTS:
        a=[v[f] for v in c['rows']]
        avg=lambda kind,k:st.fmean(y[kind][k] for y in a)
        gap=[v['chain_gap'] for v in a]
        add('canonical',f.upper(),*[f"{avg('chain',k):.7f}" for k in ('joint','random','canonical')],
            f'{st.mean(gap):+.7f}',f'{st.stdev(gap):.7f}',sum(x<0 for x in gap))
        add('matched',f.upper(),*[f"{avg('gated',k+'_grid'):.6f}" for k in
            ('lr','rl','joint','norm')],sum(v['gated']['norm_grid']<v['gated']['joint_grid'] for v in a))
    for k in ('old','confirm'):
        a=r[k]
        for name in PASSES:
            cols=['qk','vo','att','mlp']
            add('causal',k,name,*[f'{ppl(a[n]):.2f}' for n in
                ['rtn',*[name+'_'+m for m in cols],name]])
            if k=='confirm' or name=='joint':
                interaction=st.mean(a[name+'_vo'])+st.mean(a['rtn'])-st.mean(a[name+'_v'])-st.mean(a[name+'_o'])
                add('single',k,name,*[f'{ppl(a[name+"_"+m]):.2f}' for m in SINGLE],f'{interaction:+.3f}')
    d=read('discovery')
    for k in ('local','orient','cap','propagated'):
        add('frozen',k,*[f'{st.fmean(l[k][n] for l in d["layers"]):.4f}'
                for n in ('v','o','fixed','released','kl','gate_fixed','gate_released')])
    sham=r['controls']
    repairs=['repair_'+k for k in ('early0','early1','early01','late','all')]
    add('repair','PPL',*[f"{ppl(sham['loss'][k]):.2f}" for k in ['pulled',*repairs]])
    for j,(label,zero,fmt) in enumerate([('Gap','0','+.3f'),('SE','-','.3f'),('Wins','-','d')]):
        add('repair',label,zero,*[format(sham['delta'][k][j],fmt) for k in repairs])
    p=read('primary')
    for name in BASE:
        pair=[name,name+'_grid']
        cost=[sum(l['rows'][k]['solve']+l['rows'][k]['apply'] for l in p['layers']) for k in pair]
        grid=[g for l in p['layers'] for g in l['rows'][pair[1]]['grid']]
        regret=[10000*st.mean(g[q]['evaluated']-g['full']['evaluated'] for g in grid)
                for q in ('stride','stratified')]
        add('budget',name,*[f'{ppl(r["test"][k]):.2f}' for k in pair],
            *[f'{v:.1f}' for v in cost],*[f'{v:.2f}' for v in regret])
    for k in ['fp','rtn','smooth','had','joint','joint_grid',*EXTRA]:
        diff,se,w=r['paired'][k]
        add('rescue',k.replace('_grid','+'),f'{ppl(r["val"][k]):.2f}',f'{ppl(r["test"][k]):.2f}',
            f'{diff:+.4f}',f'{se:.4f}',w)
    for n,ds in [(256,r['draws'][:5]),(1024,r['draws'][5:])]:
        for k in ('joint','safe','smooth'):
            z=[st.mean(t[k]) for t in ds]
            add('draws',n,k,f'{math.exp(st.mean(z)):.2f}',f'{st.stdev(z):.4f}',
                f'{math.exp(min(z)):.2f}',f'{math.exp(max(z)):.2f}')
    for k in TRANSFER:
        d,se,w=r['transfer_paired'][k]
        add('transfer',k,f'{ppl(r["small"][k]):.2f}',f'{d:+.4f}',f'{se:.4f}',w)
    for k,(n,mu,v) in r['full'].items():
        add('full',k,n,f'{mu:.6f}',f'{v:.4f}')
    return {k:'\n'.join(v) for k,v in tables.items()}
