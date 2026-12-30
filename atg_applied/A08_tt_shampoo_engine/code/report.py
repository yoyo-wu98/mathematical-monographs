"""Stdlib reductions used verbatim by the paper and the checker."""
from statistics import mean, stdev, median
from math import sqrt

# 0.975 quantiles for paired Student intervals, no three-decimal rounding.
T9 = 2.262157162798205
T5 = 2.570581835636314

QUAD = ("parity16", "skew", "circulant", "bilinear")
NET = ("attention", "coupled")
BASE = ("SGD","AdamW","Muon","Shampoo","SOAP")
QM = BASE+("TT2","Window")
NM = BASE+("TT1","TT2","Gate")
LAYERS = dict(attention=("qkv","out","up","down"), coupled=("left","right","mix"))


def pick(data, task, method):
    return sorted((r for r in data if r["task"]==task and r["method"]==method),
                  key=lambda r:r["seed"])


def fmt(x):
    return f"{x:.3g}"


def tables(q, n, probes):
    out = {}
    def add(k,*row):
        out.setdefault(k,[]).append([str(x) for x in row])
    for task in QUAD:
        spec = pick(q,task,"TT2")[0]["spec"]
        add("spectrum",task,*[f"{spec[k]:.3f}" for k in ("raw","marginal","oracle","ratio")])
        for method in QM:
            a = pick(q, task, method)
            hits = [r["hit"] for r in a if r["hit"] is not None]
            add(task,method,fmt(a[0]["lr"]),len(hits),fmt(median(hits)) if hits else "--",
                fmt(mean(r["loss"] for r in a)),fmt(mean(r["final"] for r in a)),
                f"{median(r['us'] for r in a):.1f}",a[0]["bytes"])
    for task in NET:
        ours = pick(n,task,"TT2")
        for method in NM:
            a = pick(n, task, method)
            y = [r["loss"] for r in a]
            add(task,method,fmt(a[0]["lr"]),f"{mean(y):.5f}", f"{stdev(y):.4f}",
                f"{median(r['us'] for r in a)/1000:.3f}",
                f"{median(r['opt_us'] for r in a)/1000:.3f}",
                int(median(r["bytes"] for r in a)))
            if method != "TT2":
                d = [r["loss"]-v for r,v in zip(ours,y)]
                h = T9*stdev(d)/sqrt(len(d))
                add(task+"_pairs",method,*(f"{z:+.5f}" for z in (mean(d),mean(d)-h,mean(d)+h)),
                    sum(x < 0 for x in d),
                    f"{median(r['us']/b['us'] for r,b in zip(ours,a)):.2f}")
        gate = pick(n,task,"Gate")
        for i,k in enumerate(LAYERS[task]):
            def avg(m,field="ratio"):
                return f"{mean(r['diag'][k][field] for r in pick(n,task,m)):.3f}"
            cnt = [sum(r["counts"][i][j] for r in gate) for j in range(4)]
            add(task+"_diag",k,avg("AdamW"),avg("TT1"),avg("TT2"),avg("Gate"),
                avg("TT2","proxy"),avg("TT2","shrink"),cnt[1],sum(cnt[2:]))
    for r in probes["sweep"]:
        add("sweep",r["n"],round(r["fit_us"]),round(r["solve_us"]),
            *[fmt(r[k]["residual"]) for k in ("float64","fp16","int8")],
            r["int8"]["bytes"])
    return out


def audit_rows(layers):
    out = []
    for k in LAYERS["attention"]+LAYERS["coupled"]:
        a = [v for v in layers if v["layer"]==k]
        out.append([k]+[f"{mean(v[col] for v in a):.3f}" for col in
                        ("projected","exact","proxy","KT")]+[
                       str(sum((v["projected"]>=.5)!=(v["exact"]>=.5) for v in a)),
                       str(sum((v["proxy"]>1.05)!=(v["KT"]>1.05) for v in a))])
    return out


def tex(rows):
    return "\n".join(" & ".join(row)+r" \\" for row in rows)


if __name__=="__main__":
    import json
    from pathlib import Path
    def load(k):
        return json.loads((Path(__file__).resolve().parents[1]/"evidence"/(k+".json")).read_bytes())
    for name,rows in tables(load("quad_test")["records"],load("net_test")["records"],
                            load("probes")).items():
        print(name,tex(rows),sep="\n")


def upgrade(load):
    """Publish reductions from raw rows only. Seed is the paired block."""
    out={}
    def add(k,*row):
        out.setdefault(k,[]).append([str(x) for x in row])
    for name in ('terminal','decisions','attention'):
        rows=load(name)
        for k in ('legacy','rhat'):
            tp,fp,fn,tn=[sum((r[k]>=.5)==a and (r['r']>=.5)==b for r in rows)
                          for a,b in ((1,1),(1,0),(0,1),(0,0))]
            add('accuracy',name,k,f"{mean(abs(r[k]-r['r']) for r in rows):.5f}",
                tp,fp,fn,tn,sum(r['screen'] for r in rows))
        if name!='terminal':
            add('policy',name,len(rows),sum(r['choice']==1 for r in rows),
                sum(r['choice']==2 for r in rows),sum(r['choice']=='muon' for r in rows),
                sum(r['dense2']<r['dense1'] for r in rows),
                sum((r['proxy']>1.05)!=(r['denseQ']>1.05) for r in rows),
                sum(r['qabove']!=(r['denseQ']>1.05) for r in rows),
                sum(r['above']!=(r['dense1']>12) for r in rows))
    rows=load('cross_test')['records']
    for task in QUAD:
        for name in ('Known','KnownRMS','Fit','FitRMS','Scaled'):
            a=pick(rows,task,name)
            if not a:
                continue
            hits=[r for r in a if r['hit']]
            err=[r['checks'][1]['error'] for r in a if r['checks'][1]['error'] is not None]
            add('factorial',task,name,fmt(a[0]['lr']),len(hits),
                fmt(median(r['hit'] for r in hits)) if hits else '--',
                fmt(mean(r['loss'] for r in a)),fmt(median(r['checks'][1]['K'] for r in a)),
                fmt(median(err)) if err else '--',
                fmt(1000*median(r['clock'] for r in hits)) if hits else '--')
    rows=load('study_test')['records']
    chosen=load('study_pilot')['chosen']
    def arm(name):
        return sorted((r for r in rows if r['method']==name),key=lambda r:(r['seed'],r['book']))
    for name in ('AdamW','AdamRMS','Polar','SOAP','Shampoo','TT1','Long','Sym','Power',
                 'TT2','Clip','Ratio','Inflate','Gate','Shuffle'):
        a=arm(name)
        hits=[r['hit'] for r in a if r['hit'] is not None]
        add('frontier',name,*[round(chosen[str(k)][name]*1000) for k in (1342,1661)],
            *[f"{mean(r['loss'] for r in a if r['book']==k):.4f}" for k in (1342,1661)],
            f"{mean(r['timed'][3] for r in a):.4f}",fmt(median(r['timed'][0] for r in a)),
            f"{median(r['seconds'] for r in a):.3f}",len(hits),
            fmt(median(hits)) if hits else '--',max(r['peak'] for r in a))
        events=[e for r in a for e in r['events'][:10]]
        if events:
            two=[e for e in events if e['choice']==2]
            add('cost',name,len(two),sum(e['choice']=='muon' for e in events),
                sum(e['skew'] for e in two),sum(e['shrink']<1 for e in two),
                *[f'{1000*median(f(r) for r in a):.2f}' for f in (
                    lambda r:r['cold'],lambda r:(r['seconds']-r['cold'])/159,
                    lambda r:r['fit']/len(r['events']),lambda r:r['apply']/r['curve'][-1][0],
                    lambda r:r['bridge']/r['curve'][-1][0])])
    for left,right in [('TT2','TT1'),('Gate','Shuffle'),('TT2','Sym'),('TT2','Power'),
                       ('TT2','Long'),('Gate','TT1'),('Gate','Ratio'),('Gate','Inflate'),
                       ('TT2','AdamW')]:
        for mode in (['step','time'] if right in ('TT1','Shuffle','Long','AdamW') else ['step']):
            def loss(r):
                return r['loss'] if mode=='step' else r['timed'][3]
            d=[loss(a)-loss(b) for a,b in zip(arm(left),arm(right),strict=True)]
            z=[mean(d[i:i+2]) for i in range(0,len(d),2)]
            h=T5*stdev(z)/sqrt(6)
            add('contrasts',left+'-'+right,mode,*(f'{v:+.5f}' for v in
                (mean(z),mean(z)-h,mean(z)+h)),sum(x<0 for x in z))
    rows=load('cap_test')['records']
    for name in ('TT1','Long','Sym','TT2','Gate','Shuffle'):
        a=arm(name)
        events=[e for r in a for e in r['events'][:10]]
        add('cap',name,max(r['peak'] for r in a),
            f"{mean(r['loss'] for r in a):.5f}",f"{mean(r['timed'][3] for r in a):.5f}",
            fmt(median(r['timed'][0] for r in a)),*(sum(e['choice']==k for e in events)
            for k in (1,2,'muon')))
    for left,right in [('TT2','Long'),('TT2','TT1'),('Gate','Shuffle')]:
        for mode in ('step','time'):
            def val(r):
                return r['loss'] if mode=='step' else r['timed'][3]
            d=[val(a)-val(b) for a,b in zip(arm(left),arm(right),strict=True)]
            z=[mean(d[i:i+2]) for i in range(0,len(d),2)]
            h=T5*stdev(z)/sqrt(6)
            add('capdiff',left+'-'+right,mode,*(f'{v:+.5f}' for v in
                (mean(z),mean(z)-h,mean(z)+h)),sum(x<0 for x in z))
    rows=load('matched_test')['records']
    a,b=arm('Gate'),arm('Shuffle')
    e=[e for r in a for e in r['events']]
    d=[x['loss']-y['loss'] for x,y in zip(a,b,strict=True)]
    z=[mean(d[i:i+2]) for i in range(0,len(d),2)]
    h=T5*stdev(z)/sqrt(6)
    add('matched','Gate-Shuffle','mixed',*(f'{v:+.5f}' for v in
        (mean(z),mean(z)-h,mean(z)+h)),sum(x<0 for x in z))
    add('mix','Mixed',max(r['peak'] for r in a),f"{mean(r['loss'] for r in a):.5f}",
        '--','--',*(sum(x['choice']==k for x in e) for k in (1,2,'muon')))
    return out


def sensitivity(load):
    chosen=load('rates_pilot')['chosen']
    rows=load('rates_test')['records']
    out=[]
    for source in ('Known','Fit'):
        for suffix in ('','Mom','Unit','RMS'):
            method=source+suffix
            line=[method]
            for mode in ('final','first'):
                subset=[r for r in rows if r['method']==method and
                        r['x']==chosen[r['task']][method][mode]]
                hits=[r['hit'] for r in subset if r['hit']]
                losses=[r['loss'] for r in subset if r['loss'] is not None]
                assert len(subset)==40
                line.extend([str(len(hits)),fmt(median(hits)) if hits else '--',
                             fmt(mean(losses)),str(len(subset)-len(losses))])
            out.append(line)
    return out


def interventions(load):
    rows=load('phase_test')['records']
    plan=load('phase_plan')['plan']
    out={'sensitivity':sensitivity(load)}
    def add(table,*args):
        out.setdefault(table,[]).append([str(x) for x in args])
    def arm(m):
        return [r for r in rows if r['method']==m]
    def groups(m):
        return [[r for r in arm(m) if (r['seed'],r['book'])==(s,b)]
                for s in plan['seeds'] for b in plan['books']]
    def endpoint(r):
        return r['losses']['160']
    def deadline(r,i):
        return r['losses'][str(r['cuts'][i])]
    def paired(left,right,score):
        z=[mean(map(score,a))-mean(map(score,b)) for a,b in
           zip(groups(left),groups(right),strict=True)]
        return [mean(z[i:i+2]) for i in range(0,len(z),2)]
    def interval(z):
        h=T5*stdev(z)/sqrt(6)
        return [f'{v:+.5f}' for v in (mean(z),mean(z)-h,mean(z)+h)]
    for m in plan['arms']+['Tail','Sort']:
        a=arm(m)
        z=paired('Gate',m,endpoint)
        add('controls',m,max(r['peak'] for r in a),f'{mean(map(endpoint,a)):.5f}',
            *interval(z),sum(x<0 for x in z))
        if m in ('Tail','Sort'):
            continue
        def duration(r):
            return r['wall'][-1]
        within=median(stdev(map(duration,g)) for g in groups(m))
        by_seed=[mean(duration(r) for r in a if r['seed']==s) for s in plan['seeds']]
        add('clocks',m,f"{1e3*median(r['first'][0] for r in a):.2f}",
            f"{1e3*median((duration(r)-r['first'][0])/159 for r in a):.2f}",
            *(f"{x:.3f}" for x in (median(map(duration,a)),within,stdev(by_seed),
                                   median(r['cpu'][-1] for r in a))),
            *(f"{mean(deadline(r,i) for r in a):.4f}" for i in range(3)))
    for i,b in enumerate(plan['budgets']):
        a=[r for r in rows if r['method'] in plan['arms']]
        z=paired('Gate','Time',lambda r:deadline(r,i))
        add('coverage',f'{b:.4f}',sum(r['cuts'][i]==0 for r in a),
            fmt(median(r['cuts'][i] for r in a)),sum(r['cuts'][i]==160 for r in a),
            *interval(z))
    for left,right in [('Gate','Replay'),('Paid','Time'),('TT2','TT1'),('Long','TT1')]:
        line=[left+'-'+right]
        for clock in ('wall','cpu'):
            z=paired(left,right,lambda r:r[clock][-1])
            line.extend(interval(z))
        add('overheads',*line)
    scale=load('scale_probe')['records']
    for m in ('Gate','Replay','TT1','TT2','Long','SOAP'):
        a=[r for r in scale if r['method']==m]
        med=lambda k,fn:f"{1e3*median(fn(r[k]) for r in a):.2f}"
        add('scale',m,max(r['peak'] for r in a),med('wall',sum),med('cpu',sum),
            med('cpu',lambda t:t[0]),med('cpu',lambda t:t[16]),
            med('cpu',lambda t:mean(t[1:16]+t[17:])))
    return out
