"""Independent standard-library reconstruction of the intervention designs."""
import random
import math
from statistics import median
from itertools import product


def decision(event,limit,need):
    """Check a logged screen in its claimed direction, or a bracketed point."""
    lo,hi = event['bounds']
    high,screen = event['above'],event['screen']
    need(type(high) is bool and type(screen) is bool and
         0 <= lo <= hi < math.inf and hi > 0,'invalid decision interval')
    if screen:
        need(lo > limit+1e-7 if high else hi < limit-1e-7,'indecisive screen')
    else:
        point = event['ratios'][0]
        need(0 < point < math.inf and lo*(1-1e-9) <= point <= hi*(1+1e-9)
             and high == (point > limit),'invalid decision point')
    return high


def peak(row,width):
    # Hidden optimizer plus auxiliary moment/step tensors. Liveness at refresh.
    ref={'SOAP':258064,'Shampoo':225296,'Polar':61456,'AdamRMS':94224,'AdamW':94228}
    if not row['events']:
        return ref[row['method']]
    def cache(e):
        if e['choice']=='muon':
            return 0
        if e['choice']==1:
            return 8*(64**2+128**2+1)
        return (16 if e['skew'] else 8)*(64**2+128**2)+8*64*128
    return 3584*8+4*4+4*64*128*(width+1)+max(map(cache,row['events']))


def rates(load,digest,need):
    pilot=load('rates_pilot')
    test=load('rates_test')
    need(digest('rates_pilot')==test['pilot_sha'],'rate link')
    tasks={'parity16':256,'skew':4,'circulant':100,'bilinear':48}
    def key(r):
        return (r['task'],r['method'],r['x'],r['seed'])
    rows={key(r):r for r in pilot['records']}
    expected=set()
    def validate(r):
        failed=r['failed']
        need((failed is None and 0<=r['loss']<=1e20) or
             (r['loss'] is None and 1<=failed<=100),'rate failure')
        if r['hit'] is not None:
            need(1<=r['hit']<(failed or 101),'first passage')
        if failed is None and r['loss']<=1e-6:
            need(r['hit'] is not None,'missing hit')
        d=math.sqrt(tasks[r['task']]) if r['method'].endswith(('RMS','Unit')) else 1
        need(r['lr']==r['x']/d,'step units')
    need(len(rows)==len(pilot['records'])==640,'rate pilots')
    for r in list(rows.values())+test['records']:
        validate(r)
    for task,src,suffix in product(tasks,('Known','Fit'),('','Mom','Unit','RMS')):
        arm=src+suffix
        grid=(.002,.005,.01,.015,.02,.04,.08,.2,.5,1.) if suffix in ('Unit','RMS') else (
              .0001,.001,.003,.01,.02,.05,.1,.3,.5,1.)
        def loss(x):
            a=[rows[task,arm,x,s]['loss'] for s in (211,223)]
            return sum(1e100 if y is None else y for y in a)
        def first(x):
            return sum(rows[task,arm,x,s]['hit'] or 101 for s in (211,223))
        picks=dict(first=min(grid,key=first),final=min(grid,key=loss))
        need(picks==pilot['chosen'][task][arm],'rate selection')
        expected.update((task,arm,x,s) for x in picks.values() for s in range(411,421))
    need(len(test['records'])==len(expected) and {key(r) for r in test['records']}==expected,
         'rate test grid')
    for r in test['records']:
        if r['task']!='circulant' and r['method'].startswith('Known'):
            if r['x']==1:
                need(r['hit']==1,'known first hit')
            elif r['method']=='KnownRMS':
                need(r['hit']==round(1/r['x']),'normalized first hit')


def check(load,digest,need):
    rates(load,digest,need)
    pilot=load('phase_plan')
    plan=pilot['plan']
    test=load('phase_test')
    need(plan['source']==digest('matched_pilot') and
         test['plan_sha']==digest('phase_plan'),'phase plan link')
    source=load('matched_pilot')
    books=[1342,1661]
    seeds=list(range(901,907))
    arms='Gate Time Paid Polar TT1 TT2 Long SOAP Replay'.split()
    actions=['muon',1,2]
    need(plan['arms']==arms and plan['books']==books and plan['seeds']==seeds and
         plan['reps']==3 and plan['draws']==4 and plan['lr']==.003 and plan['cap']==622592
         and all(plan[k]==source[k] for k in ('threshold','limit')),'fixed protocol')
    def path(r):
        return [e['choice'] for e in r['events']]
    def trace(r,pilot=False):
        events=r['events']
        m=r['method']
        need([e['step'] for e in events]==([] if m=='SOAP' else list(range(1,161,16))),
             'phase refresh')
        need(r['peak']==peak(r,12 if m=='Long' else 5)<=622592 and r['rss']>r['peak'],
             'phase peak')
        for e in events:
            need(e['choice'] in actions,'action')
            if m in ('Gate','Paid'):
                limit=plan['limit']
                high=decision(e,limit,need)
                if m=='Gate':
                    need(e['choice']==('muon' if high else 2 if e['ratio']>=plan['threshold']
                                       else 1),'mixed choice')
            else:
                need('ratio' not in e and 'above' not in e,'diagnostic bypass')
        if m in ('Polar','TT1','TT2','Long'):
            need(path(r)==[dict(Polar='muon',TT1=1,TT2=2,Long=1)[m]]*10,'constant')
        for i,k in enumerate(('wall','cpu')):
            times=r[k]
            need(len(times)==41 and 0<r['first'][i]<times[1] and times[0]==0
                 and all(a<b<math.inf for a,b in zip(times,times[1:])),'clock series')
        cuts=[] if pilot else [4*max(i for i,t in enumerate(r['wall']) if t<=b)
                              for b in plan['budgets']]
        need(cuts==r['cuts'] and set(r['losses'])==set(map(str,cuts+[160])) and
             all(0<x<math.inf for x in r['losses'].values()),'phase deadline')
    pil=pilot['records']
    need([(r['book'],r['seed'],r['method']) for r in pil]==list(product(
        books,(891,892),('Gate','SOAP','Long','TT2','TT1','Polar'))),'phase pilots')
    need(pilot['cold']['seed']==887 and pilot['cold']['method']=='Gate','cold stream')
    for r in pil+[pilot['cold']]:
        trace(r,True)
    paths=[path(r) for r in pil if r['method']=='Gate']
    frozen=[max(actions,key=col.count) for col in zip(*paths)]
    need(plan['schedule']==frozen and plan['budgets']==[
        q*median(r['wall'][-1] for r in pil) for q in (.4,.7,1.)],'pilot freeze')
    rows=test['records']
    streams=list(product(seeds,books))
    expected=[]
    for rep in range(3):
        blocks=streams.copy()
        random.Random(1700+rep).shuffle(blocks)
        for s,b in blocks:
            order=arms.copy()
            random.Random(b+10000*s+rep).shuffle(order)
            expected.extend((s,b,m,rep) for m in order)
    for s,b in streams:
        expected.extend((s,b,'Tail',i) for i in range(4))
        expected.append((s,b,'Sort',0))
    keys=[(r['seed'],r['book'],r['method'],r['rep']) for r in rows]
    need(keys==expected,'randomized block order')
    index=dict(zip(keys,rows))
    for r in rows:
        trace(r)
        s,b,m,i=r['seed'],r['book'],r['method'],r['rep']
        if m in arms:
            need(0<=r['load']<=100,'host sample')
            base=index[s,b,m,0]
            need(base['events']==r['events'] and
                 base['losses']['160']==r['losses']['160'],'repeat trajectory')
        seq=path(index[s,b,'Gate',0])
        if m in ('Time','Paid','Replay'):
            ref='Gate' if m=='Replay' else 'Time'
            need(path(r)==(seq if m=='Replay' else frozen) and
                 r['losses']['160']==index[s,b,ref,0]['losses']['160'],'paired replay')
        if m=='Tail':
            rng=random.Random(100000*b+10*s+i)
            mid,end=seq[2:6],seq[6:]
            rng.shuffle(mid)
            rng.shuffle(end)
            need(path(r)==seq[:2]+mid+end,'phase permutation')
        if m=='Sort':
            need(path(r)==sorted(seq,key=actions.index),'chronological control')
    scale=load('scale_probe')
    need(scale['plan_sha']==digest('phase_plan'),'scale plan')
    order=[]
    for rep in range(5):
        names=['Gate','Replay','TT1','TT2','Long','SOAP']
        random.Random(1000+rep).shuffle(names)
        order.extend((rep,m) for m in names)
    need([(r['rep'],r['method']) for r in scale['records']]==order,'scale blocks')
    for r in scale['records']+[scale['cold']]:
        need(all(len(r[k])==32 and all(0<t<math.inf for t in r[k]) for k in ('cpu','wall')),
             'layer clocks')
        need(0<r['peak']<r['rss'],'scale state')
        if r['method'] in ('Gate','Replay'):
            need(r['choices']==scale['cold']['choices'] and len(r['choices'])==2 and
                 r['result']==scale['cold']['result'],'same applied path')
        need(len({a['result'] for a in scale['records'] if a['method']==r['method']})==1,
             'scale repeat')
