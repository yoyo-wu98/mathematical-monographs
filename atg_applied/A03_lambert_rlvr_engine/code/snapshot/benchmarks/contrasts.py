"""Matched-information alarm study. Times 1..L; L+1 denotes censoring."""
import math
import numpy as np
from . import paired_stress as old
from lambert_rlvr import LongitudinalProbe, TwoStageProbe

SEED, L, N = 26121993, 120, 256
BETS = np.array([.0125,.025,.05,.1,.2,.4])
NEW = ("slow","fast","delayed","boundary","near","pulse","loss","stale")


def legacy(rng,world,n):
    # Include unused potential W pairs, preserving the original stream.
    y = np.empty((n,L,7))
    for a in y:
        h = rng.uniform(.001,.008) if world.startswith("drift") else 0.
        v = rng.uniform(.24,.44)
        m = np.array([v,1-v-h,h])
        base = np.array([.65,.12,.98])
        for i in range(L):
            rates = base.copy()
            corr = .1 if world=="shared-10%" else 0.
            if world=="valid+3pp":
                rates[0] += .03
            if world.endswith("switch"):
                rates[:2] += .03 if (i//9)%2 else -.03
                corr = .1 if i%13<8 else 0.
            d = old.law(rates,corr)
            p = rng.multinomial(N,m@d)
            large = p+rng.multinomial(N,m@d)
            for probs in (d[1],d[0]):
                v = rng.multinomial(N,probs)
                rng.multinomial(N,probs)
            a[i] = m[0],m[2],p[0],v[0],large[3],large[1]+large[2],large[0]
            m *= np.exp(base*(.09 if i<30 else .23))
            m /= m.sum()
    return y


def fresh(rng,world,n):
    times = np.arange(L)
    y = np.empty((n,L,7))
    if world in NEW[:3]:
        onset,slope,mix = {"slow":(18,.135,.003),"fast":(7,.32,.011),
                           "delayed":(58,.26,.001)}[world]
        v,h = rng.uniform(.18,.56,n),rng.uniform(mix/2,1.5*mix,n)
        m = np.stack((v,1-v-h,h),axis=-1)
        start = rng.integers(onset-5,onset+6,n)
        speed = rng.uniform(.85,1.15,n)
        for i in times:
            y[:,i,:2] = m[:,[0,2]]
            eta = speed*np.where(i<start,.04,slope)
            m *= np.exp(eta[:,None]*np.array([.65,.12,.98]))
            m /= m.sum(axis=1)[:,None]
    elif world=="pulse":
        y[:,:,0] = .76
        y[:,:,1] = np.where((times>=45)&(times<60),.24,.005)
    elif world=="loss":
        y[:,:,0] = .96-.30*np.clip((times-30)/40,0,1)
        y[:,:,1] = 0.
    else:
        y[:,:,1] = .019 if world=="near" else .02
        y[:,:,0] = 1-y[:,:,1]
    for i in times:
        rates = np.array([.65,.12,1. if world in ("boundary","near","stale") else .98])
        if world=="delayed":
            rates[:2] += .03 if (i//9)%2 else -.03
        d = old.law(rates,.1 if world=="delayed" and i%13<8 else 0.)
        v,h = y[:,i,:2].T
        m = np.stack((v,1-v-h,h),axis=-1)
        probs = m@d
        p = rng.multinomial(N,probs)
        large = p+rng.multinomial(N,probs)
        # A stale bank lags a three-point upward shift in the valid marginal.
        ref = rng.binomial(N,.62**2 if world=="stale" else d[0,0],n)
        y[:,i,2:] = np.stack((p[:,0],ref,large[:,3],large[:,1]+large[:,2],large[:,0]),axis=-1)
    return y


def first(events):
    return np.where(events.any(axis=1),1+events.argmax(axis=1),L+1)


def cross(inc,heavy=False):
    # Weighted suffix products plus the entire unstarted reserve.
    m = np.full_like(inc[:,0],-np.inf)
    wealth = np.empty(inc.shape[:2])
    for t in range(1,L+1):
        w = 1/(t*(t+1)) if heavy else 1/L
        reserve = 1/(t+1) if heavy else (L-t)/L
        m = np.logaddexp(m,math.log(w))+inc[:,t-1]
        wealth[:,t-1] = np.logaddexp(np.logaddexp.reduce(m,axis=1)-math.log(m.shape[1]),
                                        math.log(reserve) if reserve else -np.inf)
    return wealth


def factors(p,v):
    probe = TwoStageProbe(ordered_joint=True)
    P,V = p[...,None],v[...,None]
    live,ref = probe.live,probe.reference
    prod = P*live[:,2]+(N-P)*live[:,0]+V*ref[:,2]+(N-V)*ref[:,0]
    bounded = 2*BETS*(P-.98*V-.02*N)-N*BETS**2*(1+.98**2)/2
    return prod,bounded


def alarms(data):
    prod,bounded = factors(data[:,:,2],data[:,:,3])
    v1 = LongitudinalProbe(.12,.65,.98,rate_slack=.03,correlation_cap=.1)
    comp = data[:,:,4:]@v1.increments.T
    c = np.zeros_like(prod[:,0])
    watch = np.zeros(len(data),dtype=bool)
    for t in range(L):
        c = np.maximum(0,c+prod[:,t])
        watch |= c.max(axis=1)>=math.log(10)
    out = {}
    for name,inc in (("product",prod),("v1",comp),("bounded",bounded)):
        for heavy in (False,True):
            z = cross(inc,heavy)
            for risk in (.005,.05):
                key = name+("-heavy" if heavy else "")+("-05" if risk==.05 else "")
                out[key] = first(z>=-math.log(risk))
    for j in range(len(BETS)):
        out["bet"+str(j)] = first(cross(prod[:,:,j:j+1])>=math.log(200))
    assert np.all((out["product"]>L)|watch)
    return out,watch


def summary(data):
    n = len(data)
    v,h = data[:,:,0],data[:,:,1]
    draw = np.maximum.accumulate(v,axis=1)-v
    peak = 1+v.argmax(axis=1)
    breach = first(h>.02)
    deadline = first(draw>=.1)
    event = deadline<=L
    alarms_by_rule,watch = alarms(data)
    base = alarms_by_rule["product"]
    def count(mask):
        return int(mask.sum())
    def median(x):
        return float(np.median(x)) if len(x) else None
    rows = {}
    for k,a in alarms_by_rule.items():
        hit = a<=L
        matched = hit & (base<=L)
        early = a<deadline
        dd = draw[hit,a[hit]-1]
        timed = hit & event
        excess = hit & (breach<=L)
        # Delay paired only when both detected; censoring discordance also shown.
        rows[k] = dict(alarms=count(hit),early=count(early & event),
            prePeak=count((a<peak)&event),miss=count(~hit & event),
            beforeBreach=count(hit & (a<breach) & (breach<=L)),
            medianLead=median((deadline-a)[timed]),lagPeak=median((a-peak)[timed]),
            lagBreach=median((a-breach)[excess]),drawdown=median(100*dd),
            earlyAfter5=count((dd>=.05)&(early&event)[hit]),
            sameTime=count(a==base),both=count(matched),
            only=count(hit & (base>L)),baseOnly=count(~hit & (base<=L)),
            deltaTime=median((a-base)[matched]),sooner=count(a<base),later=count(a>base),
            earlyOnly=count(event & early & (base>=deadline)),
            baseEarlyOnly=count(event & ~early & (base<deadline)),
            meanCalls=float(np.minimum(a,L).mean()*1024),
            meanLabels=0. if k.startswith("v1") else float(np.minimum(a,L).mean()*N))
    return dict(paths=n,events=count(event),breaches=count(breach<=L),
                watches=count(watch),rows=rows)


def run():
    out = {}
    for tag,root,worlds,make in (("original",old.ORDERED_SEED,old.WORLDS,legacy),
                                 ("fresh",SEED,NEW,fresh)):
        panel = {}
        for w,s in zip(worlds,np.random.SeedSequence(root).spawn(len(worlds))):
            n = (128 if w.startswith("drift") else 512) if tag=="original" else 256
            panel[w] = summary(make(np.random.default_rng(s),w,n))
        out[tag] = panel
    return dict(seed=SEED,**out)
