#!/usr/bin/env python3
"""R4: CPU mechanism probes, not implementations of the named language models."""
import os
for k in ("OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "1")
os.environ["CUDA_VISIBLE_DEVICES"]=""
if not __debug__:
    raise RuntimeError("assertions required")
import base64, zlib, hashlib, itertools, json, platform, sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
EV=ROOT/"evidence"
SEEDS=(17,41,83,109,127,151,179,197,223,251)
DEV=(701,702)
RATES=(.035,.070)
PROTOCOL=EV/"R3_PROTOCOL.md"
FROZEN="1662b787221cba8e079edd5eaa2bbe105a96784e57511d06dc2ff255dd71c11e"
ADDENDUM=EV/"R4_PROTOCOL.md"
R4_SHA="037c6849581be8b94f6ad95761f80c69d212939488258d8476e41ed18ee25645"
fresh_paired_seeds=tuple(range(3001,3011))
TREATMENTS=("base","shift_only_dp","common_nominal","concentrated_warm")
FIXED=np.array([35,70,35,70,70,70,70,70,70,35,35])/1000
LENS=(64,128,256,512)
HC,CH,KP=("Gated-SkewDelta-"+s for s in ("HC","CH","perp"))
G,DP2,DP3="GatedDeltaNet","DeltaProduct-2","DeltaProduct-3"
POS,SG,CA,CK="GLA","GLA-Signed","CayleyDeltaNet","CKDA"
TIE,UNIT,SHIFT,HY="Cayley-Tied","HC-unit","HC-shift","Hybrid-Block"
# Live transition coordinates per symbol, omitting optimizer padding.
WIDTH={POS:2,SG:2,CA:1,G:3,DP2:4,DP3:6,HC:3,CH:3,CK:4,UNIT:2,SHIFT:3}
I=np.eye(2)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def rng(*seq): return np.random.default_rng(np.random.SeedSequence(seq))
def tr(x): return x.swapaxes(-1,-2)
def outer(u,v): return u[..., :,None]*v[...,None,:]
def unit(x): return x/np.linalg.norm(x,axis=-1,keepdims=True)
def norms(x): return np.linalg.norm(x,axis=(-1,-2))
def native(x): return x.tolist() if hasattr(x,"tolist") else x
def dump(obj): return json.dumps(obj,default=native,allow_nan=False,separators=(",",":"))
def names(c): return list(WIDTH)+([TIE] if c==5 else [])
def rot(z):
    u=(1-z*z)/(1+z*z)
    v=2*z/(1+z*z)
    return np.stack([u,v,-v,u],-1).reshape(*z.shape,2,2)
def hh(t,b):
    k=np.stack([np.cos(t),np.sin(t)],-1)
    return I-b[...,None,None]*outer(k,k)
def maps(w,c,no_decay=False,center=False):
    # Shape (arms,2,6); analytic continuation for complex-step VJP.
    A=[]; meta={}
    for name,x in zip(names(c),w,strict=True):
        a=np.ones(2); b=[]; theta=[]
        if name in (POS,SG):
            val=np.cos(x[:,:2])
            U=I*(val if name==SG else val**2)[:,:,None]
        elif name in (CA,TIE):
            z=x[:,0] if name==CA else x[0,0]*np.array([1.,-1.])
            theta=2*np.arctan(z)
            U=rot(z)
        elif name in (DP2,DP3):
            b=1-np.cos(x[:,1:WIDTH[name]:2])
            U=I
            for j in range(b.shape[1]):
                U=U@hh(x[:,2*j],b[:,j])
        elif name==CK:
            b=1-np.cos(x[:,1])
            U=np.cos(x[:,2:4])[:,:,None]*hh(x[:,0],b)
        elif name==G:
            a=np.cos(.1*x[:,0])**2
            b=1-np.cos(x[:,1])
            U=hh(x[:,2]+[0,np.pi/2],b)
        else:
            if name!=UNIT: a=np.cos(.1*x[:,2])**2
            b=1+np.tanh(x[:,1]-2.5) if name==SHIFT else 1-np.cos(x[:,1])
            z=x[:,0]
            theta=2*np.arctan(z)
            C=rot(np.tan((theta-theta.mean())/2) if center else z)
            H=I-b[:,None,None]*outer(I,I)
            U=C@H if name==CH else H@C
        A.append(U if no_decay else a[:,None,None]*U)
        meta[name]=dict(alpha=a,beta=b,cayley_angle=theta)
    return np.stack(A),meta

def initial(c,seed,treatment="base"):
    """Shared iid rows before offsets. Never infer the treatment from seed IDs."""
    assert treatment in TREATMENTS and (c==6 or treatment=="base")
    r=rng(seed,c,0)
    x=r.normal(0,.19,(2,6)).clip(-.42,.42)
    w=np.tile(x,(len(names(c)),1,1))
    W=np.tile(r.normal(0,.2,(4,c)),(len(w),1,1))
    for n,v in zip(names(c),w):
        if n in (DP2,DP3):
            v[:,[1,3]]+=np.pi
            if c==6: v[1,3 if n==DP2 else 5]+=np.pi
        if n==CK:
            v[:,1]+=np.pi
            v[0 if c==6 else slice(None),2]+=np.pi
        if c==6 and n in (SG,G,HC,CH,UNIT): v[1,1]+=np.pi
        if treatment!="base":
            # Only r is changed. Relative spacing variance: 2v (B,S), v/16 (W).
            u,e=x[0,0],x[0,2]
            if n in (HC,CH,UNIT,CA): v[0,0]+=1.
            if n in (DP2,DP3):
                v[0,2]={"shift_only_dp":e+np.pi/4,
                        "common_nominal":u+np.arctan(1+u),
                        "concentrated_warm":u+np.pi/4+e*.25}[treatment]
            if n==CK:
                v[0,0]=np.arctan(1+u) if treatment=="common_nominal" else u+np.pi/4
    return w,W

def labels(X,c):
    if c==5: return np.cumsum(1-2*X,axis=0)%5
    b=np.cumsum(X,axis=0)%2
    return np.cumsum((1-X)*(1-2*b),axis=0)%3+3*b

def batch(r,c,T,B):
    X=r.integers(2,size=(T,B))
    return X,labels(X,c)

def states(A,X):
    H=np.empty((len(X)+1,len(A),X.shape[1],2,2))
    H[0]=I
    for t,x in enumerate(X):
        H[t+1]=H[t]@A[:,x]
    return H

def loss_grad(w,W,data):
    X,Y=data
    c=W.shape[-1]
    A=maps(w,c)[0]
    H=states(A,X)
    F=H[1:].reshape(*H[1:].shape[:-2],4)
    Z=F@W
    Z-=Z.max(-1,keepdims=True)
    e=np.exp(Z)
    den=e.sum(-1,keepdims=True)
    T=np.eye(c)[Y][:,None]
    ce=(np.log(den)-(T*Z).sum(-1,keepdims=True)).mean((0,2,3))
    delta=(e/den-T)/X.size
    dW=(tr(F)@delta).sum(0)
    dH=(delta@tr(W)).reshape(H[1:].shape)
    dA=np.zeros_like(A)
    adj=np.zeros_like(H[0])
    for t in reversed(range(len(X))):
        adj+=dH[t]
        m=tr(H[t])@adj
        for j in (0,1): dA[:,j]+=m[:,X[t]==j].sum(1)
        adj=adj@tr(A[:,X[t]])
    dw=np.zeros_like(w)
    for j in range(w.shape[-1]):
        v=w.astype(complex)
        v[...,j]+=1e-20j
        dw[...,j]=(dA*(maps(v,c)[0].imag/1e-20)).sum((-1,-2))
    if c==5:  # both generators depend on the same input coordinate
        dw[-1,0,0]+=dw[-1,1,0]
        dw[-1,1,0]=0
    return ce,dw,dW

def train(c,seed,rate,treatment="base",word_hash=None):
    w,W=initial(c,seed,treatment)
    r=rng(seed,c,4)
    data=batch(r,c,7,5)
    u,v=r.normal(size=w.shape),r.normal(size=W.shape)
    _,g,h=loss_grad(w,W,data)
    eps=1e-6
    fd=(loss_grad(w+eps*u,W+eps*v,data)[0]-loss_grad(w-eps*u,W-eps*v,data)[0])/(2*eps)
    err=abs(fd-(g*u).sum((1,2))-(h*v).sum((1,2)))
    assert err.max()<1e-7,err
    m,n=[[np.zeros_like(x) for x in (w,W)] for _ in range(2)]
    trace=[]
    r=rng(seed,c,1)
    for step in range(1,501):
        L=4<<((step-1)//100)
        batch_data=batch(r,c,L,32)
        if word_hash is not None: word_hash.update(batch_data[0].tobytes())
        loss,dw,dW=loss_grad(w,W,batch_data)
        norm=np.sqrt((dw**2).sum((1,2))+(dW**2).sum((1,2)))
        assert np.isfinite(loss+norm).all()
        if step%100==0: trace.append(loss)
        lr=rate[:,None,None]*(1 if step<=400 else 4/35)
        for j,(p,d) in enumerate(((w,dw),(W,dW))):
            d/=np.maximum(1,norm)[:,None,None]
            m[j]=.9*m[j]+.1*d
            n[j]=.999*n[j]+.001*d*d
            p-=lr*(m[j]/(1-.9**step))/(np.sqrt(n[j]/(1-.999**step))+1e-8)
    return w,W,trace,err

def validation(c,seed,w,W):
    X,Y=batch(rng(seed,c,2),c,64,512)
    Z=states(maps(w,c)[0],X)[-1].reshape(len(w),512,4)@W
    return (np.logaddexp.reduce(Z,axis=-1)-Z[:,np.arange(512),Y[-1]]).mean(1)

def tune(c,offset):
    trials=[]
    for lr,seed in itertools.product(RATES,DEV):
        seed+=offset
        w,W,trace,err=train(c,seed,np.full(len(names(c)),lr),TREATMENTS[-1] if offset else "base")
        trials.append(dict(lr=lr,seed=seed,ce=validation(c,seed,w,W),trace=trace,grad=err))
    score=np.stack([t["ce"] for t in trials]).reshape(2,len(DEV),-1).mean(1)
    return dict(arms=names(c),trials=trials,chosen=np.array(RATES)[score.argmin(0)])

def predict(A,W,X):
    P=np.broadcast_to(I,(len(A),X.shape[1],2,2))
    for x in X: P=P@A[:,x]
    return (P.reshape(len(A),len(x),4)@W).argmax(-1)

def cached(A,W,X):
    # Exact operator cache: first bit 0, remaining three bits address eight entries.
    table=np.stack([A[0]@A[i]@A[j]@A[k] for i,j,k in itertools.product(range(2),repeat=3)])
    P=np.broadcast_to(I,(X.shape[1],2,2)).copy()
    hits=0
    for a,b,c,d in X.reshape(-1,4,X.shape[1]):
        ok=a==0
        P[ok]=P[ok]@table[4*b[ok]+2*c[ok]+d[ok]]
        for x in (a,b,c,d): P[~ok]=P[~ok]@A[x[~ok]]
        hits+=int(ok.sum())
    return (P.reshape(len(a),4)@W).argmax(-1),hits

def evaluate(c,seed,w,W):
    X,Y=batch(rng(seed,c,3),c,512,512)
    A,meta=maps(w,c)
    ns=names(c)
    i=ns.index(HC)
    # Check independent permutation labels and analytic solutions on the test batch.
    R=rot(np.array(np.tan(np.pi/(5 if c==5 else 3))))
    F=np.diag([1.,-1.])
    sol=np.stack([R,R.T if c==5 else F])
    code=np.stack([np.linalg.matrix_power(R,t if c==5 else t%3)@(F if t>=3 and c==6 else I) for t in range(c)])
    assert np.array_equal(predict(sol[None],code.reshape(c,4).T[None],X)[0],Y[-1])
    res={}
    for j,name in enumerate(ns):
        B=A[j]
        eig=np.linalg.eigvals(B)
        defects=[B[0]@B[1]-I,*[np.linalg.matrix_power(a,5)-I for a in B]] if c==5 else [
            np.linalg.matrix_power(B[0],3)-I,B[1]@B[1]-I,B[1]@B[0]@B[1]@B[0]-I]
        res[name]=dict(gates=meta[name],eig_ri=np.stack((eig.real,eig.imag),-1),law_defect=norms(np.stack(defects)),
                       op=np.linalg.norm(B,ord=2,axis=(-1,-2)),A=B,W=W[j],w=w[j],
                       transition_params=1 if name==TIE else 2*WIDTH[name],readout_params=4*c)
    res[HY]={}
    P=np.broadcast_to(I,(len(ns),512,2,2))
    for t,x in enumerate(X,1):
        P=P@A[:,x]
        if t not in LENS: continue
        y=Y[t-1]
        z=P.reshape(len(ns),512,4)@W
        yh=z.argmax(-1)
        target=np.eye(c)[y]
        e=np.exp(z-z.max(-1,keepdims=True))
        D=((e/e.sum(-1,keepdims=True)-target)@tr(W)).reshape(P.shape)
        margin=(z*target).sum(-1)-np.where(target>0,-np.inf,z).max(-1)
        for j,name in enumerate(ns):
            r=dict(correct=int((yh[j]==y).sum()),accuracy=float((yh[j]==y).mean()))
            if t==512:
                r.update(pred=yh[j],margin=margin[j],state_F=norms(P[j]),direct_CE=D[j],initial_CE=D[j]@tr(P[j]),
                         peak_gain=float(np.linalg.norm(P[j],ord=2,axis=(-1,-2)).max()))
            res[name][str(t)]=r
        ph,hits=cached(A[i],W[i],X[:t])
        res[HY][str(t)]=dict(correct=int((ph==y).sum()),accuracy=float((ph==y).mean()),hits=hits,
                            disagreements=int((ph!=yh[i]).sum()))
    no=predict(maps(w,c,no_decay=True)[0],W,X)
    if c==5: centered=predict(maps(w,c,center=True)[0],W,X)
    else:
        twin=X.copy()
        twin[-2:]=np.array([0,1])[:,None]
        alt=twin.copy()
        alt[-2:]=twin[-2:][::-1]
        y1,y2=labels(twin,c)[-1],labels(alt,c)[-1]
        assert np.all(y1!=y2)
        both=((predict(A,W,twin)==y1)&(predict(A,W,alt)==y2)).sum(1)
    for j,name in enumerate(ns):
        r=res[name]["512"]
        r["alpha_one"]=int((no[j]==y).sum())
        if c==6:
            r.update(a_correct=int((yh[j]%3==y%3).sum()),b_correct=int((yh[j]//3==y//3).sum()),twin_both=int(both[j]))
        elif name in (HC,CH,SHIFT,UNIT):
            r.update(centered=int((centered[j]==y).sum()),drift=float(256*sum(meta[name]["cayley_angle"])))
    return dict(test_sha256=hashlib.sha256(X.tobytes()).hexdigest(),labels=y,results=res)

def groups():
    rows=[]; tuning={}
    for group,c in [("Z5",5),("S3",6),("S3-warm",6)]:
        offset=1000 if group=="S3-warm" else 0
        tuning[group]=v=tune(c,offset)
        print(group,v["arms"],v["chosen"],flush=True)
        for seed in SEEDS:
            seed+=offset
            w,W,trace,err=train(c,seed,v["chosen"],TREATMENTS[-1] if offset else "base")
            row=dict(group=group,seed=seed,pre_update_trace=trace,grad_abs_error=err,**evaluate(c,seed,w,W))
            rows.append(row)
            print(group,seed,[x["512"]["correct"] for x in row["results"].values()],flush=True)
    return tuning,rows


def diagnostics(seed,treatment):
    w,W=initial(6,seed,treatment)
    A=maps(w,6)[0]
    U,sv,Vh=np.linalg.svd(A)
    Q=U@Vh
    assert np.min(sv)>0 and np.all(np.linalg.det(A[:,0])>0)
    return dict(initial_w=w,readout_sha256=hashlib.sha256(W.tobytes()).hexdigest(),
        second_sha256=hashlib.sha256(w[:,1].tobytes()).hexdigest(),
        determinant=np.linalg.det(A),singular=sv,
        polar_angle=np.arctan2(Q[...,0,1],Q[...,0,0]))

def stress(w,W):
    # All powers and every possible placement of one s in a length-512 word.
    R,F=maps(w,6)[0].transpose(1,0,2,3)
    powers=[np.broadcast_to(I,R.shape)]
    for _ in range(512): powers.append(powers[-1]@R)
    P=np.stack(powers,axis=1)
    j=np.arange(512)
    def count(A,y):
        return (((A.reshape(len(R),512,4)@W).argmax(-1))==y).sum(1)
    return dict(all_r=count(P[:,1:],(j+1)%3),
                one_s=count(P[:,:512]@F[:,None]@P[:,511::-1],(2*j-511)%3+3))

def paired_deltas(rows):
    # Fit is the sampling unit. Columns follow the fixed arm order.
    def outcomes(t):
        fits=[r for r in rows if r["treatment"]==t]
        assert [r["seed"] for r in fits]==list(fresh_paired_seeds)
        return np.array([[r["results"][n]["512"]["correct"] for n in names(6)] for r in fits])
    result={}
    for a,b in itertools.combinations(TREATMENTS,2):
        d=outcomes(b)-outcomes(a)
        result[b+"-minus-"+a]=dict(per_fit=d,quartiles=np.percentile(d,[25,50,75],axis=0),
                                    mean=d.mean(0),se=d.std(0,ddof=1)/np.sqrt(len(d)))
    return result

def paired(rate):
    assert np.array_equal(rate,FIXED)
    rows=[]
    for seed in fresh_paired_seeds:
        bindings=set()
        for t in TREATMENTS:
            h=hashlib.sha256()
            w,W,trace,err=train(6,seed,rate,t,h)
            diag=diagnostics(seed,t)
            row=dict(treatment=t,seed=seed,pre_update_trace=trace,grad_abs_error=err,
                     train_sha256=h.hexdigest(),initial=diag,stress=stress(w,W),
                     **evaluate(6,seed,w,W))
            bindings.add((row["train_sha256"],row["test_sha256"],diag["readout_sha256"],diag["second_sha256"]))
            rows.append(row)
            print("paired",seed,t,[row["results"][n]["512"]["correct"] for n in names(6)],flush=True)
        assert len(bindings)==1
    return dict(fresh_paired_seeds=fresh_paired_seeds,treatments=TREATMENTS,arms=names(6),
                rates=rate,rows=rows,deltas=paired_deltas(rows))

D,V=16,8
STATIC=("frame","sphere")
ARMS=(POS,SG,G,CA,DP2,DP3,HC,CH,KP,CK)
STREAM,ORACLE="Hybrid-Stream","Oracle-Refit"
def plane(k):
    a,b,c,d=np.moveaxis(k.reshape(*k.shape[:-1],-1,4),-1,0)
    def join(*x): return np.stack(x,axis=-1).reshape(k.shape)
    return join(-b,a,-d,c),join(-c,d,a,-b)

def cells():
    return list(itertools.product(STATIC,(8,16,24,32),(0,2)))+[("control",16,2),("joint",16,2),("token",24,0)]

def episodes(task,M,stale,seed,test,with_ids=False):
    B=64 if test else 32
    coord=task in ("joint","control")
    r=rng(203,seed,["frame","sphere","control","token"].index("control" if coord else task),M,stale,int(test))
    K=unit(r.normal(size=(B,M,D)))
    if task=="frame":
        n=min(M,D)
        K[:,:n]=tr(np.linalg.qr(tr(K[:,:n]))[0])
    if coord: K[:]=np.eye(D)
    order=np.concatenate([r.random((B,M)).argsort(1) for _ in range(1+stale)],1)
    row=np.arange(B)
    X=K[row[:,None],order]
    y=unit(r.normal(size=(B,X.shape[1],V)))
    if task=="token":
        # Distinct key tokens and a disjoint eight-symbol output alphabet.
        # Centered simplex coding makes the independent value Gram identity apply.
        y=np.eye(V)[r.integers(V,size=(B,M))]
        y=unit(y-1/V)
    p,q=plane(X)
    if coord:
        j=(order//2+r.integers(1,D//2,size=order.shape))%(D//2)
        sign=r.choice([-1.,1.],size=order.shape)
        p=np.eye(D)[2*j]
        q=np.eye(D)[2*j+1]*sign[...,None]
    # Independent slot simulator, also run as a finite direct-mapped cache.
    def slots(m):
        Z=np.zeros((B,m,V))
        for t,key in enumerate(order.T):
            if task=="joint":
                i=2*j[:,t]
                use=i<m
                b=row[use]; a=i[use]; sg=sign[use,t,None]
                Z[b,a],Z[b,a+1]=-sg*Z[b,a+1],sg*Z[b,a]
            use=key<m
            Z[row[use],key[use]]=y[use,t]
        return Z
    target=slots(M)
    m=M-D if M>D else M//2
    hit=slots(m)
    assert np.array_equal(hit,target[:,:m])
    if task!="joint":
        assert np.array_equal(target,y[row[:,None],order[:,-M:].argsort(1)+stale*M])
    if with_ids: return (X,y,p,q,K),target,hit,order
    return (X,y,p,q,K),target,hit

def grid(name):
    # Every family gets 24 fits. Unavailable coordinates are not dummy trials.
    if name==CA:
        return list(itertools.product((1.,.99,.975,.95),(0.,),(0.,.125,-.125,.5,1.,-1.)))
    if name in (G,POS,SG):
        return list(itertools.product((1.,.99),np.linspace(.1,1,12) if name!=SG else
                     (.1,.2,.3,.4,.5,.6,.7,.8,1.,1.25,1.5,2.),(0.,)))
    if name==CK:
        return list(itertools.product((1.,.99),(.25,.5,.75,1.),(0.,.5,2.)))
    return list(itertools.product((1.,.99),(.25,.5,.75,1.),(0.,-1.,1.)))

def reads(data,name,settings,flip=False):
    X,y,P,Q,K=data
    a,b,g=np.array(settings).T[:,:,None,None,None]
    # S[setting,episode,value,key]; untied unit writes for every family.
    S=np.zeros((len(settings),len(X),y.shape[-1],D))
    def project(S,k,t):
        return S-t*(S@k[...,None])*k[...,None,:]
    for t in range(X.shape[1]):
        k,p,q=X[:,t],P[:,t],Q[:,t]
        S*=a
        if name in (POS,SG,CK):
            z=k[:,None,:]**2
            S*=1-(g if name==CK else b)*z/z.max(-1,keepdims=True)
            if name==CK: S=project(S,k,b)
        elif name==G: S=project(S,k,b)
        elif name in (DP2,DP3):
            # Complement reflection(s), then a key delta. Zero disables auxiliary factors.
            n=(p+g[...,0]*q)/np.sqrt(1+g[...,0]**2)
            on=2.*(g!=0)
            if name==DP3: S=project(S,p,on)
            S=project(S,n,on)
            S=project(S,k,b)
        else:
            if name in (CH,HC): p,q=k,p
            first=(name!=CH)^flip
            if first: S=project(S,k,b)
            u,v=S@p[...,None],S@q[...,None]
            S+=2*g/(1+g*g)*((u-g*v)*q[:,None,:]-(v+g*u)*p[:,None,:])
            if not first: S=project(S,k,b)
        S+=outer(y[:,t],k)
    return tr(S@tr(K))

def offline(K,Y,m):
    U=K[:,m:]
    if not U.shape[1]: return np.empty_like(Y[:,m:])
    return U@(np.linalg.pinv(U)@Y[:,m:])

def loss(pred,Y): return ((pred-Y)**2).sum(-1)
def gain(P,Y):
    num=(P*Y).sum((-1,-2,-3))
    den=(P*P).sum((-1,-2,-3))
    return np.divide(num,den,out=np.zeros_like(num),where=den>0)
def metrics(pred,Y,token):
    e=loss(pred,Y)
    out=dict(mse=e.mean(),episodes=e.mean(1))
    if token: out.update(token_correct=int((pred.argmax(-1)==Y.argmax(-1)).sum()))
    return out

def log_training(data,Y):
    # Explicit lossless record, C-order float64: X, values, p, q, K, target.
    return [dict(shape=a.shape,bytes_zlib_b64=base64.b64encode(
        zlib.compress(a.astype("<f8",copy=False).tobytes(),1)).decode("ascii")) for a in (*data,Y)]

SHARED,SKIP,RETUNE="Skip-Shared","Skip-Stream","Skip-Stream-Retuned"
PREFIX,SUFFIX="Unit-Prefix","Unit-Suffix"

def masked(data,ids,suffix=False):
    # Vectorized compaction represents the identity transition and no injection
    # on hits. The state sees misses in arrival order. Cache only the hit IDs.
    X,y,p,q,K=data
    B,T=ids.shape
    assert K.shape[1:]==(24,16) and np.array_equal(X,K[np.arange(B)[:,None],ids])
    hit=ids>=16 if suffix else ids<8
    cache=np.zeros((B,8,y.shape[-1]))
    for t in range(T):
        rows=np.flatnonzero(hit[:,t])
        cache[rows,ids[rows,t]-(16 if suffix else 0)]=y[rows,t]
    def keep(a): return a[~hit].reshape(B,-1,a.shape[-1])
    return (keep(X),keep(y),keep(p),keep(q),K),cache

def conditional(test,ids,settings):
    # Rows of an impulse read are source innovations, columns are query IDs.
    X,y,p,q,K=test
    impulse=(X,np.eye(24)[ids],p,q,K)
    compact,_=masked(impulse,ids)
    out={}
    for name,(par,g) in settings.items():
        path=impulse if name==STREAM else compact
        A=reads(path,KP,[par])[0][:,8:]
        out[name]=((g*A-np.eye(24)[None,8:])**2).sum((1,2))/24
    U=compact[0]
    G=U@tr(U)
    # Last-to-first QR; P_i projects onto span of Gram rows i,...,n.
    assert np.min(np.linalg.svd(G,compute_uv=False))>1e-14
    Q=np.linalg.qr(G[:,:,::-1])[0][:,:,::-1]
    out["suffix_floor"]=(np.tril(Q,-1)**2).sum((1,2))/24
    return out

def skip_controls(train,Y,train_ids,test,Z,test_ids,res,task,stale):
    assert Y.shape==(32,24,8) and Z.shape==(64,24,8)
    sub,_=masked(train,train_ids)
    path,cache=masked(test,test_ids)
    assert np.array_equal(cache,Z[:,:8])
    grid24=grid(KP)
    P=reads(sub,KP,grid24)[:,:,8:]
    gains=gain(P,Y[:,8:])
    scores=loss(P*gains[:,None,None,None],Y[:,8:]).mean((1,2))
    j=grid24.index(res[KP]["params"])
    best=int(scores.argmin())
    g=res[STREAM]["miss_gain"]
    settings={STREAM:(grid24[j],g), SHARED:(grid24[j],g),
              SKIP:(grid24[j],gains[j]),RETUNE:(grid24[best],gains[best])}
    result={}
    for name,(par,scale) in settings.items():
        if name==STREAM: continue
        pred=scale*reads(path,KP,[par])[0][:,8:]
        result[name]=dict(params=par,gain=scale,**metrics(np.concatenate([cache,pred],1),Z,task=="token"))
    if task=="frame":
        for name,tail in [(PREFIX,False),(SUFFIX,True)]:
            X,H=masked(test,test_ids,tail)
            pred=reads(X,KP,[(1.,1.,0.)])[0]
            pred[:,slice(16,None) if tail else slice(0,8)]=H
            result[name]=metrics(pred,Z,False)
        assert result[SUFFIX]["mse"]<1e-26
    return dict(results=result,train_grid=scores,train_gains=gains,
                conditional=conditional(test,test_ids,settings) if stale==0 else {})

def recall(task,M,stale,seed):
    train,Y,_,ti=episodes(task,M,stale,seed,False,True)
    test,Z,hit,zi=episodes(task,M,stale,seed,True,True)
    K=test[-1]; m=hit.shape[1]; token=task=="token"
    res={}
    for name in ARMS:
        candidates=grid(name)
        assert len(candidates)==len(set(candidates))==24
        P=reads(train,name,candidates)
        gains=gain(P,Y)
        scores=loss(P*gains[:,None,None,None],Y).mean((1,2))
        best=int(np.argmin(scores))
        pred=reads(test,name,[candidates[best]])[0]
        res[name]=dict(params=candidates[best],train_grid=scores,train_gains=gains,gain=gains[best],
             raw_mse=loss(pred,Z).mean(),**metrics(gains[best]*pred,Z,token))
        if name==KP:
            fallback=pred
            ftrain=P[best]
    curve=[]
    for h in range(0,M+1,2 if task=="joint" else 1):
        # Prefix of slot IDs is fixed before streaming, with no miss-aware state retraining.
        g=float(gain(ftrain[:,h:],Y[:,h:])) if h<M else 0.
        pred=g*fallback[:,h:]
        ref=offline(K,Z,h)
        gap=loss(pred,ref).sum()/(M*len(Z))
        causal=loss(pred,Z[:,h:]).sum()/(M*len(Z))
        oracle=loss(ref,Z[:,h:]).sum()/(M*len(Z))
        assert abs(causal-oracle-gap)<1e-9
        point=dict(m=h,gain_miss=g,stream=causal,offline=oracle,excess=gap,
                   frozen=loss(res[KP]["gain"]*fallback[:,h:],Z[:,h:]).sum()/(M*len(Z)))
        if token:
            point["accuracy"]=(h+(pred.argmax(-1)==Z[:,h:].argmax(-1)).sum()/len(Z))/M
        curve.append(point)
        if h==m:
            for label,miss in [(STREAM,pred),(ORACLE,ref)]:
                full=np.concatenate([hit,miss],axis=1)
                assert np.array_equal(full[:,:h],Z[:,:h])
                res[label]=metrics(full,Z,token)
            res[STREAM].update(hit_error=0.,miss_gain=g)
    assert abs(curve[0]["stream"]-res[KP]["mse"])<1e-10 and curve[-1]["stream"]==0.
    extra={}
    if M==24 and task in (*STATIC,"token"):
        extra["known_mask"]=skip_controls(train,Y,ti,test,Z,zi,res,task,stale)
    return dict(task=task,M=M,stale=stale,seed=seed,m=m,**extra,training=log_training(train,Y),results=res,curve=curve,
                test_sha256=hashlib.sha256(b"".join(x.tobytes() for x in test)).hexdigest())

def intervention():
    # R1 seed-17 frame M=16; independent transfer check using exact write coefficients.
    r=rng(17,16,1,0)
    def frame(B):
        K=tr(np.linalg.qr(tr(unit(r.normal(size=(B,D,D)))))[0])
        order=r.random((B,D)).argsort(1)
        X=K[np.arange(B)[:,None],order]
        y=unit(r.normal(size=(B,D,V)))
        return (X,y,*plane(X),K),y[np.arange(B)[:,None],order.argsort(1)],np.eye(D)[order]
    train,Y,_=frame(128)
    test,Z,target=frame(256)
    rows=[]
    for keyfix,reverse,g in itertools.product((False,True),(False,True),(0.,-.25,.25)):
        n=KP if keyfix else HC
        par=[(1.,1.,g)]
        fit=float(gain(reads(train,n,par,reverse)[0],Y))
        pred=reads(test,n,par,reverse)[0]
        X,y,p,q,K=test
        coef=tr(reads((X,np.broadcast_to(np.eye(D),X.shape),p,q,K),n,par,reverse)[0])
        assert np.max(abs(tr(coef)@y-pred))<1e-12
        k=X[:,-1]
        u,v=(p[:,-1],q[:,-1]) if keyfix else (k,p[:,-1])
        J=outer(u,v)-outer(v,u)
        C=np.eye(D)+2*g/(1+g*g)*(J+g*(J@J))
        H=np.eye(D)-outer(k,k)
        A=C@H if reverse else H@C
        prev=X[:,-2,None,:]
        rows.append(dict(plane="perp" if keyfix else "kp",order="CH" if reverse else "HC",
          gamma=g,old_leak=norms(k[:,None,:]@A).mean(),read_leak=norms(A@k[:,:,None]).mean(),
          previous_row_damage=(norms(prev@A-prev)**2).mean(),
          transfer_mse=loss(coef,target).mean(),gain=fit,mse=loss(fit*pred,Z).mean()))
    return rows

def switches():
    U=np.array([[.9,1.],[0,.9]])
    H=np.diag([1.,0.])
    C=rot(np.array(.5))
    J=np.diag([-1.,1.])
    N=hh(np.array(np.arctan(.5)),np.array(2.))
    pairs={"AsymRank1":(U,U.T),POS:(.95*I,)*2,SG:(.95*J,)*2,CA:(C,C.T),G:(.95*H,)*2,
           HC:(.95*H@C,.95*H@C.T),CH:(.95*C@H,.95*C.T@H),DP2:(J@N,N@J),
           DP3:(H@J@N,H@N@J),KP:tuple(.95*np.pad(V,((0,1),(0,1))) for V in (C,C.T))}
    table={}
    for name,pair in pairs.items():
        rows=[]
        for t in (2,16,64,128,256,512):
            prod,dual=np.eye(len(pair[0])),np.eye(len(pair[0]))
            for j in range(t):
                prod=prod@pair[j%2]
                dual=dual@pair[(t-1-j)%2].T
            f,b=np.linalg.norm(prod,2),np.linalg.norm(dual,2)
            assert abs(f-b)<1e-12*max(f,b,1e-150)
            rows.append(dict(T=t,forward=f,adjoint=b))
        table[name]=rows
    return table

def main():
    np.seterr(over="raise",invalid="raise",divide="raise")
    assert sha(PROTOCOL)==FROZEN and sha(ADDENDUM)==R4_SHA
    print("frozen",FROZEN,flush=True)
    tuning,rows=groups()
    out=dict(addendum_sha256=R4_SHA,script_sha256=sha(Path(__file__)),protocol_sha256=sha(PROTOCOL),
             python=platform.python_version(),numpy=np.__version__,cpu=platform.machine(),
             seeds=SEEDS,tuning=tuning,groups=rows,paired=paired(tuning["S3"]["chosen"]),switching=switches(),intervention=intervention(),
             grids={n:grid(n) for n in ARMS},recall=[])
    for cell in cells():
        block=[recall(*cell,s) for s in SEEDS]
        out["recall"].extend(block)
        print(cell,[round(float(np.mean([z["results"][n]["mse"] for z in block])),5)
                    for n in (*ARMS,STREAM,ORACLE)],flush=True)
    dest=EV/"ssm_bench_results.json"
    dest.write_text("{\n"+dump(out)[1:]+"\n")
    assert len(json.loads(dest.read_bytes())["recall"])==len(SEEDS)*len(cells())
    print(dest,dest.stat().st_size,sha(dest))
if __name__=="__main__": main()

