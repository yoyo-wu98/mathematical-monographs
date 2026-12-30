#!/usr/bin/env python3
"""Exact finite/symbolic certificates and independent float64 checks. Not a proof assistant."""
import os
for k in ("OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "1")
os.environ["CUDA_VISIBLE_DEVICES"]=""
import base64, zlib, copy, hashlib, itertools as it, json, math, sys
from pathlib import Path
import numpy as np
import sympy as s

if not __debug__: raise RuntimeError("Run without -O: assertions are part of the certificate.")
root=Path(__file__).resolve().parents[1]
tol=1e-12
rng=np.random.default_rng(5701)
report=dict(scope="symbolic identities, exhaustive finite instances and float64 witnesses; not a formal proof of universal statements",
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            python=sys.version,numpy=np.__version__,sympy=s.__version__,tol=tol,seed=5701)
exact={}
errors={}
def check(tag,r):
    v=float(np.max(np.abs(r)))
    assert math.isfinite(v) and v<=tol,(tag,v)
    errors[tag]=max(errors.get(tag,0.),v)

def zero(X):
    assert all(s.simplify(s.powsimp(e))==0 for e in X),X

def algebra():
    a,b,h,g,z,x,y,q=s.symbols("a b h g z x y q",real=True)
    I=s.eye(2)
    N=s.Matrix([[0,1],[0,0]])
    U=a*I+h*N
    n=s.Symbol("n",integer=True,positive=True)
    assert N**2==s.zeros(2)
    zero((a**n*I+n*h*a**(n-1)*N)*U-(a**(n+1)*I+(n+1)*h*a**n*N))
    zero((z*I-U)*(I/(z-a)+h*N/(z-a)**2)-I)
    # Interior Kreiss maximizer: stationary equation, positive square root and value.
    t=(1-1/q**2)/2
    assert s.cancel(q**2*(1-t)**2-1-q**2*t**2)==0
    assert s.cancel((1-t)*(q*(1-t)+q*t)-(q+1/q)/2)==0
    A=U.subs({a:s.Rational(9,10),h:1})
    lam=(131+10*s.sqrt(106))/100
    assert (A-s.eye(2)*s.Rational(9,10))**2==s.zeros(2)
    assert s.simplify((A*A.T-lam*I).det())==0 and lam>1
    assert lam>(A*A.T).trace()/2
    exact["shear"]={"rho":"9/10","K":"13/5","JSR_squared":str(lam),"JSR":float(s.sqrt(lam))}
    J=N-N.T
    C=(I+g*J)*(I-g*J).inv()
    H=s.diag(1-b,1)
    B=a*H*C
    zero(C.T*C-I)
    zero(B*B.T-a*a*s.diag((1-b)**2,1))
    assert s.cancel((I+C).det()-4/(1+g*g))==0
    k=s.Matrix([1,0])
    P=B.subs({a:1,b:1,g:1})
    assert k.T*P==s.zeros(1,2) and P*k==s.Matrix([0,-1])
    assert (s.Matrix([[0,1]])*P+2*k.T)*k==s.Matrix([1])
    R=(a*C*H).subs({a:1,b:1,g:1})
    assert R*k==s.zeros(2,1) and k.T*R==s.Matrix([[0,1]])
    assert (s.Matrix([[0,1]])*R+2*k.T)*k==s.Matrix([2])
    exact["quarter_turn_E_L"]={"HC":[0,1],"CH":[1,0]}
    exact["erase_vs_overwrite"]={"desired":2,"read_at_key":1,"old_key_row_annihilated":True}
    v=s.Matrix([s.Rational(3,5),s.Rational(4,5)])
    row=k.T*(I-v*v.T)
    assert row*k==s.Matrix([s.Rational(16,25)]) and row*v==s.zeros(1,1)
    exact["delta_independent_keys"]={"targets":[1,0],"after_two_writes":["16/25",0]}
    # Every term of the differential identity is a symbolic polynomial.
    X=s.Matrix(2,2,s.symbols("X:4"))
    G=s.Matrix(2,2,s.symbols("G:4"))
    left=s.trace(G.T*X*U*H)
    right=s.trace((G*(U*H).T).T*X)
    assert s.expand(left-right)==0
    zero(I-(U*H)*(U*H).T-((I-U*U.T)+U*(I-H*H.T)*U.T))
    exact["symbolic_pass"]=["power induction","resolvent","Kreiss stationary point","Cayley",
        "singular values","noncommuting Frobenius adjoint","two-factor defect"]

def finite_sir():
    # Uniform signed axes after absorbing independent Rademacher scalar values.
    # Predetermined signed permutations preserve their joint law.
    rows=[]
    for T in (2,3,4,5,6):
        paths=np.array(list(it.product(range(4),repeat=T)))
        K=np.array([[1,0],[0,1],[-1,0],[0,-1]],dtype=np.int64)[paths]
        state=K.sum(1)
        E=(state**2).sum(1)
        noise=(K*state[:,None,:]).sum(2)-1
        assert E.sum()==T*len(paths)
        assert np.all(2*(noise**2).sum(0)==(T-1)*len(paths))
        assert E.min()<T
        rows.append(dict(T=T,paths=len(paths),energy=T,sir=str(s.Rational(2,T-1))))
    exact["orthogonal_SIR_d2"]=rows
    # Moments of sqrt(d)*U_1 are at most Gaussian moments.
    for d in (2,3,7,16,128):
        moment=s.Integer(1)
        for j in range(1,21):
            moment*=s.Rational(d*(2*j-1),d+2*j-2)
            assert moment<=s.factorial2(2*j-1)
    exact["spherical_even_moments_checked"]=100

def projections():
    R=s.Rational
    K=s.Matrix([[1,0,R(3,5),R(4,5),R(5,13)],[0,1,R(4,5),R(3,5),R(12,13)]])
    assert all((K[:,i].T*K[:,i])[0]==1 for i in range(5))
    rows=[]
    for n in range(1,6):
        values=s.Matrix(list(it.product([-1,1],repeat=n)))
        assert values.T*values==2**n*s.eye(n)
        for idx in it.combinations(range(5),n):
            X=K[:,list(idx)]
            assert X.rank()==min(2,n)
            W=values*X.pinv()
            E=values-W*X
            assert E*X.T==s.zeros(2**n,2)
            assert s.trace(E.T*E)==2**n*max(0,n-2)
        rows.append(dict(unrouted=n,subsets=math.comb(5,n),sign_vectors=2**n,
                     risk_per_unrouted=str(R(max(0,n-2),n)),risk_per_all_5=str(R(max(0,n-2),5))))
    exact["rank_and_hybrid_d2"]=rows
    # Exact majority decoder for each binary state and each bit.
    X=np.array(list(it.product([0,1],repeat=3)))
    losses=[]
    for enc in it.product([0,1],repeat=8):
        err=0
        for j in (0,1):
            Y=X[np.array(enc)==j]
            err+=int(np.minimum(Y.sum(0),len(Y)-Y.sum(0)).sum())
        losses.append(err)
    assert min(losses)==6
    p=min(losses)/24
    assert 3*(1+p*math.log2(p)+(1-p)*math.log2(1-p))<=1
    exact["one_bit_state_three_bits"]={"encoders":256,"optimal_bit_error":"1/4"}

def routing():
    # 5 identities, d=2, target MSE j/5. Three real blocks; 4 means absent.
    tests=0
    for ranks in it.product(range(1,5),repeat=5):
        for j in range(6):
            need=max(0,5-2-j)
            predicted=sorted(ranks)[need-1] if need else 0
            direct=next((k for k in range(4)
                         if max(0,sum(t>k for t in ranks)-2)<=j),4)
            assert predicted==direct
            tests+=1
    exact["router_quantile_cases"]=tests
    # Fixed fallback, random covered subset: arbitrary per-identity errors.
    e=(2,7,3,0,11)
    for m in range(6):
        loss=[sum(e[i] for i in a) for a in it.combinations(range(5),5-m)]
        assert 5*sum(loss)==(5-m)*sum(e)*len(loss)
    exact["random_coverage_subsets"]=32

def cay(X):
    I=np.eye(len(X))
    return np.linalg.solve(I-X,I+X)

def groups():
    J=np.array([[0.,1],[-1,0]])
    F=np.diag([1.,-1.])
    for m in (3,5):
        R=[cay(math.tan(math.pi*i/m)*J) for i in range(m)]
        for i,j in it.product(range(m),repeat=2):
            check("Z"+str(m),R[i]@R[j]-R[(i+j)%m])
        if m==3:
            G={(i,b):R[i]@np.linalg.matrix_power(F,b) for i,b in it.product(range(3),range(2))}
            for (i,b),A in G.items():
                check("S3_single_step",A-(F@R[-i] if b else R[i]))
                for (j,c),B in G.items():
                    check("S3_table",A@B-G[(i+(-1)**b*j)%3,b^c])
    # Integer ranks; exact inverse Cayley witnesses, coordinate test, minimal swaps.
    I=s.eye(5); counts=[0]*5
    for perm in it.permutations(range(5)):
        Q=I[:,list(perm)]
        m=5-(I+Q).rank()
        r=(I-Q).rank()
        chart=(m<=1 and r-m<=2)
        if chart:
            H=I
            if m:
                z=(I+Q).nullspace()[0]
                H=I-2*z*z.T/z.dot(z)
            W=H*Q
            L=(W-I)*(W+I).inv()
            assert L.T==-L and L.rank()<=2
            C=(I+L)*(I-L).inv()
            assert H*C==C*H==Q
        coordinate=False
        for i,j in it.combinations(range(5),2):
            # Any moved external column forces H to be its swap.
            rest=[x for x in range(5) if x not in (i,j)]
            moved=[x for x in rest if perm[x]!=x]
            if not moved:
                coordinate=True  # identity or a swap
                break
            if r%2:
                x=moved[0]
                H=I.copy()
                H.row_swap(x,perm[x])
                C=H*Q
                if C[:,rest]==I[:,rest] and (I+C).det()!=0:
                    assert C.det()==1
                    coordinate=True
                    break
        W=Q.copy(); steps=0
        for j in range(5):
            i=list(W[:,j]).index(1)
            if i!=j:
                W.row_swap(i,j); steps+=1
        assert W==I and steps==r
        counts=[v+int(flag) for v,flag in zip(counts,[coordinate,chart,steps<=2,steps<=3,steps<=4])]
    assert counts==[11,81,46,96,120]
    exact["S5_natural_action_counts"]=dict(zip(["coordinate","general","DP2","DP3","DP4"],counts))

def refinements():
    I=s.eye(2); R=s.Rational
    risks={}
    for sign,z in it.product([-1,1],repeat=2):
        K=s.Matrix([[sign,0,R(3,5),R(4,5)],[0,1,R(4,5),R(-3,5)]])
        assert all(K[:,list(a)].det()!=0 for a in it.combinations(range(4),2))
        V=s.Matrix([v for v in it.product([-1,1],repeat=4) if sign*v[0]*v[2]==z])
        idx=[0,1,2 if z==1 else 3]
        X=K[:,idx]
        E=V[:,idx]*(s.eye(3)-X.pinv()*X)
        risk=s.trace(E.T*E)/(4*V.rows)
        assert risk==(R(1,10) if z==1 else R(1,4))
        risks[str((sign,z))]=float(risk)
    exact["marginal_routing_risk"]=risks
    K=s.Matrix([[1,0,R(5,13)],[0,1,R(12,13)]])
    V=s.Matrix(list(it.product([-1,1],repeat=3)))
    Z=13*V*K.T*K
    assert Z.applyfunc(lambda x:s.sign(x)*(-1 if abs(x)==4 else 1))==V
    exact["nonlinear_correct"]=24
    U=K.T*K
    U=s.Matrix(3,3,lambda i,j:U[i,j] if i<j else 0)
    S0=s.ones(8,2)
    S=S0
    for j in range(3):
        k=K[:,j]
        S=S+(V[:,j]-S*k)*k.T
    assert S*K-V==(V-S0*K)*(s.eye(3)+U).inv()*U.T
    # Uniform mask lower bound, attained in expectation by frozen all-item OLS.
    V=s.Matrix(list(it.product([-1,1],repeat=4)))
    X=s.Matrix([[1,0,R(3,5),R(4,5)],[0,1,R(4,5),R(-3,5)]])
    S=V*X.pinv()
    losses=[]
    for sub in it.combinations(range(4),2):
        Z=S*X[:,list(sub)]-V[:,list(sub)]
        losses.append(s.trace(Z.T*Z)/64)
    assert sum(losses)/6==R(1,4)
    exact["frozen_uniform_4_2_2"]="1/4"
    # Worst-scenario union routing; check against complete choice enumeration.
    trials=0
    for _ in range(40):
        opts=[[(0,0,0)]+[tuple(map(int,rng.integers([1,0,0],[9,32,32]))) for j in range(3)] for i in range(5)]
        dp={(0,0):0}
        for layer in opts:
            nxt={}
            for (a,b),v in dp.items():
                for cost,x,y in layer:
                    key=(a|x,b|y)
                    nxt[key]=min(nxt.get(key,999),v+cost)
            dp=nxt
        sol=min((c for (x,y),c in dp.items() if min(x.bit_count(),y.bit_count())>=3),default=999)
        ref=999
        for actions in it.product(*opts):
            x=y=cost=0
            for v,a,b in actions: x|=a; y|=b; cost+=v
            if min(x.bit_count(),y.bit_count())>=3: ref=min(ref,cost)
        assert sol==ref
        trials+=1
    exact["robust_union_cases"]=trials
    caps={}
    for d,n in ((16,16),(64,32)):
        a=.8
        start=1/math.sqrt(n*a)
        h=(1-start)/256
        cap=h*math.sqrt((d-3)/(2*math.pi))*sum(max(0,1-(start+i*h)**2)**((d-3)/2) for i in range(1,257))
        caps[str((d,n))]=cap*(1-a)**2/((1-a)**2+2*(n-1)/(n*d))
    report["radial_bound_float64"]=caps

def numerics():
    seen={}
    for d in (3,5,16,32):
        I=np.eye(d)
        paths={n:[] for n in ("HC","CH","perp")}
        seen[d]=0
        for t in range(48):
            p,q,fixed=np.linalg.qr(rng.normal(size=(d,3)))[0].T
            k=rng.normal(size=d); k/=np.linalg.norm(k)
            g=rng.uniform(-4,4)
            a=rng.uniform(.95,1)
            b=[0.,1.,2.,rng.uniform(0,2)][t%4]
            C=cay(g*(np.outer(p,q)-np.outer(q,p)))
            X=rng.normal(size=(4,d)); val=rng.normal(size=4)
            u,v=X@p,X@q
            fast=X+2*g/(1+g*g)*(np.outer(u-g*v,q)-np.outer(v+g*u,p))
            check("fast_rotation",fast-X@C)
            check("Cayley_orthogonal",C@C.T-I)
            if b==1 and (k@C@k)**2<.999999: seen[d]+=1
            for name,seq in paths.items():
                h=fixed if name=="perp" else k
                H=I-b*np.outer(h,h)
                A=a*(C@H if name=="CH" else H@C)
                l=C@h if name=="CH" else h
                D=(1-a*a)*I+a*a*b*(2-b)*np.outer(l,l)
                check(name+"_defect",D-(I-A@A.T))
                e,r=(1-b)**2,1-b*(2-b)*(h@C@h)**2
                if name=="CH": e,r=r,e
                check(name+"_tight_norm",np.linalg.norm(A,2)-a)
                check(name+"_old",np.linalg.norm(h@A)**2-a*a*e)
                check(name+"_read",np.linalg.norm(A@h)**2-a*a*r)
                if name=="perp":
                    check("commuting",C@H-H@C)
                    check("cross",p@A@q-a*2*g/(1+g*g))
                if b==1 and name!="HC":
                    check("immediate",(X@A+np.outer(val,h))@h-val)
                if b==1 and name!="CH": check("erased",h@A)
                for z in (1.1,1.002j,2+1j):
                    check("resolvent_upper_violation",max(0,(abs(z)-1)*np.linalg.norm(np.linalg.inv(z*I-A),2)-1))
                seq.append((A,D))
        assert seen[d]>=10
        for name,seq in paths.items():
            prod=I; defect=0
            for A,D in seq:
                defect=defect+prod@D@prod.T
                prod=prod@A
            check(name+"_window",I-prod@prod.T-defect)
            Y=rng.normal(size=X.shape)
            grad=Y.copy()
            for A,_ in reversed(seq): grad=grad@A.T
            check("BPTT",grad-Y@prod.T)
            check("pairing",np.sum((X@prod)*Y)-np.sum(X*grad))
            U,S,V=np.linalg.svd(prod)
            check("sharp_adjoint",np.linalg.norm(V[0]@prod.T)-S[0])
    report["noncommuting_beta_one"]=seen


def require_finite(obj):
    if isinstance(obj,dict):
        for v in obj.values(): require_finite(v)
    elif isinstance(obj,list):
        for v in obj: require_finite(v)
    elif isinstance(obj,float): assert math.isfinite(obj)

def no_duplicates(items):
    result=dict(items)
    assert len(items)==len(result)
    return result

def compare_trace(row,reference):
    assert np.array_equal(row["pre_update_trace"],reference), "CE trace mismatch"

def compare_grid(item,scores,gains):
    assert np.array_equal(item["train_grid"],scores), "train grid mismatch"
    assert np.array_equal(item["train_gains"],gains), "train gains mismatch"
    assert item["gain"]==gains[np.argmin(scores)], "fitted gain mismatch"

def reject_mutation(checker,expected,*args):
    try: checker(*args)
    except AssertionError as e:
        assert str(e)==expected
        return "REJECTED: "+str(e)
    raise AssertionError("mutation accepted: "+expected)

def cyclic_sensitivity(b,data):
    """Supplementary Z5 dev-only scan. No evaluation RNG or schedule changes."""
    rates=(.0175,.035,.0525,.070,.0875)
    dev=data["tuning"]["Z5"]
    grid=[]
    for lr in rates:
        ce=[]
        for seed in b.DEV:
            if lr in b.RATES:  # training_provenance has replayed these already
                ce.append(next(t["ce"] for t in dev["trials"] if t["lr"]==lr and t["seed"]==seed))
            else:
                w,W,_,_=b.train(5,seed,np.full(len(b.names(5)),lr))
                ce.append(b.validation(5,seed,w,W).tolist())
        grid.append(ce)
    report["Z5_dev_only"]=dict(rates=rates,arms=dev["arms"],seeds=b.DEV,ce=grid,
                               use="sensitivity only; no reselection or test fits")

def training_provenance(b,data):
    """Replay development and final optimization; never infer provenance from the argmin."""
    tests={}
    for task,v in data["tuning"].items():
        c=5 if task=="Z5" else 6
        actual=b.tune(c,1000 if task=="S3-warm" else 0)
        assert json.loads(b.dump(actual))==v, ("development replay",task)
    for row in data["groups"]+data["paired"]["rows"]:
        fresh="treatment" in row
        task="S3" if fresh else row["group"]
        c=5 if task=="Z5" else 6
        t=row["treatment"] if fresh else (b.TREATMENTS[-1] if task=="S3-warm" else "base")
        h=hashlib.sha256()
        rate=np.array(data["tuning"][task]["chosen"])
        w,W,trace,err=b.train(c,row["seed"],rate,t,h)
        if fresh: assert h.hexdigest()==row["train_sha256"]
        compare_trace(row,trace)
        assert np.array_equal(row["grad_abs_error"],err)
        for j,n in enumerate(b.names(c)):
            assert np.array_equal(w[j],row["results"][n]["w"])
            assert np.array_equal(W[j],row["results"][n]["W"])
        if "signed_ce" not in tests:
            fake={"pre_update_trace":copy.deepcopy(row["pre_update_trace"])}
            fake["pre_update_trace"][0][b.names(c).index(b.SG)]=100.
            tests["signed_ce"]=reject_mutation(compare_trace,"CE trace mismatch",fake,trace)
    print("Optimization replay passed; checking logged episodes",flush=True)
    for r in data["recall"]:
        args=tuple(r[k] for k in ("task","M","stale","seed"))
        original,target,_=b.episodes(*args,False)
        # Decode the actual logged tensors, verifying shapes, lengths and seed reconstruction.
        decoded=[]
        for a,item in zip((*original,target),r["training"],strict=True):
            assert item["shape"]==list(a.shape)
            raw=zlib.decompress(base64.b64decode(item["bytes_zlib_b64"],validate=True))
            assert raw==a.astype("<f8",copy=False).tobytes()
            decoded.append(np.frombuffer(raw,dtype="<f8").reshape(a.shape))
        *train,Y=decoded
        for n in b.ARMS:
            item=r["results"][n]
            grid=b.grid(n)
            P=b.reads(train,n,grid)
            g=b.gain(P,Y)
            scores=b.loss(P*g[:,None,None,None],Y).mean((1,2))
            compare_grid(item,scores,g)
            best=int(scores.argmin())
            assert tuple(item["params"])==grid[best]
            if "same_argmin_grid" not in tests:
                forged=[1.]*24
                forged[best]=0.
                assert np.argmin(forged)==best
                tests["same_argmin_grid"]=reject_mutation(compare_grid,"train grid mismatch",
                    dict(item,train_grid=forged),scores,g)
            if n==b.KP:
                for pt in r["curve"]:
                    h=pt["m"]
                    gain=float(b.gain(P[best,:,h:],Y[:,h:])) if h<r["M"] else 0.
                    assert gain==pt["gain_miss"]
                    if h==r["m"]: assert gain==r["results"][b.STREAM]["miss_gain"]
    assert len(tests)==2
    report["training_provenance"]=dict(status="PASS",method="deterministic same-code replay",
        development_runs=sum(len(v["trials"]) for v in data["tuning"].values()),
        final_runs=len(data["groups"])+len(data["paired"]["rows"]),
        train_episodes=len(data["recall"])*32,grid_scores_and_gains=len(data["recall"])*len(b.ARMS)*24,
        miss_gains=sum(len(r["curve"]) for r in data["recall"]),negative_tests=tests)
    print("training-provenance PASS",tests,flush=True)

def check_paired(b,data):
    pair=data["paired"]; rows=pair["rows"]
    seeds=list(b.fresh_paired_seeds)
    assert pair["fresh_paired_seeds"]==seeds==list(range(3001,3011))
    assert not set(seeds)&({r["seed"] for r in data["groups"]}|
                           {r["seed"] for v in data["tuning"].values() for r in v["trials"]})
    assert pair["arms"]==b.names(6) and pair["treatments"]==list(b.TREATMENTS)
    assert pair["rates"]==data["tuning"]["S3"]["chosen"]==b.FIXED.tolist()
    assert [(r["seed"],r["treatment"]) for r in rows]==list(it.product(seeds,b.TREATMENTS))
    assert pair["deltas"]==json.loads(b.dump(b.paired_deltas(rows)))
    for seed in seeds:
        fits=[r for r in rows if r["seed"]==seed]
        assert len({(r["train_sha256"],r["test_sha256"],r["initial"]["readout_sha256"],
                     r["initial"]["second_sha256"]) for r in fits})==1
        for n in (b.POS,b.SG,b.G,b.SHIFT):
            assert all(r["results"][n]==fits[0]["results"][n] for r in fits)
        for n in (b.CA,b.HC,b.CH,b.UNIT):
            assert all(r["results"][n]==fits[1]["results"][n] for r in fits[2:])
        assert fits[1]["results"][b.CK]==fits[3]["results"][b.CK]
        for r in fits:
            d=r["initial"]
            assert d==json.loads(b.dump(b.diagnostics(seed,r["treatment"])))
            w,W=[np.stack([r["results"][n][k] for n in b.names(6)]) for k in ("w","W")]
            assert r["stress"]==json.loads(b.dump(b.stress(w,W)))
            # Check the one-s stress labels by ordinary word multiplication.
            X=np.eye(512,dtype=int)
            assert np.array_equal(b.labels(X,6)[-1],(2*np.arange(512)-511)%3+3)

def skip_laws():
    """Exact small frames, plus a projective 4-design enumeration in dimension two."""
    R=s.Rational
    def resid(X,b=1):
        n=X.cols
        G=X.T*X
        T=s.Matrix(n,n,lambda i,j:G[i,j] if i<j else 0)
        return (s.eye(n)+b*T).inv()*G-s.eye(n)
    K=s.Matrix([[3,5,4],[4,0,3]])/5
    E=resid(K)
    assert sum(x*x for x in E[:,[0,2]])==R(634194,390625)
    assert sum(x*x for x in resid(K[:,[0,2]]))==R(691776,390625)
    # Unit sweep is not a lower bound with even one free read gain.
    X=s.Matrix([[1,R(3,5)],[0,R(4,5)]])
    P=resid(X)+s.eye(2)
    g=s.trace(P)/sum(x*x for x in P)
    assert 0<g<1 and sum(x*x for x in g*P-s.eye(2))<sum(x*x for x in resid(X))
    scaled=s.diag(R(25,16),R(25,34))*P
    assert sum(x*x for x in scaled-s.eye(2))==R(9,34)
    # The suffix relaxation can be strictly loose: incompatible last eraser.
    G=s.Matrix([[1,R(1,2),R(1,3)],[R(1,2),1,R(1,2)],[R(1,3),R(1,2),1]])
    T=s.Matrix(3,3,lambda i,j:G[i,j] if i<j else 0)
    assert G.is_positive_definite
    C=s.zeros(3)
    for i in range(3):
        A=G[i:,:]
        C[i,i:]=s.eye(3)[i,:]*A.T*(A*A.T).inv()
    assert (-C[0,2]/(C*T)[0,2],-C[1,2]/(C*T)[1,2])==(1,R(15,14))
    exact["incompatible_last_eraser"]=["1","15/14"]
    # Exhaustive Gram graph test, including dependent columns.
    X=s.eye(3).row_join(s.Matrix([[R(3,5),0],[R(4,5),0],[0,1]]))
    cases=0
    for n in range(1,6):
        for ids in it.permutations(range(5),n):
            A=X[:,list(ids)]
            assert (resid(A)==s.zeros(n))==(A.T*A==s.eye(n))
            cases+=1
    # All 4^4 independent axes/diagonals; signs have no effect on these risks.
    axes=np.array([[1.,0],[0,1],[2**-.5,2**-.5],[2**-.5,-2**-.5]])
    x=axes[np.array(list(it.product(range(4),repeat=4)))]
    count=0
    for beta,gain in it.product([0,.25,1.,2.],[.5,1.]):
        a=1-beta/2
        r=1-beta*(2-beta)/2
        h=r-beta**2/4
        def theory(N,j):
            t=N-1-j
            return 1-2*gain*a**t+gain**2*(sum(r**k for k in range(N))/2+.5*r**j*h**t)
        def observed(ids):
            G=x[:,ids]@x[:,ids].transpose(0,2,1)
            I=np.eye(len(ids))
            E=gain*np.linalg.solve(I+beta*np.triu(G,1),G)-I
            return (E**2).sum(1).mean(0)
        full=observed(list(range(4)))
        check("fourth_moment_law",full-[theory(4,j) for j in range(4)])
        for n in range(1,4):
            for ids in it.combinations(range(4),n):
                reduced=observed(list(ids))
                check("fourth_moment_law",reduced-[theory(n,j) for j in range(n)])
                delta=full[list(ids)]-reduced
                tie=np.array([beta==1 and j==3 for j in ids])
                assert (delta[~tie]>0).all() and (abs(delta[tie])<1e-12).all()
                count+=1
    exact["routing_8b"]=dict(signed_difference="-57582/390625 in units of variance/M",
        two_key_better_gain=str(g),profiled_two_key_floor="9/34",gram_graph_cases=cases,
        fourth_moment_masks=count,paths_per_mask=len(x))

def dense_skip(b,data,portable=False):
    """No call to masked, conditional, reads or skip_controls. Apply dense A and
    explicitly hold S fixed at hits. Recover ID metadata without accessing labels."""
    rows=[r for r in data["recall"] if r["M"]==24 and r["task"] in ("frame","sphere","token")]
    assert len(rows)==50
    assert {(r["task"],r["stale"],r["seed"]) for r in rows}=={
        (t,f,seed) for t,f in (("frame",0),("frame",2),("sphere",0),("sphere",2),("token",0)) for seed in b.SEEDS}
    assert sum("known_mask" in r for r in data["recall"])==50
    peaks={}
    def near(tag,x,y):
        x,y=np.asarray(x),np.asarray(y)
        assert x.shape==y.shape and np.all(np.isfinite(x)) and np.all(np.isfinite(y)),tag
        peaks[tag]=max(peaks.get(tag,0.),float(abs(x-y).max()))
        np.testing.assert_allclose(x,y,atol=1e-10,rtol=1e-9,err_msg=tag)
    def ids(X,K):
        ix=(X@K.swapaxes(-1,-2)).argmax(-1)
        assert np.array_equal(K[np.arange(len(K))[:,None],ix],X)
        for block in np.split(ix,ix.shape[1]//24,axis=1):
            assert np.array_equal(np.sort(block,axis=1),np.tile(np.arange(24),(len(X),1)))
        return ix
    def run(inputs,ix,par,mode="prefix",impulse=False):
        X,Y,P,Q,K=inputs
        a,beta,gamma=par
        if impulse: Y=np.eye(24)[ix]
        S=np.zeros((len(X),Y.shape[2],16))
        cache=np.zeros((len(X),8,Y.shape[2]))
        for t,labels in enumerate(ix.T):
            is_hit=labels>=16 if mode=="suffix" else labels<8
            i=np.flatnonzero(is_hit)
            cache[i,labels[i]%8]=Y[i,t]
            j=np.arange(len(X)) if mode=="all" else np.flatnonzero(~is_hit)
            k=X[j,t,:,None]
            A=np.eye(16)-beta*(k@k.swapaxes(-1,-2))
            if gamma:
                J=P[j,t,:,None]*Q[j,t,None,:]-Q[j,t,:,None]*P[j,t,None,:]
                A=A@(np.eye(16)+2*gamma/(1+gamma**2)*(J+gamma*(J@J)))
            S[j]=a*(S[j]@A)+Y[j,t,:,None]*k.swapaxes(-1,-2)
        return K@S.swapaxes(-1,-2),cache
    for r in rows:
        task,f,seed=r["task"],r["stale"],r["seed"]
        z=r["known_mask"]; res=z["results"]
        *train,Y=[np.frombuffer(zlib.decompress(base64.b64decode(e["bytes_zlib_b64"],validate=True)),
                  dtype="<f8").reshape(e["shape"]) for e in r["training"]]
        test,Z,_=b.episodes(task,24,f,seed,True)
        ti=ids(train[0],train[-1]); ix=ids(test[0],test[-1])
        grid=b.grid(b.KP)
        pred=np.stack([run(train,ti,v)[0][:,8:] for v in grid])
        gains=np.einsum("nbij,bij->n",pred,Y[:,8:])/np.einsum("nbij,nbij->n",pred,pred)
        scores=np.sum((gains[:,None,None,None]*pred-Y[:,8:])**2,axis=-1).mean((1,2))
        near("retune_grid",scores,z["train_grid"])
        near("retune_gains",gains,z["train_gains"])
        j=grid.index(tuple(r["results"][b.KP]["params"]))
        k=int(np.argmin(scores))
        g=r["results"][b.STREAM]["miss_gain"]
        all_train=run(train,ti,grid[j],"all")[0][:,8:]
        near("all_gain",g,(all_train*Y[:,8:]).sum()/(all_train**2).sum())
        rules={b.SHARED:(grid[j],g,"prefix"),b.SKIP:(grid[j],gains[j],"prefix"),
               b.RETUNE:(grid[k],gains[k],"prefix")}
        if task=="frame":
            rules.update({b.PREFIX:((1.,1.,0.),1.,"prefix"),b.SUFFIX:((1.,1.,0.),1.,"suffix")})
        assert set(res)==set(rules)
        rules[b.STREAM]=(grid[j],g,"all")
        C=z["conditional"]
        assert set(C)==({b.STREAM,b.SHARED,b.SKIP,b.RETUNE,"suffix_floor"} if not f else set())
        for name,(par,scale,mode) in rules.items():
            ref=r["results"][name] if name==b.STREAM else res[name]
            if name in (b.SHARED,b.SKIP,b.RETUNE):
                near("selected_gain",scale,ref["gain"])
                assert tuple(ref["params"])==par
            p,cache=run(test,ix,par,mode)
            p*=scale
            sl=slice(16,None) if mode=="suffix" else slice(8)
            assert np.array_equal(cache,Z[:,sl])
            p[:,sl]=cache
            e=((p-Z)**2).sum(2).mean(1)
            near("episode",e,ref["episodes"]); near("mse",e.mean(),ref["mse"])
            if name==b.SUFFIX: assert e.max()<1e-25
            if task=="token": assert (p.argmax(2)==Z.argmax(2)).sum()==ref["token_correct"]
            if name in C:
                H=run(test,ix,par,mode,True)[0][:,8:]
                risk=((scale*H-np.eye(24)[None,8:])**2).sum((1,2))/24
                near("integrated",risk,C[name])
                if name!=b.STREAM and par[2]==0:
                    assert np.all(risk>=np.array(C["suffix_floor"])-1e-10)
        if not f:
            X=test[0][ix>=8].reshape(64,16,16)
            G=X@X.swapaxes(-1,-2)
            distances=np.zeros(len(X))
            for i in range(16):
                # Direct least squares distances, not reversed QR.
                A=G[:,i:,:]
                u=np.eye(16)[i]
                B=np.linalg.pinv(A)
                distances+=((u-(B[:,i,None,:]@A)[:,0])**2).sum(1)
            near("suffix_bound",distances/24,C["suffix_floor"])
    out=dict(rows=len(rows),training_grids=24*len(rows),test_episodes=64*len(rows),
             independent_dense_max_abs=peaks,atol=1e-10,rtol=1e-9)
    print("portable routing only" if portable else "dense routing",out,flush=True)
    return out


def audit_bench(portable=False):
    import bench_ssm_frontiers as b
    p=root/"evidence/ssm_bench_results.json"
    data=json.loads(p.read_bytes(),object_pairs_hook=no_duplicates)
    require_finite(data)
    assert data["script_sha256"]==b.sha(Path(b.__file__))
    assert data["protocol_sha256"]==b.sha(b.PROTOCOL)==b.FROZEN
    assert data["addendum_sha256"]==b.sha(b.ADDENDUM)==b.R4_SHA
    assert data["seeds"]==list(b.SEEDS)
    report["addendum_sha256"]=b.R4_SHA
    report["known_mask"]=dense_skip(b,data,portable)
    if portable: return
    assert data["grids"]==json.loads(b.dump({n:b.grid(n) for n in b.ARMS}))
    assert data["switching"]==b.switches()
    for name,rows in data["switching"].items():
        assert [r["T"] for r in rows]==[2,16,64,128,256,512]
        for r in rows:
            t=r["T"]
            ref={"AsymRank1":(1.31+math.sqrt(1.06))**(t//2),b.POS:.95**t,b.SG:.95**t,
                 b.G:.95**t,b.KP:.95**t,b.CA:1.,b.DP2:1.,b.DP3:.6**(t-1),
                 b.HC:.95**t*.6**(t-1),b.CH:.95**t*.6**(t-1)}[name]
            for k in ("forward","adjoint"): check("switch_relative",r[k]/ref-1)
    assert data["intervention"]==b.intervention()
    ctrl=data["intervention"]
    for j in range(3):
        for k in ("old_leak","read_leak","mse","transfer_mse","previous_row_damage"):
            check("commuting_intervention",ctrl[6+j][k]-ctrl[9+j][k])
            check("zero_intervention",ctrl[3*j+3][k]-ctrl[0][k])
    expected={(g,seed+off) for g,off in [("Z5",0),("S3",0),("S3-warm",1000)] for seed in b.SEEDS}
    assert len(data["groups"])==len(expected)==30
    assert {(row["group"],row["seed"]) for row in data["groups"]}==expected
    assert set(data["tuning"])=={"Z5","S3","S3-warm"}
    for task,v in data["tuning"].items():
        c=5 if task=="Z5" else 6
        assert v["arms"]==b.names(c)
        assert [(a["lr"],a["seed"]) for a in v["trials"]]==[
            (lr,i+1000*(task=="S3-warm")) for lr,i in it.product(b.RATES,b.DEV)]
        score=np.stack([a["ce"] for a in v["trials"]]).reshape(2,2,-1).mean(1)
        assert np.array_equal(v["chosen"],np.array(b.RATES)[score.argmin(0)])
        assert max(max(a["grad"]) for a in v["trials"])<1e-7
    check_paired(b,data)
    for row in data["groups"]+data["paired"]["rows"]:
        c=5 if row.get("group")=="Z5" else 6
        ns=b.names(c)
        assert len(row["grad_abs_error"])==len(ns) and max(row["grad_abs_error"])<1e-7
        assert np.shape(row["pre_update_trace"])==(5,len(ns))
        w,W=[np.stack([row["results"][name][k] for name in ns]) for k in ("w","W")]
        replay=b.evaluate(c,row["seed"],w,W)
        assert json.loads(b.dump(replay))=={k:row[k] for k in replay}
        # Labels independently composed as permutations of 3 or 5 points.
        X,y=b.batch(b.rng(row["seed"],c,3),c,512,512)
        gen=np.array([[1,2,0],[0,2,1]]) if c==6 else np.array([[1,2,3,4,0],[4,0,1,2,3]])
        P=np.tile(np.arange(gen.shape[1]),(512,1))
        for t,x in enumerate(X):
            P=np.take_along_axis(P,gen[x],axis=1)
            assert np.array_equal(y[t],P[:,0]+(3*((P[:,1]-P[:,0])%3==2) if c==6 else 0))
        for n in ns:
            item=row["results"][n]
            check("trained_nonexpansive_violation",max(0,max(item["op"])-1))
            assert item["512"]["correct"]==sum(x==y for x,y in zip(item["512"]["pred"],row["labels"],strict=True))
        assert max(abs(row["results"][b.HY][str(t)]["disagreements"]) for t in b.LENS)==0
    expected={(*cell,s) for cell in b.cells() for s in b.SEEDS}
    rows=data["recall"]
    assert len(rows)==len(expected)==190
    assert {(r["task"],r["M"],r["stale"],r["seed"]) for r in rows}==expected
    for r in rows:
        task,M,f,seed=map(r.get,("task","M","stale","seed"))
        m=r["m"]; R=r["results"]
        test,Y,hit=b.episodes(task,M,f,seed,True)
        assert m==hit.shape[1]
        assert r["test_sha256"]==hashlib.sha256(b"".join(x.tobytes() for x in test)).hexdigest()
        assert set(R)==set(b.ARMS)|{b.ORACLE,b.STREAM}
        for name in b.ARMS:
            item=R[name]
            assert len(item["train_grid"])==24
            assert tuple(item["params"])==b.grid(name)[int(np.argmin(item["train_grid"]))]
            pred=b.reads(test,name,[item["params"]])[0]
            check("raw",b.loss(pred,Y).mean()-item["raw_mse"])
            if name==b.KP: fallback=pred
            assert all(item[k]==v for k,v in json.loads(b.dump(b.metrics(pred*item["gain"],Y,task=="token"))).items())
        assert [x["m"] for x in r["curve"]]==list(range(0,M+1,2 if task=="joint" else 1))
        for pt in r["curve"]:
            h=pt["m"]
            Z=Y[:,h:]
            base=fallback[:,h:]
            pred=base*pt["gain_miss"]
            ref=b.offline(test[-1],Y,h)
            for key,X in [("stream",pred),("offline",ref),("frozen",base*R[b.KP]["gain"])]:
                check("curve",pt[key]-b.loss(X,Z).sum()/(M*len(Y)))
            if task=="token":
                assert pt["accuracy"]==(h+(pred.argmax(-1)==Z.argmax(-1)).sum()/len(Y))/M
            assert abs(pt["stream"]-pt["offline"]-pt["excess"])<1e-9 and pt["excess"]>=0
            if h==m:
                assert R[b.STREAM]["hit_error"]==0 and R[b.STREAM]["miss_gain"]==pt["gain_miss"]
                for label,miss in [(b.STREAM,pred),(b.ORACLE,ref)]:
                    full=np.concatenate([hit,miss],axis=1)
                    assert all(R[label][k]==v for k,v in json.loads(b.dump(b.metrics(full,Y,task=="token"))).items())
        assert np.all(np.diff([x["frozen"] for x in r["curve"]])<=tol)
    report["evaluation"]=dict(status="PASS",group_checkpoints=30,paired_checkpoints=40,
        pairs=10,recall_designs=190,switch_pairs=len(data["switching"]),
        scope="checkpoint and selected-grid replay; independent permutation labels")
    print("evaluation PASS",report["evaluation"],flush=True)
    training_provenance(b,data)
    cyclic_sensitivity(b,data)
    report["protocol_sha256"]=b.FROZEN
    return b.sha(p)

if __name__=="__main__":
    np.seterr(over="raise",invalid="raise",divide="raise")
    if sys.argv[1:]==["--portable"]:
        skip_laws(); audit_bench(True)
        print("PASS: portable routing checks only; no certificate issued")
        sys.exit(0)
    assert not sys.argv[1:]
    skip_laws()
    algebra(); finite_sir(); projections(); routing(); groups(); refinements(); numerics()
    report.update(benchmark_sha256=audit_bench(),finite_and_symbolic=exact,max_abs_or_labeled_relative=errors,
                  largest_residual=max(errors.values()),status="PASS")
    dest=root/"evidence/ssm_theory_certificate.json"
    dest.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    assert json.loads(dest.read_bytes())["status"]=="PASS"
    print(dest,dest.stat().st_size,hashlib.sha256(dest.read_bytes()).hexdigest())
    print(dest.read_text())

