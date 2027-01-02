"""Independent exact interval certificates, symbolic reductions, ledger and TeX audit."""
from fractions import Fraction as F
from functools import lru_cache
from math import isqrt, ceil, log2
from pathlib import Path
import argparse, sys, json, hashlib, statistics, re, math
import numpy as np
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import varstep_geo_opt as vg
from varstep_geo_opt.cli import audit

D = 1 << 100
def up(a,b):
    return -((-a)//b)


# Ordered intervals for 2/(1-cos(phi)); independent of the raw coefficient recursion.
@lru_cache(None)
def angles(n,lo=0,hi=0):
    if n==1:
        return [(2*D*D//(D-lo),up(2*D*D,D-hi))]
    a,b = isqrt(D*(D+lo)//2),isqrt(D*(D+hi)//2)+1
    return angles(n//2,-b,-a)+angles(n//2,a,b)


@lru_cache(None)
def table(m):
    if not m:
        return [],0
    a = [(D,D)]
    for j in range(int(log2(m))):
        a += angles(1<<j)
    mass = (2*m*m+1)//3
    h = []
    for j,z in enumerate(a,1):
        q = 2**((j&-j).bit_length()-1)
        w,t = table((q*q)//(4*m))
        h += w+[z]+w
        mass += 2*t
    return h,mass


def certificate(h):
    # Check continuously on [0,1] with integer outward rounding. Divide
    # 1-p^2-E by z(1-z); h[0]=1. Only a lower bound is needed.
    def ok(x,y):
        low,high,r = D,D,D
        for a,b in h[1:]:
            u,v = D-up(b*y,D),D-a*x//D
            if u>=0:
                r += a*u*low*(D-y)//D**3
            else:
                r += b*u*high*(D-x)//D**3
            if r < 0:
                return False
            low = low*max(u,-v,0)**2//(D*D)
            high = up(high*max(-u,v)**2,D*D)
        s = D
        for a,b in h[::-1]:
            s = up(s*max(up(b*y,D)-D,D-a*x//D),D)
            if s>5*D:
                return False
        return True
    stack = [(0,D)]
    count = 0
    while stack:
        x,y = stack.pop()
        if ok(x,y):
            count += 1
        else:
            assert y-x>1 and count<200000
            t = (x+y)//2
            stack.extend([(x,t),(t,y)])
    return count


def schedule_audit():
    z,c,t = sp.symbols("z c t")
    # Chebyshev factorization into the two child polynomials; c=cos(phi/2).
    assert sp.cancel((t+c)*(t-c)/(1-c**2)-(2*t**2-1-(2*c**2-1))/(1-(2*c**2-1)))==0
    audit = {}
    grid = np.linspace(0,1,8193)
    for m in (1,2,4,8,16,32,64):
        h,A = table(m)
        assert len(h)<=4*m and (2*m*m+1)<=3*A<=6*m*m
        assert sum(a for a,b in h)<=A*D<=sum(b for a,b in h)
        if m>=2:
            assert max(b for a,b in h)<=m*m*D//2
        for impl,ref in [(vg.he_jiang(m),h),(vg.nacc(m),angles(m))]:
            np.testing.assert_allclose(impl,[a/D for a,b in ref],rtol=3e-13)
        p = sp.Poly(sp.chebyshevt(m,1-2*z),z)
        assert p.eval(0)==1 and p.diff().eval(0)==-2*m*m
        if m>1:
            q = sp.Poly(sp.chebyshevt(m//2,1-2*z),z)
            assert p==2*q*q-1
        # A proper prefix consists of full left siblings of one path.
        def blocks(n,k,l=0,u=0):
            if k==0:
                return []
            if k==n:
                assert u<=0
                return angles(n,l,u)
            a,b = isqrt(D*(D+l)//2),isqrt(D*(D+u)//2)+1
            if k<=n//2:
                return blocks(n//2,k,-b,-a)
            return blocks(n//2,n//2,-b,-a)+blocks(n//2,k-n//2,a,b)
        assert all(blocks(m,k)==angles(m)[:k] for k in range(m+1))
        a = np.array(vg.nacc(m))
        P = np.cumprod(1-np.outer(a,grid),axis=0)
        np.testing.assert_allclose(P[-1],np.cos(m*np.arccos(1-2*grid)),atol=2e-10)
        assert np.max(abs(P))<1+1e-10
        assert m*m<=a[-1]<=2*m*m+1.e-10
        audit[m] = dict(length=len(h),mass=A,intervals=certificate(h))
    return audit


# Enclose the Schatten norm for every p in a rational interval, including infinity.
S = 10**9
def root(x,n):
    return int(sp.integer_nthroot(x,n)[0])


def lp(x,y,p,upper):
    if p is None:
        return max(x,y)
    a,b = p.numerator,p.denominator
    w = root(x**a,b)+root(y**a,b)+2*upper
    return root(w**b,a)+upper


def witness(h):
    steps = [(a*S//D,up(b*S,D)) for a,b in h]
    def bound(lo,hi):
        l = u = S//10
        v = w = S
        for a,b in steps:
            if l*u<=0 or v<=0:
                return -10**30
            q = a*lp(min(abs(l),abs(u)),v,hi,0)//S
            r = up(b*lp(max(abs(l),abs(u)),w,lo,1),S)
            l,u = (l-r,u-q) if l>0 else (l+q,u+r)
            v,w = v-up(r,1000),w-q//1000
        return max(0,l,-u)**2+1000*max(v,0)**2-S*S//100-1000*S*S
    cuts = [F(2**j) for j in range(8)]
    todo = list(zip(cuts,cuts[1:]+[None]))
    cert = []
    while todo:
        lo,hi = todo.pop()
        b = bound(lo,hi)
        if b>0:
            cert.append((str(lo),str(hi or "inf"),b))
        else:
            assert hi and lo.denominator<=4096
            mid = (lo+hi)/2
            todo.extend(((lo,mid),(mid,hi)))
    return dict(bins=len(cert),lower_bound_twice_growth=str(F(min(c[2] for c in cert),S*S)),
                cover=cert)


def algebra():
    # Coordinates and spectral actions, exact matrix and tensor tests.
    A,B = sp.Matrix([[2,1],[1,2]]),sp.diag(3,1)
    T = sp.kronecker_product(A,B)
    M = T*T
    Q = T.inv()
    H = sp.diag(1,2,3,4)
    x = sp.Matrix(sp.symbols("x:4"))
    f = (x.T*Q*H*Q*x)[0]/2+sum(v**3 for v in Q*x)/6
    assert (sp.hessian(f,x)-Q*(H+sp.diag(*(Q*x)))*Q).applyfunc(sp.simplify)==sp.zeros(4)
    assert Q*M*Q==sp.eye(4) and Q*Q==M.inv()
    s,d = sp.symbols("s d",positive=True)
    assert sp.limit(s**2/sp.sqrt(s*s+d),d,0)==s
    assert sp.limit(s/sp.sqrt(s*s+d),d,0)==1
    # B.1 bounds with c=2^-28.
    r = sp.sqrt(2)*sp.Rational(1,2**14)
    assert -1+(1+900*r)**2/2+r/4 < -sp.Rational(3,8)
    assert 1/(12*sp.sqrt(2)) < sp.Rational(1,16)
    assert 2*(1+F(201,100)*F(99,100))-F(1,100)*F(301,100)**2>F(201,100)**2
    # No-prefix example: use the sign-zero branch separately.
    X,Y,lam = sp.symbols("X Y lam",positive=True)
    change = ((Y-lam*X)**2-Y**2)/lam-X**2
    assert sp.expand(change-((lam-1)*X**2-2*X*Y))==0
    for y in (F(0),F(1,10000),F(1)):
        for t in (F(1,100),F(1,1000)):
            y1 = y-t if y else F(0)
            q0,q1,q2 = 1+y*y/t,y1*y1/t,((1-F(201,100)*t)*y1)**2/t
            assert q2<=q1<=q0 and q1-q0<=t-1-2*y
    # Symmetric dilation derivative at diag(2,1), delta=1.
    v = sp.Matrix([1,1,0,-2])
    J = sp.eye(4)/2+v*v.T/12
    g = sp.Matrix([2,0,0,1])
    phi = sp.Matrix([2/sp.sqrt(5),0,0,1/sp.sqrt(2)])
    a,b = phi[0]-phi[3],(phi[0]+phi[3])/3
    K = sp.diag(5**(-sp.Rational(3,2)),0,0,2**(-sp.Rational(3,2)))
    K[1,1]=K[2,2]=(a+b)/2
    K[1,2]=K[2,1]=(a-b)/2
    assert J*g==g/2 and (J*phi)[1].is_nonzero
    assert sp.simplify((J*K-K*J)[0,3]).is_nonzero
    def smooth(X):
        u,t,vh = np.linalg.svd(X)
        return (u*(t/np.hypot(t,1)))@vh
    X = np.diag([2.,1.])
    for i,E in enumerate(np.eye(4).reshape(4,2,2)):
        fd = (smooth(X+1e-5*E)-smooth(X-1e-5*E))/2e-5
        np.testing.assert_allclose(fd.ravel(),np.array(K[:,i],float).ravel(),atol=1.e-9)
    for h in (vg.he_jiang(4)[:5],np.array(vg.nacc(4))/2,vg.nacc(4)):
        for p in (None,1,2,np.inf):
            vals = np.array([.1,1000. if p else 0.])
            weights = np.array([1.,.001])
            q = vals**2@weights
            for z in h:
                grad = vals*weights
                vals -= z*np.sign(grad)*(np.linalg.norm(grad,ord=p) if p else 1.)
            assert vals**2@weights>q
    h = angles(4)
    return dict(F4_prefix=witness(table(4)[0][:5]),NACC=witness([(a//2,up(b,2)) for a,b in h]),
                raw_chebyshev=witness(h))


def noise():
    z = sp.Symbol("z")
    for steps in ([1,2,4-sp.sqrt(8),1,4+sp.sqrt(8),1],[1,3,5]):
        xi = sp.symbols("u:"+str(len(steps)))
        e = 0
        for h,x in zip(steps,xi):
            e = (1-h*z)*e-h*x
        weights = [-h*sp.prod(1-a*z for a in steps[i+1:]) for i,h in enumerate(steps)]
        assert sp.expand(e-sum(w*x for w,x in zip(weights,xi)))==0
        assert sp.expand(sum(sp.diff(e,x)**2 for x in xi)-sum(w*w for w in weights))==0
    for m in (2,4,8,16,32,64):
        for h in [vg.he_jiang(m),vg.nacc(m)]:
            v = np.linspace(0.,1.,2049)
            w = np.zeros_like(v)
            for a in h:
                w = (1-v*a)**2*w+a*a
            assert np.all(w>=0)
            if len(h)>m or m==2 and h[0]==1:
                assert np.max(w)<=100*m**4
            else:
                assert w[-1]>=m**4
    V = sp.Symbol("V")
    # Symbolic reset independent of all preceding impulses.
    unit = (1-1)**2*V+1
    assert unit==1 and (1-2)**2*unit+4==5
    parity = {}
    for k in range(13):
        m = 1<<k
        h = vg.he_jiang(m)
        if m>=4:
            tail = vg.he_jiang(m//4)
            assert h[-len(tail):]==tail
        v = 0.
        for a in h:
            v = (1-a)**2*v+a*a
        assert v==(5 if k%2 else 1)
        parity[m] = int(v)
    return dict(hj_unit_gain_squared=parity)


def decisions():
    def oracle(gs):
        stream = iter(gs)
        return lambda x: np.full_like(x,next(stream))
    cases = [(1.,[1.125,2.049,-20]),(1.,[1.125,67/32,-10]),
             (math.sqrt(12.548018546668489/6.5),[2.00008,-7.866593170389799,18.95564127244977])]
    for eps,gs in cases:
        for cls in (vg.HeJiangGD,vg.EpochSpectralHJ):
            r = cls(1,1/256 if eps==1 else 1/(300*eps),eps,mu=1).minimize(oracle(gs),[[1]],budget=3)
            h, = r.history
            assert h["clipped"] and h["spent"]==math.nextafter(h["cap"],0.)
            assert h["exhausted"] and h["failed"] and h["beta"]==.5
            assert h["rejected"]==cls.spectral==(r.x.item()==1)
    for gs in ([1.,2.072,.5,1.],[1.21875,2.1875,.4,.3]):
        r = vg.EpochSpectralNACC(1,1e-8,.01,mu=1,max_degree=4,hold_contractions=True).minimize(
            oracle(gs),[[0]],budget=4)
        h = r.history[0]
        assert h["clipped"] and h["spent"]==math.nextafter(h["cap"],0.)
        assert h["exhausted"] and not h["held"] and r.solves==2
    return dict(hj=6,nacc=2)


def raw_response():
    # c=cos(phi/2); normalization ratios of parent to left and right.
    c,T = sp.symbols("c T")
    assert sp.cancel((1-c*c)/(2*(1+c))*(T-c)/(1-c)-(T-c)/2)==0
    assert sp.cancel((1-c*c)/(2*(1-c))-(1+c)/2)==0
    rng = np.random.default_rng(20261231)
    out = {}
    for k in range(1,7):
        m = 2**k
        assert sp.chebyshevt(m,sp.Rational(1,2)) == -sp.Rational(1,2)
        out[m] = {}
        for label,h in (("HJ",vg.he_jiang(m)),("NACC",np.array(vg.nacc(m))/2)):
            sample = np.zeros(32768)
            weights = []
            prod = 1.
            for a in reversed(h):
                weights.append(.5*a*prod)
                prod *= 1-.5*a
            gain = np.linalg.norm(weights)
            for a in h:
                sample = (1-.5*a)*sample-.5*a*rng.standard_normal(len(sample))
            empirical = float(np.sqrt(np.mean(sample*sample)))
            assert abs(empirical/gain-1)<.04
            if label=="NACC":
                assert 2*m*m/np.pi**2*(1+np.pi**-4)**((k-1)/2)<=gain<=m**2.5
                for i,w in enumerate(weights[::-1]):
                    if i%2==1:
                        l = k-i.bit_count()
                        assert abs(w)>=2*m*m/np.pi**(2+2*l)
                    assert abs(w)<=.5*m*m+1.e-10
            out[m][label] = dict(gain=float(gain),empirical=empirical)
    return out


def ledger():
    src = ROOT/"evidence/benchmarks_c.json"
    b = json.loads(src.read_bytes())
    rows = b["rows"]
    audit(b)
    assert b["validation"]==[101,102] and b["evaluation"]==[201,202,203]
    assert b["grid"]==[.0625,.125,.25,.5,.75,1.,1.5,2.,3.,4.,6.,8.,12.,16.,24.,32.,64.]
    assert b["budget"]==81 and b["radius"]==1e30
    assert b["dataset_sha256"]=="f6d9e39f37dc45d327f6db33428ee58970ccceabb2535a5c179de35886b70443"
    methods = ["EuclideanGD","HeJiangGD","NACCGD","PolarMuon","NaivePolarVarStep",
               "IdentityHJRelative","FrozenHJAbsolute","EpochSpectralHJ","EpochSpectralNACC"]
    expected = {(t,k,n,0.,"plain") for t in ("factor","rosen","full","mini")
                for k in ([1] if t in ("full","mini") else [10,100,1000])
                for n in methods+(["AdamW"] if k==1 else [])}
    expected |= {("factor",100,"EpochSpectralHJ",v,p)
                 for v in [1e-6,1e-5,1e-4,1e-3,1e-2,1e-1] for p in ("guard","gate")}
    assert len(rows)==len(expected)*(len(b["grid"])*2+3)
    groups,stats = {},{}
    for r in rows:
        assert 1<=r["gradients"]<=81 and 0<=r["ms"]<float("inf")
        if r["ratio"] is not None:
            assert np.isclose(r["loss"]/r["initial"],r["ratio"],rtol=1.e-12,atol=0.)
        case = tuple(r[k] for k in ("task","k","method","sigma","policy"))
        groups.setdefault(case,[]).append(r)
        if r["stage"]=="test":
            assert r["gradients"]==81 or r["status"]!="budget"
            key = (str(r["sigma"])+":"+r["policy"]) if r["sigma"] else r["task"]+":"+r["method"]
            stats.setdefault(key,[]).append(r)
    assert set(groups)==expected and set(stats)==set(b["summary"]) and len(stats)==50
    for case,rr in groups.items():
        val = [r for r in rr if r["stage"]=="val"]
        test = [r for r in rr if r["stage"]=="test"]
        assert sorted((r["seed"],r["rate"]) for r in val)==[(i,a) for i in b["validation"] for a in b["grid"]]
        assert sorted(r["seed"] for r in test)==b["evaluation"]
        if case[3]:
            # Both noise policies use one pooled, validation-only choice per RMS.
            val = [r for p in ("guard","gate") for r in groups[(*case[:4],p)] if r["stage"]=="val"]
        def loss(a):
            return sum(min(1e100,r["ratio"] if r["ratio"] is not None else 1e100)
                       for r in val if r["rate"]==a)
        best = min(b["grid"],key=loss)
        assert best not in (b["grid"][0],b["grid"][-1])
        assert all(r["rate"]==best for r in test)
    for k,rr in stats.items():
        n = len(rr)
        def md(f):
            v = statistics.median(r[f] if r[f] is not None else float("inf") for r in rr)
            return v if np.isfinite(v) else None
        def total(f):
            return sum(r[f] for r in rr)
        values = dict(n=n,median_ratio=md("ratio"),median_ms=md("ms"),
                      mean_gradients=total("gradients")/n,mean_solves=total("solves")/n,
                      hits=sum(r["hit"] is not None for r in rr),median_loss=md("loss"),
                      median_acc=md("accuracy"),failures=sum(r["ratio"] is None for r in rr),
                      ascent=sum(r["peak"]>1.00001 for r in rr),
                      single=total("single")/max(1,total("epochs")),
                      retries=total("retries")/max(1,total("epochs")))
        assert values==b["summary"][k],(k,values,b["summary"][k])
    return b,hashlib.sha256(src.read_bytes()).hexdigest()


def tables(b):
    labels = {"EuclideanGD":"GD","HeJiangGD":"HJ abs.", "IdentityHJRelative":"HJ rel.","NACCGD":"NACC",
              "PolarMuon":"PolarMuon","NaivePolarVarStep":"Raw polar",
              "FrozenHJAbsolute":"Frozen HJ abs.", "EpochSpectralHJ":"Frozen HJ rel.","EpochSpectralNACC":"Frozen NACC","AdamW":"AdamW"}
    out = []
    for mlp in (False,True):
        header = (r"Method & Loss & Acc. & ms & Loss & Acc. & ms" if mlp else
                  r"Method & Ratio & SVD & ms & Up & Ratio & SVD & ms & Up")
        pair = ["full","mini"] if mlp else ["factor","rosen"]
        cap = ("Digits: full batch (left) and mini-batch (right). Medians of test cross-entropy, accuracy and training time." if mlp else
               "Factorization (left) and coupled Rosenbrock (right). Median terminal ratio, mean SVD count, median milliseconds and number of runs exceeding the initial loss.")
        top = (r"& \multicolumn{3}{c}{Full batch} & \multicolumn{3}{c}{Mini-batch}" if mlp else
               r"& \multicolumn{4}{c}{Factorization} & \multicolumn{4}{c}{Rosenbrock}")
        out.extend([r"\begin{table}[htbp]\centering\small",r"\caption{"+cap+"}",
                    r"\begin{tabular}{l"+("rrr" if mlp else "rrrr")+r"@{\quad}"+("rrr" if mlp else "rrrr")+"}",
                    r"\toprule",top+r"\\",header+r"\\ \midrule"])
        for method,label in labels.items():
            if not mlp and method=="AdamW":
                continue
            fields = [label]
            for task in pair:
                v = b["summary"][task+":"+method]
                if mlp:
                    fields.extend([format(v["median_loss"],".3f"),format(v["median_acc"],".3f"),
                                   format(v["median_ms"],".1f")])
                else:
                    fields.extend([format(v["median_ratio"],".4f"),format(v["mean_solves"],".1f"),
                                   format(v["median_ms"],".1f"),str(v["ascent"])])
            out.append(" & ".join(fields)+r"\\")
        out.extend([r"\bottomrule",r"\end{tabular}",r"\end{table}"])
    return "\n".join(out)


def narrative(b, paper):
    """Check empirical counts quoted outside the two generated tables."""
    val = [r for r in b["rows"] if r["stage"]=="val"]
    test = [r for r in b["rows"] if r["stage"]=="test"]
    assert all(r["status"] in ("budget","radius") for r in b["rows"])
    for cohort in (val,test):
        failures = sum(r["status"]=="radius" for r in cohort)
        assert f"${failures}/{len(cohort)}$" in paper
    early, = [r for r in test if r["status"]=="radius"]
    assert (early["task"],early["k"],early["method"],early["seed"],early["gradients"])==(
        "factor",10,"EpochSpectralNACC",201,21)
    for name in ("HeJiangGD","FrozenHJAbsolute"):
        rr = [r for r in test if r["method"]==name]
        assert len(rr)==24 and all(r["epochs"]==80 for r in rr)
    for task,field,winner in [("factor","median_ratio","NaivePolarVarStep"),
                             ("rosen","median_ratio","NaivePolarVarStep"),
                             ("full","median_loss","NaivePolarVarStep"),
                             ("mini","median_loss","PolarMuon")]:
        d = {k:v[field] for k,v in b["summary"].items() if k.startswith(task+":")}
        assert min(d,key=d.get)==task+":"+winner
    counts = {}
    for sigma in (1e-2,1e-1):
        for policy in ("guard","gate"):
            rr = [r for r in test if r["sigma"]==sigma and r["policy"]==policy]
            ratio = str(sum(r["single"] for r in rr))+"/"+str(sum(r["epochs"] for r in rr))
            assert "$"+ratio+"$" in paper
            counts[f"{sigma}:{policy}"] = ratio
    assert len({(r["task"],r["k"],r["method"],r["sigma"]) for r in test})==80
    return dict(validation=len(val),evaluation=len(test),single=counts)


def main():
    parser = argparse.ArgumentParser()
    for flag in ("write","check","tables"):
        parser.add_argument("--"+flag,action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    b,digest = ledger()
    table = tables(b)
    if args.tables:
        print(table)
        return
    t = ROOT/"paper/paper.tex"
    paper = t.read_text()
    actual = "\n".join(re.findall(r"\\begin\{table\}.*?\\end\{table\}",paper,re.S))
    assert paper.count(r"\begin{tabular")==paper.count(r"\begin{table")==2 and actual==table, "table mismatch"
    assert not re.search(r"\\(?:input|include)\{",paper)
    assert len(re.findall(r"& [0-9]",table))==9*8+10*6
    proof = dict(narrative=narrative(b,paper),ulp_clips=decisions(),coefficients=schedule_audit(),witness=algebra(),variance=noise(),response=raw_response(),
                 figures={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                          [ROOT/"paper/fig1_polar_obstruction_and_matrix.pdf",
                           ROOT/"paper/fig2_noise_boundary_and_ablation.pdf",ROOT/"benchmarks/varstep_chart.svg"]},
                 trial_count=len(b["rows"]),benchmarks_sha256=digest,tex_sha256=hashlib.sha256(t.read_bytes()).hexdigest(),
                 table_cells=len(re.findall(r"& [0-9]",table)),precision_bits=100)
    output = ROOT/"evidence/theory_c.json"
    if args.write:
        output.write_text(json.dumps(proof,indent=2)+"\n")
    if args.check:
        assert json.loads(output.read_text())==json.loads(json.dumps(proof)),"certificate stale"
    print("PASS",proof["trial_count"],"trials;",proof["table_cells"],"table cells; m=1..64 dyadic;",
          "interval cover sizes",{k:v["bins"] for k,v in proof["witness"].items()})
    print("Scope: finite interval, algebra and data checks; analytic proof relies on cited Euclidean lemmas.")


if __name__=="__main__":
    main()
