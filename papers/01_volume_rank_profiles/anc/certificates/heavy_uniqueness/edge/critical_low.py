"""Specialization of critical_grid to the lower multiplier strip."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib,subprocess as sp,sys,shlex
from critical_grid import (compile_it, start, solve, gdata, crit, cder)
import numpy as np
if not __debug__:raise RuntimeError("assertions required")
def change(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)
def adapt(s):
    for a,b in [
        ("z.lo()>.01","z.lo()>.0025"),
        ("D.lo()>.1","D.lo()>.011"),
        ("m.lo()>.28","m.lo()>.038"),
        ("C.upper()<.46*m.lo()*(B-a.hi())*(B-a.hi())","(C.lo()>0||C.upper()<.46*m.lo()*(B-a.hi())*(B-a.hi()))"),
        ("A p=x[5],m=x[4],aa=","A p=x[5],aa="),
        ("KX=42","KX=66"),
        ("(c[4]-19./64)*128","(c[4]-5./128)*256"),
        ("i,true,128","i,true,256"),
        ("i>=19&&i<40","i>=5&&i<38"),
        ("i/64.,(i+1)/64.","i/128.,(i+1)/128."),
    ]:s=change(s,a,b)
    i=s.index(" need(Q.am>")
    j=s.index("// Numerical predictors",i)
    return s[:i]+""" Q.k0=-K.hi();
 need(Q.am>1.01 && Q.xp>.035 && Q.k0>.65,17);
}
"""+s[j:]
def seeds():
    grid=[]
    for i in range(67):
        m=(10+i)/256
        X=start(m)
        for j in range(129):
            if j:X=solve(X,m,(j/128)**2,66)
            grid.append(" ".join("%.18g"%v for v in X))
    return "\n".join(grid)+"\n"
def diagnose(f,g):
    from critical_grid import audit
    rng=np.random.default_rng(64078)
    rows=[];refs=[]
    for m in [5/128,.045,.067,.1,.158,.18,.196,.23,.29,19/64]:
        X=start(m)
        for p in np.r_[.005,.02,.038,.059,np.linspace(.08,1,25)]:
            X=solve(X,m,p,68)
            v=np.r_[X,m,p];h=1e-20
            J=np.array([crit(y[:4],y[4],y[5],74).imag/h for y in v+1j*h*np.eye(6)]).T
            u=-np.linalg.solve(J[:4,:4],J[:4,4:])
            dm=4.e-5;dp=.00012*(p+.04)
            rows.append(" ".join(str(z) for z in [0,1e-5,dm,dp,*v,*u.ravel()]))
            vv=[]
            for a,b in ([0,0],[-1,1],[1,-1],rng.uniform(-1,1,2)):
                M=m+a*dm;P=p+b*dp
                if M<5/128 or M>19/64 or P>1:continue
                r=cder(solve(X,M,P,75),M,P,75)
                assert r["error"]<1.e-7 and r["K"]<-.65
                vv.append([r[k]for k in "A E K Am Ap Kp Xp A ep".split()])
            refs.append(np.array(vv))
    audit(f,g,("\n".join(rows)+"\n",refs))
    count=bad=0
    for m in (.0002,.001,.004,.01,.02,.03,5/128):
        X=start(m)
        q=m**.5
        bound=(4*q+24*m)/(8*(1-q)**5)+2*m/(8*(1-q)**7)
        for p in np.r_[.01,np.linspace(.02,1,47)]:
            X=solve(X,m,p,70)
            r=cder(X,m,p,70)
            assert r["K"]<-.12 and r["E"]<.157
            assert 0<=p*r["ep"]<=bound<.72
            assert r["z"]>0 and r["D"]<=q*r["a"]<=q/(1-q)**2
            bad+=r["a"]>(1-q)**2
            count+=1
    print("small multiplier probes",count,"reversed denominator fails",bad)
    assert bad==count
def main():
    path=Path(__file__).resolve().with_name("critical_grid.cpp")
    orig=path.read_bytes()
    assert hashlib.sha256(orig).hexdigest()=="db817d8303ec59f09f073a83507fc9b4d1d4407971fd8b434f7bae2947bbf0ad"
    with TemporaryDirectory(dir=path.parent) as base:
        f=Path(base)/'low'
        s=f.with_suffix(".cpp");s.write_text(adapt(orig.decode()))
        b=s.read_bytes();print(s,b.splitlines()[0],len(b),hashlib.sha256(b).hexdigest())
        compile_it(s,f)
        g=gdata()
        diagnose(f,g)
        cmd=[str(f),*(sys.argv[1:] or map(str,range(5,38)))]
        print(shlex.join(cmd),flush=True)
        data=g+seeds()
        print("predictor input",hashlib.sha256(data.encode()).hexdigest(),flush=True)
        p=sp.run(cmd,input=data,text=True)
        print("cover exit",p.returncode)
        assert not p.returncode
    assert orig==path.read_bytes()
if __name__=="__main__":main()
