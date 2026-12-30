"""Verify the dimension selector in critical_grid.cpp, in isolation.
Exact input rule check, independent floating probes, then interval replay.
Run from any directory with Python and the existing scipy + mpmath venv.
"""
from fractions import Fraction as Q
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import shlex
import subprocess as sp
import struct
import sys
from mpmath import mp
from functools import lru_cache
import numpy as np
from scipy.special import roots_legendre
from scipy.optimize import root,brentq
from numpy import exp,expm1,log,log1p,sqrt
if not __debug__: raise RuntimeError("assertions required")
@lru_cache(None)
def nodes(n):
 x,w=roots_legendre(n)
 return (x+1)/2,w/2
def crit(X,m,p,n=42):
 # variables first slope z, mean a, Delta, tau=L p
 z,a,D,u=X
 q=sqrt(m);h=1-q
 x,w=nodes(n)
 L=u/p
 r=L if np.real(h*L)<100 else 100/h
 t=r*x
 U=z*expm1(p*t)
 j=log1p(U)/p
 zz=(z+U)/(1+U)
 F=U/(1+U)/p
 W=r*w*exp(j-t)
 Z=W.sum()
 C=1+D**2-m*a*a
 G=1+j-D
 R=G*G-C-m*(t-a)**2
 J=log1p(z*expm1(u))
 end=(J+(1-D)*p)**2-m*(u-a*p)**2-p*p*C
 if np.real(h*L)<100:
   s=((np.array([0,1,4,12,29,69,125])[:-1,None]+np.array([1,3,8,17,40,56])[:,None]*x)/h).ravel()
   v=L-a+s
   Rt=sqrt(C+m*v*v)
   l=w.reshape(1,-1)*np.array([1,3,8,17,40,56])[:,None]/h
   V=l.ravel()*exp(D-1+Rt-L-s)
   Z+=V.sum();dt=V@v;da=V@(v*v);dj=V@(Rt-1)
 else:dt=da=dj=0
 a1=(W@(t-a)+dt)/Z
 A=(W@(t-a)**2+da)/Z
 dd=(W@(j-D)+dj)/Z
 E=m*a*a-D*D
 ep=-W@(R*(zz*t-j))/(p*Z)
 K=E-1-m+p*ep
 rows=[(W@R)/Z,(W@(F*R))/(a*Z*z),a1,end/u**2]
 return np.array([*rows,A,E,K,dd,ep])
def start(m):
 q=sqrt(m)
 return np.array([m,1/(1-m),m/(1-m),
 brentq(lambda u:log1p(m*expm1(u))/u-q,.01,20.)])
def cder(X,m,p,n=52):
 g=np.array([*X,m,p],float)
 h=2.e-20
 J=np.array([crit(u[:4],u[4],u[5],n).imag/h for u in g+1j*h*np.eye(6)]).T
 rows=crit(X,m,p,n)
 v=-np.linalg.solve(J[:4,:4],J[:4,4:])
 Y=J[:,4:]+J[:,:4]@v
 A,E,K,dd,ep=rows[4:]
 Am,Ap=Y[4]; Em,Ep=Y[5]; Km,Kp=Y[6]
 Xm=p*Am;Xp=(A-1)+p*Ap
 H=Xp**2-Xm*Kp
 err=max(np.max(abs(rows[:4])),abs(dd),abs(Ep-ep),abs(Em-A),abs(Km-Xp))
 return dict(d=1/p,z=X[0],a=X[1],D=X[2],u=X[3],m=m,p=p,A=A,x=p*(A-1),E=E,ep=ep,K=K,H=H,scale=H/Xp**2,Ap=Ap,Am=Am,Xp=Xp,Kp=Kp,error=err)
def solve(X,m,p,n=54):
 f=lambda y:crit(y,m,p,n)[:4]
 ans=root(f,X,tol=2.e-12)
 err=max(abs(f(ans.x)))
 z,a,D,u=ans.x
 if not (err<1.e-7 and 0<z<1 and 1<a and D>0 and u>2*a*p):
    raise ArithmeticError((X,m,p,n,ans.x,err))
 return ans.x

def lattice():
 # Polynomial interpolation is only an initial guess.
 grid=[]
 for i in range(43):
    m=19/64+i/128
    X=start(m)
    for j in range(129):
       if j:X=solve(X,m,(j/128)**2,66)
       grid.append(" ".join("%.18g"%v for v in X))
 return "\n".join(grid)+"\n"
def leg(x):
 a,b=Q(1),x
 for n in range(1,40):
    a,b=b,((2*n+1)*x*b-n*a)/(n+1)
 return a,b
def gdata():
 mp.dps=92
 data=list(zip(*mp.gauss_quadrature(40,"legendre")))
 def bits(v):return struct.unpack("=Q",struct.pack("=d",float(v)))[0]
 last=Q(-1);out=[]
 q=Q(1,2**208)
 for x,w in data:
    a=Q(int(mp.nint(x*2**208)),2**208)
    y=Q(float((x+1)/2));wt=Q(float(w/2))
    assert last<a-q<a+q<1 and leg(a-q)[1]*leg(a+q)[1]<0
    last=a+q
    assert abs((a+1)/2-y)+q/2 < Q(1,2**54)
    # |P'_j|<=5**j on [-1,1] follows from the three-term recurrence
    # applied also to its derivative, bounding |P_j| by 3**j.
    z=abs(leg(a)[0]);e=5**40*q
    assert z>e and 1-a*a>3*q
    u=(1-a*a-3*q)/(40*(z+e))**2
    v=(1-a*a+3*q)/(40*(z-e))**2
    assert wt-Q(1,2**57)<u<v<wt+Q(1,2**57)
    out.append(f"{bits(y)} {bits(wt)}")
 assert len(out)==40
 return "\n".join(out)+"\n"

def compile_it(src,f):
 cmd=["c++","-std=c++20","-O3","-Wall","-Wextra","-Wshadow","-Werror",
      "-pedantic","-fno-fast-math","-ffp-contract=off",str(src),"-o",str(f)]
 print(shlex.join(cmd),flush=True)
 p=sp.run(cmd,capture_output=True,text=True)
 if p.returncode or p.stdout or p.stderr:
    raise RuntimeError((p.returncode,p.stdout,p.stderr))
 b=f.read_bytes()
 print("compiler exit 0 empty streams; executable",b[:4],len(b),hashlib.sha256(b).hexdigest(),flush=True)
def independent(n=75):
 rows=[];expected=[]
 gen=np.random.default_rng(287451)
 for m in (19/64,.33,.41,.493,.5,.56,.599,.621,.625):
    X=start(m)
    for p in np.r_[.003,.009,.017,.03,.045,.065,np.linspace(.088,1,21)]:
        X=solve(X,m,p,n)
        g=np.r_[X,m,p]
        J=np.array([crit(u[:4],u[4],u[5],n).imag/1e-20 for u in g+1j*1.e-20*np.eye(6)]).T
        dX=-np.linalg.solve(J[:4,:4],J[:4,4:])
        dm,dp=.00011,.00016*(p+.04)
        v=[0,1.5e-5,dm,dp,*g,*dX.ravel()]
        rows.append(" ".join(str(h)for h in v))
        refs=[]
        for u in ([0,0],[-1,1],[1,-1],gen.uniform(-1,1,2)):
            # Outside the physical p interval at either end, probe only the inner side.
            a=m+u[0]*dm;b=p+u[1]*dp
            if b>1 or a<19/64 or a>.625: continue
            t=cder(solve(X,a,b,n),a,b,n)
            assert t["error"]<2.e-7
            refs.append([t[k]for k in "A E K Am Ap Kp Xp A ep".split()])
        expected.append(np.array(refs))
 return "\n".join(rows)+"\n",expected
def audit(f,g,triples,bad=False):
 rows,vs=triples
 cmd=[str(f),"audit"];print(shlex.join(cmd),flush=True)
 p=sp.run(cmd,input=g+rows,text=True,capture_output=True)
 if p.returncode or p.stderr: raise RuntimeError((p.returncode,p.stderr))
 Y=np.array([v.split()for v in p.stdout.splitlines()],float)
 assert Y.shape==(len(vs),29)
 excluded=0;trials=0;error=0.;wrong=0
 for row,refs in zip(Y,vs):
    if row[0]:
       if bad: excluded+=1;continue
       raise RuntimeError(("normal control rejected",row[:2],refs[0]))
    a=row[2:].reshape(-1,3)
    e=np.max(abs(a[:,0]-refs[0])/(1+abs(refs[0])))
    if bad:
        excluded+=e>1e-6
        continue
    error=max(error,e)
    assert np.all(abs(a[:,0]-refs)<=a[:,1]+1.e-7*(1+abs(refs)))
    assert e<2.e-7
    trials+=len(refs)
    wrong+=abs(a[5,0]+a[-1,0]-refs[0,5])>a[5,1]+1.e-6
 if bad:
    assert excluded==len(vs)
    print("audit exit 0 stderr empty; derivative mutant detected",excluded)
 else:
    print("audit exit 0 stderr empty; checks",trials*9,"normalized discrepancy",error,
          "program rows",len(Y),"Kp+ell_p rejected",wrong)
    assert wrong>100

def cover(f,g,slabs):
 cmd=[str(f),*map(str,slabs)]
 table=g+lattice()
 print(shlex.join(cmd),"grid hash",hashlib.sha256(table.encode()).hexdigest(),flush=True)
 p=sp.run(cmd,input=table,text=True)
 print("cover exit",p.returncode,flush=True)
 assert p.returncode==0
def main():
 src=Path(__file__).resolve().with_suffix(".cpp")
 raw=src.read_bytes()
 g=gdata()
 print("40 exact sign and weight checks; GL table",hashlib.sha256(g.encode()).hexdigest())
 triples=independent()
 with TemporaryDirectory(dir=src.parent,prefix="cgrid_") as base:
    rootp=Path(base)
    f=rootp/"verify"
    mutant=rootp/"mutant.cpp"
    key=b"y*(t*t*Z*(1-Z)-Jp)"
    assert raw.count(key)==1
    mutant.write_bytes(raw.replace(key,b"y*(t*t*Z*(1-Z))"))
    payload=mutant.read_bytes()
    print("mutant",payload.splitlines()[0],len(payload),hashlib.sha256(payload).hexdigest())
    compile_it(mutant,f)
    audit(f,g,triples,True)
    compile_it(src,f)
    audit(f,g,triples)
    if len(sys.argv)==1:cover(f,g,range(19,40))
    elif sys.argv[1:]!=["--audit"]:cover(f,g,[int(i)for i in sys.argv[1:]])
 assert src.read_bytes()==raw
if __name__=="__main__":main()
