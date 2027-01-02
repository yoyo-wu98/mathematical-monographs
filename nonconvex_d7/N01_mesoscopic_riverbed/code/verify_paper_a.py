#!/usr/bin/env python3
"""Exact K=25 witnesses and upper certificates. SciPy is a cross-check only."""
import argparse, ast, copy, hashlib, importlib.util, json, os, re, subprocess, sys, tempfile
from pathlib import Path
from fractions import Fraction as Q
import sympy as sp
import xml.etree.ElementTree as ET
import audit_paper_a as publication
from scipy.optimize import linprog
ROOT=Path(__file__).resolve().parents[1]
CERT=ROOT/'evidence/certificate_a.json'
K=25

def lp(n,a,K):
    # Rows are b + Mx >= 0. First K variables t, then K variables u.
    out={}
    for i in range(K):
        for key,b,x,y,u,v in [
            ('D',1,0,1,-1,0), ('W',0,-2*a-Q(1,n),a,1,0),
            ('C',0,-n*a,-1,1,n-1), ('N',0,-Q(1,n),0,1,-1)]:
            if key in ('N','C') and i==K-1: continue
            row={i:Q(x),K+i:Q(u)}
            if i+1<K: row.update({i+1:Q(y),K+i+1:Q(v)})
            out[key+str(i)]={j:c for j,c in row.items() if c}
            if b: out[key+str(i)][-1]=Q(b)
    return out

def simplex(rows,k):
    # Sparse dictionary, -1 indexes the constant. Bland's rule.
    B={2*k+i:row.copy() for i,row in enumerate(rows.values())}
    obj={0:Q(1)}
    for step in range(10000):
        e=min((j for j,c in obj.items() if j>=0 and c>0),default=None)
        if e is None:
            sol=[B.get(i,{}).get(-1,Q(0)) for i in range(2*k)]
            dual={key:-obj.get(i+2*k,Q(0)) for i,key in enumerate(rows)}
            return sol,dual
        _,l=min((-r.get(-1,0)/r[e],i) for i,r in B.items() if r.get(e,0)<0)
        line=B.pop(l)
        w=-1/line.pop(e)
        line[l]=Q(-1)
        line={i:v*w for i,v in line.items()}
        for r in [obj,*B.values()]:
            if e not in r: continue
            z=r.pop(e)
            for i,v in line.items():
                tmp=r.get(i,0)+z*v
                if tmp:r[i]=tmp
                else:r.pop(i,None)
        B[e]=line
    raise ArithmeticError('pivot limit')

def hit_residuals(n,a,x,y,u,s):
    return n*(s-a*y)-y, u+(n-1)*s-n*a*x-y


def margins(n,a,t,u,v):
    # Independent checks of all normalized constraints, including the terminal case.
    k=len(u)
    out={}
    for i in range(k):
        x,y=t[i:i+2]; r,p=u[i],v[i]
        s=u[i+1] if i+1<k else p
        pre,connection=hit_residuals(n,a,x,y,r,s)
        for key,w in dict(order=x-y,duration=1+y-r,radius=r-p,width=p-a*x,
                          wall=p-2*a*x+a*y,stage=n*(r-p)-x,
                          pre=pre,connection=connection).items():
            out[key+str(i)]=w
        if i+1<k:out['nest'+str(i)]=p-s
    return out

def need(ok,msg):
    if not ok: raise ValueError(msg)

def check_original(n,a,x,r,p,strict):
    """Unshifted variables. Never infer feasibility from the optimizing matrix."""
    h=x[-1]
    need(len(r)==len(p)==K and len(x)==K+1 and x[0]==1 and h>0,'shape/root/leaf')
    sl=[h]
    for i,(X,Y,R,P) in enumerate(zip(x,x[1:],r,p)):
        sig=r[i+1] if i+1<K else P
        need(P>=sig,'containment')
        sl.extend([X-Y,Y-R,R-P,P-a*X,P+a*Y-2*a*X,
                   n*(R-P)-X+h,n*(sig-a*Y)-Y+h,
                   R+(n-1)*sig-n*a*X-Y+h])
    need(min(sl)>0 if strict else min(sl)>=0,'invalid margin')
    return min(sl)

def physical(a,t,u,v):
    h=1/(1+(1-a)*t[0])
    return ([h*(1+(1-a)*z) for z in t],
            [h*(a+(1-a)*z) for z in u],
            [h*(a+(1-a)*z) for z in v])

def interior(n,t,u,v):
    z=[Q(1,100*n*4**i) for i in range(K)]+[Q(0)]
    weight=Q(1,10**9)
    def mix(L,c):return [(1-weight)*x+weight*c*y for x,y in zip(L,z)]
    return mix(t,1),mix(u,4),mix(v,3)

def check_dual(rows,dual,opt):
    need(set(rows)==set(dual) and min(dual.values())>=0,'dual sign or support')
    for j in range(-1,2*K):
        total=sum(row.get(j,0)*dual[k] for k,row in rows.items())
        need(total==(opt if j==-1 else -int(j==0)),'dual coefficient '+str(j))

def cross(rows,opt):
    M=[[-float(r.get(j,0)) for j in range(2*K)] for r in rows.values()]
    rhs=[float(r.get(-1,0)) for r in rows.values()]
    z=linprog([-1]+[0]*(2*K-1),M,rhs,method='highs')
    need(z.success and abs(z.fun+float(opt))<1e-6*(1+float(opt)),'SciPy diagnostic')

def lower(x):
    k=x*10**6
    m=(k.numerator-1)//k.denominator
    return '%d.%06d'%divmod(m,10**6)

def zero(f):
    need(sp.cancel(f)==0,'symbolic: '+str(f))

def identities():
    l,c,n,a,b=sp.symbols('l c n a b',positive=True)
    A=sp.Symbol('A',positive=True)
    root=(3*A+1-sp.sqrt(A**2+6*A+1))/(2*A)
    zero(A*(2-root)*(1-root)-root)
    sub={n:1/(c*(1-l)),a:c*l/(2-l)}
    for expr in (c-1/n-a*(2-l),1-a+c-l-(1/n+(1+a)*(1-l)),
                 c+(n-1)*c*l-n*a-l-(1-l)*(c-l/(2-l)),
                 1/n+c*l-c):
        zero(expr.subs(sub))
    zero((1-l**2/(2-l))/(l*(1-l))-(2+l)/(l*(2-l)))
    zero(3*l*(2-l)-(2+l)-(3*l-2)*(1-l))
    # backward duration recursion and line shift
    H,B,T,U=sp.symbols('H B T U')
    slope=1/(n*(1-b))
    zero(slope*n*(1+T-(b*T-B))-(B+b)/(1-b)-(1+T))
    zero((1+(1-c)/(c-l))/(c*(1-l))-1/(c*(c-l)))
    # Eliminate y using the two row weights at arbitrary scale.
    x,y=sp.symbols('x y')
    W=x/n+a*(2*x-y); N=x/n+c*y
    zero(((c*W+a*N)/(a+c)-c*x).subs(sub))
    zero((((c-1)*(W-y)+(a+1)*(N-y))/(a+c)-(c-l)*x).subs(sub))
    # Independent shift audit: the stage and connection rows have no constant.
    h,u,v,s=sp.symbols('h u v s')
    H=(1-a)*h
    X,Y=h+H*x,h+H*y
    R,P,S=a*h+H*u,a*h+H*v,a*h+H*s
    for raw,scaled in [(Y-R,1+y-u),(P-2*a*X+a*Y,v-2*a*x+a*y),
                       (n*(R-P)-X+h,n*(u-v)-x),(n*(S-a*Y)-Y+h,n*(s-a*y)-y),
                       (R+(n-1)*S-n*a*X-Y+h,u+(n-1)*s-n*a*x-y)]:
        zero(raw-H*scaled)
    # Uniform three-step idealized dual (v replaced by next u).
    t=sp.symbols('t0:4');u=sp.symbols('u0:4')
    D=[1+t[i+1]-u[i] for i in range(3)]
    N=[u[i]-u[i+1]-t[i]/5 for i in range(3)]
    C=[u[i]+4*u[i+1]-5*t[i]/2-t[i+1] for i in (1,2)]
    weights=[445,1205,350,445,1600,1400,50,350]
    zero(sum(q*v for q,v in zip(weights,D+N+C))-2000+89*t[0])
    zero(sp.Rational(2000,89)/(1+sp.Rational(1000,89))-sp.Rational(2000,1089))
    # Theorem 4: g(x)=1+sin x is bounded below, nonquadratic and C^{2,1}.
    # Its Hessian has seminorm one (derivative bounded by one, attained at 0).
    x,y,k=sp.symbols('x y k',real=True)
    m,L,Delta,M,A,S,r,eps,c0,c1,c2,C2,C3=sp.symbols(
        'm L Delta M A S r eps c0 c1 c2 C2 C3',positive=True)
    G=1+sp.sin(x)
    F=m*G.subs(x,L*x)+k
    def gap(f,minimum):
        return f.subs(x,0)-f.subs(x,minimum)
    def quotient(f):
        hess=sp.diff(f,x,2)
        return (hess-hess.subs(x,y))/(x-y)
    raw=quotient(G).subs({x:L*x,y:L*y},simultaneous=True)
    zero(quotient(F)-m*L**3*raw)
    zero(sp.limit(quotient(F).subs(y,0),x,0)+m*L**3)  # sharp, nonzero
    zero(sp.diff(F,x)-m*L*sp.diff(G,x).subs(x,L*x))
    zero(gap(F,-sp.pi/(2*L))-m*gap(G,-sp.pi/2))
    zero(gap(F,-sp.pi/(2*L))-m)
    remainder=sp.integrate((r-y)*M*y,(y,0,r))
    zero(remainder-M*r**3/6)
    lower_M=sp.solve(remainder.subs(r,C2*A/c2)-c1*A,M)[0]
    zero(lower_M-6*c1*(c2/C2)**3/A**2)
    # Tight gap and Hessian normalizations; derive, rather than assume, the power.
    m0=1/Delta
    L0=(1/(m0*M))**sp.Rational(1,3)
    budget=(m0*L0)**3
    zero(budget-1/(Delta**2*M))
    ceiling=budget.subs({Delta:c0*S,M:lower_M})
    C=C3**sp.Rational(3,2)*(C2/c2)**sp.Rational(3,2)/(c0*sp.sqrt(6*c1))
    zero(sp.sqrt(ceiling*(S/A)**2/(eps/C3)**3)-C*eps**(-sp.Rational(3,2)))
    amp=sp.Symbol('C_amp',positive=True)
    zero(sp.solve((amp*A/r+M*r**2/6-c2/2).subs(r,4*amp*A/c2),M)[0]
         -3*c2**3/(32*amp**2*A**2))
    # Profile derivatives in the active set.
    z,q=sp.symbols('z q',positive=True)
    V=q-(q-z)**3/q**2
    zero(sp.diff(V,q)-(z/q)**2*(3-2*z/q))
    zero(sp.diff(V,z)-3*(1-z/q)**2)
    vec=sp.Matrix([-z/q,1])
    for f in sp.hessian(V,(q,z))+6*(1-z/q)/q*vec*vec.T:zero(f)
    return dict(ideal_weights=weights,ideal_T='2000/89',ideal_exponent='2000/1089',
                identities=['shift audit','tail dual','quadratic','tail','duration recursion','connection','threshold',
                            'ideal dual','Taylor integral','isotropic scaling','profile'])

def formula(n,a):
    a=sp.Rational(a.numerator,a.denominator); A=n*a
    l=(3*A+1-sp.sqrt(A*A+6*A+1))/(2*A)
    c=sp.simplify(1/sp.Integer(n)+a*(2-l))
    g=sp.simplify(c-l); B=c; prod=sp.Integer(1);J=0
    need(bool(0<l) and bool(l<1),'lambda')
    geometric=sp.radsimp(1/(1-a+g))
    zero(geometric-n/(1+n*(1+a)*(1-l)))
    if g>0:
        need(bool(c>l/(2-l)),'connection')
        while B<1:
            prod*=B; J+=1; B=sp.simplify(1/(n*(1-B)))
        if J:
            fprev,fnow=sp.Integer(1),1-c
            for _ in range(J-1):fprev,fnow=fnow,fnow-fprev/n
            need(bool(fnow>0) and bool(fnow-fprev/n<=0),'prefix threshold')
            zero(prod-c/(n**(J-1)*fprev))
        limit=sp.radsimp(1/(1-a+prod*g))
        need(bool(geometric>sp.Rational(n,3)),'comparison')
    else:
        limit=1/(1-a); J=None
        need(bool((n-1)*l*l>n*a),'capped connection')
    if a==sp.Rational(1,2) and n in (3,4,5):
        zero(geometric-{3:sp.Rational(6,5),4:(7+3*sp.sqrt(17))/13,
                        5:(85+15*sp.sqrt(89))/128}[n])
        zero(limit-{3:sp.Rational(6,5),4:(25+sp.sqrt(17))/19,
                    5:(695+15*sp.sqrt(89))/463}[n])
    return dict(lam=str(l),c=str(c),prefix=J,phi_formal=str(geometric),
                phi_plus=str(limit)),limit

def digest(rows):
    return hashlib.sha256(json.dumps(rows,sort_keys=True,default=str).encode()).hexdigest()

def one(n,b):
    a=Q(b,1+b)
    rows=lp(n,a,K)
    sol,dual=simplex(rows,K)
    t,u=sol[:K]+[Q(0)],sol[K:];v=[r-x/n for x,r in zip(t,u)]
    check_dual(rows,dual,t[0]);cross(rows,t[0])
    need(min(margins(n,a,t,u,v).values())>=0,'shifted primal')
    check_original(n,a,*physical(a,t,u,v),False)
    x,r,p=physical(a,*interior(n,t,u,v))
    slack=check_original(n,a,x,r,p,True)
    P=(1-x[-1])/(1-a);opt=t[0]/(1+(1-a)*t[0])
    f,lim=formula(n,a)
    need(P<opt and bool(sp.Rational(opt.numerator,opt.denominator)<=lim),'limit')
    thresholds={(1,4):'1.531',(1,5):'1.804',(2,6):'2.205',(2,7):'2.508',(2,8):'2.79'}
    need(P>Q(thresholds.get((b,n),'0')),'target')
    if b==1 and n in [4,5]:need(P>Q(2*n,n+2),'cube separation')
    return dict(d=n+1,beta=str(Q(1,b)),matrix_sha256=digest(rows),
                closed=dict(t=t,u=u,v=v,T=t[0],exponent=opt),dual=dual,
                strict=dict(x=x,r=r,p=p,slack=slack,exponent=P),
                display=dict(strict_floor=lower(P),closed_floor=lower(opt)),
                formula=f,cube=Q((b+1)*n*b,n*b+b+1),
                zls=min(Q(n,3),Q(b+1)) if n>=6 else None)

def build():
    # Exercise multiple relaxed rows and threshold cases beyond the table.
    need(formula(6,Q(11,20))[0]['prefix']==2,'two-row prefix')
    for num,den,last in [(1,2,6),(2,3,9),(3,4,12)]:
        a=sp.Rational(num,den); L=(sp.sqrt(a*a+8*a)-a)/2
        need(bool(last-1<1/(L*(1-L))) and bool(1/(L*(1-L))<=last),'threshold')
    data=dict(format=1,K=K,symbolic=identities(),
              cases=[one(n,b) for b in [1,2,3] for n in range(2,10)])
    return json.loads(json.dumps(data,default=str))

BETAS=('1','1/2','1/3')
DOMAIN={(d,b) for d in range(3,11) for b in BETAS}
TEX=ROOT/'paper/paper.tex'


def independent_matrix(n,a):
    """Recover the rows from affine differences, independently of lp()."""
    def evaluate(point):
        t=point[:K]+[Q(0)]
        u=point[K:]
        slacks={}
        for i in range(K):
            v=u[i]-t[i]/n
            slacks[f'D{i}']=1+t[i+1]-u[i]
            slacks[f'W{i}']=v-a*(2*t[i]-t[i+1])
            if i+1<K:
                slacks[f'N{i}']=v-u[i+1]
                slacks[f'C{i}']=u[i]+(n-1)*u[i+1]-n*a*t[i]-t[i+1]
        return slacks
    origin=[Q(0)]*(2*K)
    const=evaluate(origin)
    rows={k:({-1:w} if w else {}) for k,w in const.items()}
    for j in range(2*K):
        point=origin.copy()
        point[j]=Q(1)
        for k,w in evaluate(point).items():
            if w!=const[k]:rows[k][j]=w-const[k]
    return rows


def algebraic(value):
    """Read only integer radical expressions; do not evaluate Python from JSON."""
    def parse(z):
        if isinstance(z,ast.Constant) and type(z.value) is int:
            return sp.Integer(z.value)
        if isinstance(z,ast.Call) and isinstance(z.func,ast.Name) and z.func.id=='sqrt' \
                and len(z.args)==1 and not z.keywords:
            return sp.sqrt(parse(z.args[0]))
        if isinstance(z,ast.BinOp):
            a,b=parse(z.left),parse(z.right)
            if isinstance(z.op,ast.Add):return a+b
            if isinstance(z.op,ast.Sub):return a-b
            if isinstance(z.op,ast.Mult):return a*b
            if isinstance(z.op,ast.Div) and b!=0:return a/b
        raise ValueError('invalid radical expression')
    return parse(ast.parse(value,mode='eval').body)


def independent_limits(n,a):
    """Solve for c first; prepend (T,U) pairs until T stops growing."""
    a=sp.Rational(a.numerator,a.denominator)
    b=1-a
    w=a+sp.Rational(1,n)
    c=(w+sp.sqrt(w*w+4*a/n))/2  # c^2-(a+1/n)c-a/n=0
    lam=sp.radsimp(1-1/(n*c))
    phi=sp.radsimp(n/(1+n*(1+a)*(1-lam)))
    L=(sp.sqrt(a*a+8*a)-a)/2
    if n*L*(1-L)>=1:
        need(bool(c<=lam),'saturation sign')
        J,limit=None,1/b
    else:
        need(bool(c>lam),'tail sign')
        T=sp.radsimp(1/(c-lam))
        U=sp.expand(c*T)
        J=0
        while True:
            new=sp.expand(n*(1+T-U))
            if new<=T:break
            T,U=new,1+T
            J+=1
        limit=sp.radsimp(T/(1+b*T))
        need(bool(phi>sp.Rational(n,3)) and bool(limit>=phi),'subcritical comparison')
    return dict(lam=lam,c=c,phi_formal=phi,prefix=J,phi_plus=limit)


def directed(text,value):
    need(isinstance(text,str) and re.fullmatch(r'[0-9]+\.[0-9]{6}',text)
         and Q(text)<value<=Q(text)+Q(1,10**6),'directed decimal')


def recheck(d):
    """Independent of simplex, build, formula, lower, interior and the LP assembler."""
    need(set(d)==set('beta closed cube d display dual formula matrix_sha256 strict zls'.split()),
         'case schema')
    need((d['d'],d['beta']) in DOMAIN,'case key')
    n=d['d']-1
    beta=Q(d['beta'])
    a=1/(1+beta)
    b=1-a
    rows=independent_matrix(n,a)
    s,z=d['strict'],d['closed']
    need(set(z)=={'t','u','v','T','exponent'} and
         set(s)=={'x','r','p','slack','exponent'},'schedule fields')
    x,r,p=([Q(y) for y in s[i]] for i in ('x','r','p'))
    need(check_original(n,a,x,r,p,True)==Q(s['slack']),'slack')
    t,u,v=([Q(y) for y in z[i]] for i in ('t','u','v'))
    need(len(u)==len(v)==K and len(t)==K+1 and min(t+u+v)>=0,'closed shape/sign')
    T=Q(z['T'])
    need(t[-1]==0 and t[0]==T and v==[U-X/n for U,X in zip(u,t)],'T or v')
    need(min(margins(n,a,t,u,v).values())>=0,'primal')
    H=1/(1+b*T)
    check_original(n,a,[H*(1+b*y) for y in t],[H*(a+b*y) for y in u],
                   [H*(a+b*y) for y in v],False)
    dual={k:Q(w) for k,w in d['dual'].items()}
    check_dual(rows,dual,T)
    primal=t[:-1]+u+[Q(1)]  # constant column -1
    for key,row in rows.items():
        residual=sum(primal[j]*w for j,w in row.items())
        need(residual>=0 and dual[key]*residual==0,'complementarity '+key)
    need(digest(rows)==d['matrix_sha256'],'independent matrix digest')
    # Invert the strict witness into normalized coordinates and recover the mixture.
    h=x[-1]
    for vector,base,start,scale in [(x,t,1,1),(r,u,a,4),(p,v,a,3)]:
        for i,y in enumerate(vector):
            interior_i=Q(scale,100*n*4**i) if i<K else Q(0)
            need(10**9*(y/h-start)/b==(10**9-1)*base[i]+interior_i,'strict mixture')
    P=(1-h)/b
    U=T/(1+b*T)
    need(Q(s['exponent'])==P and P<U==Q(z['exponent'])==(1-H)/b,'P(T)')
    need(set(d['display'])=={'strict_floor','closed_floor'},'display fields')
    directed(d['display']['strict_floor'],P)
    directed(d['display']['closed_floor'],U)
    expected=independent_limits(n,a)
    f=d['formula']
    need(set(f)==set(expected) and f['prefix']==expected['prefix'] and
         type(f['prefix']) is type(expected['prefix']),'prefix')
    for key in ('lam','c','phi_formal','phi_plus'):
        need(sp.cancel(algebraic(f[key])-expected[key])==0,'formula '+key)
    alpha=1+1/beta
    cube=alpha*n/(n+1+beta)
    need(Q(d['cube'])==cube,'cube')
    ref=min(alpha,Q(n,3)) if n>=6 else None
    need(d['zls']==(str(ref) if ref is not None else None),'ZLS')
    limit=expected['phi_plus']
    need(bool(U<=limit) and bool(limit<=alpha),'finite vs limit vs cap')
    if ref is not None:need(bool(ref<=limit),'ZLS vs limit')
    if beta==1 and n in (4,5):need(P>cube,'strict separation')
    return P,U


def coverage(data):
    need(set(data)=={'K','cases','format','symbolic'} and data['K']==25==K
         and data['format']==1 and len(data['cases'])==len(DOMAIN)
         and {(d['d'],d['beta']) for d in data['cases']}==DOMAIN,'case coverage')


def check_symbolic(record):
    need(set(record)=={'ideal_weights','ideal_T','ideal_exponent','identities'},
         'symbolic fields')
    need(record['identities']==['shift audit','tail dual','quadratic','tail',
          'duration recursion','connection','threshold','ideal dual','Taylor integral',
          'isotropic scaling','profile'],'symbolic inventory')
    # Column collection for 1,t0,...,t3,u0,...,u3, independent of the SymPy expansion.
    D,E,F,N,P,R,C,H=map(Q,record['ideal_weights'])
    need(min(D,E,F,N,P,R,C,H)>=0,'wall-free sign')
    coeff=[D+E+F,-N/5,D-P/5-5*C/2,E-R/5-C-5*H/2,F-H,
           -D+N,-E-N+P+C,-F-P+R+4*C+H,-R+4*H]
    need(coeff==[2000,-89]+[0]*7,'wall-free polynomial')
    T=-coeff[0]/coeff[1]
    need(T==Q(record['ideal_T']) and 2*T/(2+T)==Q(record['ideal_exponent']),
         'wall-free objective')


def check_tex(tex,values):
    publication.check_tex_headers(tex)
    # Locate tables by structure, not folio or line number.
    def table(spec):
        blocks=re.findall(re.escape(r'\begin{tabular}{'+spec+'}')+r'(.*?)\\end\{tabular\}',
                          tex,re.S)
        need(len(blocks)==1,'unique table '+spec)
        head,body=blocks[0].split(r'\midrule')
        rows=[line.strip().split(' & ') for line in
              re.split(r'\\\\(?:\[2pt\])?',body.split(r'\bottomrule')[0]) if line.strip()]
        return head,rows
    head,rows=table('r rrr rrr')
    need(len(rows)==8 and head.index('Strict witness')<head.index('Closed optimum')
         and head.count('$K=25$')==2 and
         ' & '.join('$'+z+'$' for z in ('d',)+BETAS*2) in head,'table headers')
    count=0
    for d,row in enumerate(rows,3):
        need(len(row)==7 and row[0]==str(d),'finite row')
        for j,cell in enumerate(row[1:]):
            directed(cell,values[d,BETAS[j%3]][j//3])
            count+=1
    need(count==48,'finite cells')
    head,rows=table('cccc')
    need(len(rows)==3,'comparison rows')
    for d,row in enumerate(rows,4):
        need(len(row)==4 and row[0]=='$'+str(d)+'$','comparison row')
        n=d-1
        fields=independent_limits(n,Q(1,2))
        for cell,expected in zip(row[1:],(fields['phi_formal'],fields['phi_plus'],
                                         sp.Rational(2*n,n+2))):
            # TeX digits only, never Python literals: 1_9 is not 19.
            match=re.fullmatch(r'\$(?:([1-9][0-9]*)|\(([1-9][0-9]*)\+([1-9][0-9]*)?'
                               r'\\sqrt\{([1-9][0-9]*)\}\))/([1-9][0-9]*)\$',cell)
            need(match,'comparison grammar')
            simple,base,coef,rad,den=match.groups()
            numerator=(sp.Integer(simple) if simple else
                       sp.Integer(base)+sp.Integer(coef or 1)*sp.sqrt(int(rad)))
            need(sp.cancel(numerator/int(den)-expected)==0,'comparison radical')
    # Tie the printed chain rule and constant to the independent symbolic test.
    for snippet in (r'f(0)-\inf f=m\Delta',r'[\nabla^2 f]_1=ml^3 M',
                    r'N\le S/A\le C\eps^{-3/2}',
                    r'C=\frac{C_3^{3/2}}{c_0\sqrt{6c_1}}\left(\frac{C_2}{c_2}\right)^{3/2}'):
        need(snippet in tex,'scaling statement '+snippet)


def terminal_probe():
    # n=5, a=1/2, t=1/2, y=0, u=4/5, v=3/5. Only the two hit rows
    # are tested: 5(3/5)=3 and 4/5+4(3/5)-5/4=39/20.
    return margins(5,Q(1,2),[Q(1,2),Q(0)],[Q(4,5)],[Q(3,5)])


def check_terminal(row):
    need((row['pre0'],row['connection0'])==(3,Q(39,20)),'terminal s=v')


def validate(data):
    coverage(data)
    check_symbolic(data['symbolic'])
    check_terminal(terminal_probe())
    # Equality B_2=1: the duration recursion must stop on the tie.
    edge=independent_limits(6,Q(76,145))
    need(edge['prefix']==2 and edge['phi_plus']==sp.Rational(5220,2513),'prefix equality')
    values={(case['d'],case['beta']):recheck(case) for case in data['cases']}
    check_tex(TEX.read_text(),values)
    return values


def render_mutants():
    # Keep the PDF dependencies out of the solver process. The child runs
    # the actual publication predicates, private builds and Poppler crops.
    cmd=[sys.executable,'-B',str(ROOT/'code/check_figure_a.py'),'--check-mutants']
    result=subprocess.run(cmd,text=True,stdout=subprocess.PIPE)
    print(result.stdout,end='')
    result.check_returncode()
    report,=[line for line in result.stdout.splitlines() if line.startswith('Round 3 killed: ')]
    names=json.loads(report.split(': ',1)[1])
    required={f'{medium}-cell-{d}-{j}' for medium in ('TeX','PDF')
              for d in (4,5,6) for j in (1,2,3)}
    required.update(('TeX-subscript','PDF-subscript','PDF-column-swap','SVG-hidden-parent',
                     'SVG-glyph-fill','SVG-all-gap','SVG-zero-dash',
                     'PDF-border-fig1_exponents.pdf','PDF-border-paper.pdf'))
    need(required<=set(names),'incomplete Round 3 controls')
    return names


def mutants(data,values,pdf,svg,plot_cases):
    cases={(z['d'],z['beta']):z for z in data['cases']}
    case=cases[6,'1']
    tried=[]
    killed=[]
    def kill(key,callback,reason=None):
        tried.append(key)
        try:callback()
        except ValueError as exc:
            if reason is not None and str(exc)!=reason:raise
            killed.append(key)
    for k,i,v in [('x',0,'9/10'),('x',1,'1'),('x',-1,'0'),('r',0,'1'),
                  ('r',1,'0'),('p',0,'0'),('p',-1,'1')]:
        d=copy.deepcopy(case); d['strict'][k][i]=v
        kill(k+str(i),lambda:recheck(d))
    for field in ('t','u','v'):
        d=copy.deepcopy(case);d['closed'][field][1]='-1'
        kill('closed-'+field,lambda:recheck(d))
    # Pick a genuinely weighted row for EACH family, possibly in a different case.
    for family in 'DWNC':
        z,key=next((z,k) for z in data['cases'] for k,w in z['dual'].items()
                   if k.startswith(family) and Q(w)>0)
        n=z['d']-1
        rows=lp(n,1/(1+Q(z['beta'])),K)
        dual={k:Q(w) for k,w in z['dual'].items()}
        T=Q(z['closed']['T'])
        check_dual(rows,dual,T)
        label=f"{key}@{z['d']},{z['beta']}"
        d=copy.deepcopy(z);d['dual'][key]='-1'
        kill('dual-sign-'+label,lambda:recheck(d),'dual sign or support')
        reduced=dict(dual);reduced[key]=Q(0)
        kill('dual-cancellation-'+label,lambda:check_dual(rows,reduced,T))
        # Neither path reads a hash. The expected residual increase is the multiplier.
        for j in (K+int(key[1:]),-1):
            altered=copy.deepcopy(rows)
            altered[key][j]=altered[key].get(j,0)+1
            lhs=sum(altered[k].get(j,0)*w for k,w in dual.items())
            need(lhs-(T if j==-1 else 0)==dual[key]>0,'positive residual')
            kill(f'matrix-{label}:{j}',lambda:check_dual(altered,dual,T),
                 'dual coefficient '+str(j))
    # Substitute s=0 or s=u in the actual hit formulas, keeping t,u,v fixed.
    # No order, stage or hash check can reject either mutant here.
    for name,sig in [('zero',Q(0)),('u',Q(4,5))]:
        row=terminal_probe()
        row['pre0'],row['connection0']=hit_residuals(
            5,Q(1,2),Q(1,2),Q(0),Q(4,5),sig)
        kill('terminal-s='+name,lambda:check_terminal(row),'terminal s=v')
    for field in ['closed.exponent','closed.T','strict.exponent','strict.slack',
                  'formula.lam','formula.c','formula.prefix','formula.phi_formal',
                  'formula.phi_plus','display.strict_floor','display.closed_floor',
                  'cube','zls','matrix_sha256']:
        d=copy.deepcopy(case)
        obj=d
        for key in field.split('.')[:-1]:obj=obj[key]
        obj[field.split('.')[-1]]='999'
        kill(field,lambda:recheck(d))
    for field in ('formula','zls'):
        d=copy.deepcopy(cases[7,'1'])
        if field=='formula':d[field]['phi_plus']=d[field]['phi_formal']
        else:d[field]='999'
        kill('cap-'+field,lambda:recheck(d))
    bad=copy.deepcopy(data);bad['cases'][0]=case
    kill('duplicate-case',lambda:coverage(bad),'case coverage')
    bad=copy.deepcopy(data['symbolic']);bad['ideal_weights'][0]+=1
    kill('ideal-weight',lambda:check_symbolic(bad),'wall-free polynomial')
    tex=TEX.read_text()
    cells=list(re.finditer(r'(?<= & )\d\.\d{6}',tex))
    need(len(cells)==48,'mutant table domain')
    for i,cell in enumerate(cells):
        wrong=tex[:cell.start()]+'9.999999'+tex[cell.end():]
        kill('TeX-'+str(i+1),lambda:check_tex(wrong,values),'directed decimal')
    wrong=tex.replace('ml^3 M','ml^2 M')
    kill('chain-power',lambda:check_tex(wrong,values))
    # Transpose every possible pair, including the comparator. Exercise the
    # actual extracted heading separately from the source-table predicate.
    for medium,sep,labels,check,reason in (
            ('TeX',' & ',[r'$d$',r'$\Phi$',r'$\Phi_+$',r'$B_{\mathrm{cube}}(1)$'],
             publication.check_tex_headers,'TeX ordered headers: cccc'),
            ('PDF',' ',['d','Φ','Φ+','Bcube (1)'],
             publication.check_pdf_headers,'PDF comparison headers')):
        source=tex if medium=='TeX' else '\n'.join(' '.join(t.split()) for t in pdf.splitlines())
        header=sep.join(labels)
        need(source.count(header)==1,medium+' header target')
        for i in range(len(labels)):
            for j in range(i+1,len(labels)):
                swapped=labels.copy()
                swapped[i],swapped[j]=swapped[j],swapped[i]
                wrong=source.replace(header,sep.join(swapped))
                kill(f'{medium}-header-{i}-{j}',lambda:check(wrong),reason)
    wrong=tex.replace('$1/2$ & $1/3$', '$1/3$ & $1/2$',1)
    kill('TeX-finite-header',lambda:publication.check_tex_headers(wrong),'TeX ordered headers: r rrr rrr')
    wrong=re.sub(r'(?m)^([ \t]*d[ \t]+1[ \t]+)1/2([ \t]+)1/3',r'\g<1>1/3\g<2>1/2',pdf,count=1)
    kill('PDF-finite-header',lambda:publication.check_pdf_headers(wrong),'PDF finite headers')

    # Fresh DOM for each mutation. A kill counts only on the targeted error.
    def svg_kill(key,tree,reason):
        kill('SVG-'+key,lambda:publication.check_svg(tree,plot_cases),reason)
    bad=copy.deepcopy(svg)
    changed=0
    for group in bad.iter():
        if group.get('id','').startswith('line-'):
            path=group.find('{*}path')
            changed+=path.get('d').count('L')
            path.set('d',path.get('d').replace('L','M'))
    need(changed==34,'disconnected path target')
    svg_kill('all-moves',bad,'SVG connecting segments')
    bad=copy.deepcopy(svg)
    line=bad.find(".//*[@id='line-1-strict']/{*}path")
    line.set('style',line.get('style')+'; stroke-opacity: 0')
    svg_kill('invisible-line',bad,'SVG invisible stroke')
    for series,opacity in [('cube','0.99'),('zls','1'),('zls','1e-20'),('strict','0')]:
        bad=copy.deepcopy(svg)
        node=bad.find(f".//*[@id='marks-1-{series}']//{{*}}use")
        css=[s for s in node.get('style').split(';') if not s.strip().startswith('fill')]
        node.set('style',';'.join(css)+f'; fill: {publication.COLORS[series]}; fill-opacity: {opacity}')
        svg_kill(series+'-opacity-'+opacity,bad,
                 'SVG square fill' if series=='strict' else 'SVG reference fill')
    for panel in (0,1):
        for kind in ('line','marks'):
            bad=copy.deepcopy(svg)
            axes=bad.find(f".//*[@id='axes_{panel+1}']")
            gid=f'line-{panel}-zls' if kind=='line' else f'marks-{panel}-strict'
            node=axes.find(f"./{{*}}g[@id='{gid}']")
            axes.remove(node)
            axes.append(node)
            svg_kill(f'late-{gid}',bad,'SVG paint order')
    rendered=render_mutants()
    tried.extend(rendered)
    killed.extend(rendered)
    print('mutants attempted:',len(tried),'killed:',len(killed),'survivors:',sorted(set(tried)-set(killed)))
    print('killed:',', '.join(killed))
    need(tried==killed and len(set(tried))==len(tried),'mutant survival or duplicate ID')


def figure(data):
    """Keep the solver venv unchanged; use a separate Matplotlib interpreter if needed."""
    python=os.environ.get('PAPER_A_PLOT_PYTHON')
    if not python:
        python=sys.executable if importlib.util.find_spec('matplotlib') else '/opt/anaconda3/bin/python'
    with tempfile.TemporaryDirectory(dir=ROOT/'evidence') as tmp:
        env=dict(os.environ,MPLCONFIGDIR=tmp,XDG_CACHE_HOME=tmp,PYTHONDONTWRITEBYTECODE='1')
        subprocess.run([python,'-B',str(ROOT/'code/plot_paper_a.py')],env=env,
                       input=json.dumps(data['cases']),text=True,check=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('write','check','check-mutants','figure'):
        parser.add_argument('--'+name,action='store_true')
    args=parser.parse_args()
    if not any(vars(args).values()):parser.error('choose a mode')
    if args.write:
        data=build()
        validate(data)
        CERT.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
        print(CERT,CERT.read_bytes().splitlines()[0],CERT.stat().st_size)
    data=json.loads(CERT.read_text())
    checking=args.check or args.check_mutants
    if checking:
        publication.check_tex_headers(TEX.read_text())
        pdf=publication.extract('paper.pdf')
        publication.check_pdf_headers(pdf)
        plot_cases={(Q(z['beta']),z['d']):z for z in data['cases']}
        if not args.figure:
            svg=ET.parse(ROOT/'paper/fig1_exponents.svg').getroot()
            publication.check_svg(svg,plot_cases)
    values=validate(data)
    if checking or args.figure:
        rebuilt=json.dumps(build(),indent=2,sort_keys=True)+'\n'
        need(CERT.read_bytes()==rebuilt.encode(),'recomputed certificate differs')
    if args.figure:
        figure(data)
        svg=ET.parse(ROOT/'paper/fig1_exponents.svg').getroot()
        if checking:publication.check_svg(svg,plot_cases)
    if checking:
        finite=re.findall(r'(?m)^[ \t]*(\d+(?:[ \t]+\d+\.\d{6}){6})[ \t]*$',pdf)
        need(len(finite)==8,'PDF finite rows')
        for d,row in enumerate(finite,3):
            dim,*cells=row.split()
            need(dim==str(d),'PDF finite row order')
            for j,cell in enumerate(cells):
                directed(cell,values[d,BETAS[j%3]][j//3])
        if args.check_mutants:
            mutants(data,values,pdf,svg,plot_cases)  # includes the matched build
        else:
            with publication.matched_build(data['cases']):
                pass
        print('PASS: 9 exact and 48 finite cells in extracted PDF; matched render')
    print('PASS: 24 exact primal/dual pairs, original rows and mixtures, limits, '
          '48 finite + 9 exact TeX cells, symbolic identities')
    for d in data['cases']:
        print(d['beta'],d['d'],*map(d['display'].get,['strict_floor','closed_floor']),d['formula']['phi_plus'])


if __name__=='__main__':main()
