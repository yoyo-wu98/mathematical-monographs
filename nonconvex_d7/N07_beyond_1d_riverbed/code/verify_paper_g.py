#!/usr/bin/env python3
"""Project G. Exact certificates, independent LP diagnostics and manuscript checks."""
from fractions import Fraction as F
import argparse, copy, hashlib, json, re
from pathlib import Path
from functools import lru_cache
import sympy as sp
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[1]
CERT = ROOT / 'evidence/certificate_g.json'
TEX = ROOT / 'paper/paper.tex'
K = 25
ETA = F(1,10**9)

def require(cond, msg):
    if not cond:
        raise ValueError(msg)

def zero(z):
    require(sp.simplify(z)==0, 'identity failed: '+str(z))

def canonical(obj):
    return json.loads(json.dumps(obj,default=str))

def bounds(n,a,m):
    """Inequalities const + row dot (t,u) >= 0. Relax, then lift explicitly."""
    R = {}
    for i in range(K):
        for name,c,X,Y,U,V in [
            ('duration',1,0,1,-1,0),
            ('wall',0,-m*a-F(1,n),(m-1)*a,1,0),
            ('nest',0,-F(1,n),0,1,-1),
            ('connect',0,-n*a,-1,1,n-1)]:
            if i==K-1 and name in ('nest','connect'):
                continue
            row={-1:F(c),i:F(X),K+i:F(U)}
            if i+1<K:
                row.update({i+1:F(Y),K+i+1:F(V)})
            R[name+str(i)]={j:w for j,w in row.items() if w}
    return R

def simplex(R):
    """Zero feasible start, sparse dictionary pivots with Bland tie-breaking.
    Adapted from Wu's Paper A verifier. The last column key -1 is the RHS."""
    B={2*K+i:r.copy() for i,r in enumerate(R.values())}
    obj={0:F(1)}
    for step in range(50000):
        e=min((i for i,c in obj.items() if i>=0 and c>0),default=None)
        if e is None:
            primal=[B.get(i,{}).get(-1,F(0)) for i in range(2*K)]
            prices={key:-obj.get(i+2*K,F(0)) for i,key in enumerate(R)}
            return primal,prices
        _,leave=min((-r.get(-1,0)/r[e],i) for i,r in B.items() if r.get(e,0)<0)
        line=B.pop(leave)
        w=-1/line.pop(e)
        line[leave]=F(-1)
        line={i:v*w for i,v in line.items()}
        for r in [obj,*B.values()]:
            if e not in r:
                continue
            z=r.pop(e)
            for i,v in line.items():
                tmp=r.get(i,0)+z*v
                if tmp:
                    r[i]=tmp
                else:
                    r.pop(i,None)
        B[e]=line
    raise ArithmeticError('pivot limit')

def dual(R,y,T):
    require(set(R)==set(y) and min(y.values())>=0,'dual signature')
    coeff=[F(0)]*(2*K+1)
    for name,row in R.items():
        for j,c in row.items():
            coeff[j]+=y[name]*c
    require(coeff==[-1]+[0]*(2*K-1)+[T],'dual identity')

def physical(a,t,u,v):
    b=1-a
    h=1/(1+b*t[0])
    return [[h*(1+b*w) for w in t],[h*(a+b*w) for w in u],[h*(a+b*w) for w in v]]

def margins(n,a,m,X,R,P,strict):
    require(len(X)==K+1 and len(R)==len(P)==K and X[0]==1 and X[-1]>0,'shape')
    out=[X[-1]]
    h=X[-1]
    for i,(x,y,r,p) in enumerate(zip(X,X[1:],R,P)):
        s=R[i+1] if i<K-1 else p
        require(s<=p,'nesting')
        out.extend([x-y,y-r,r-p,p-a*x,p+(m-1)*a*y-m*a*x,
                    n*(r-p)-x+h,n*(s-a*y)-y+h,r+(n-1)*s-n*a*x-y+h])
    require(min(out)>0 if strict else min(out)>=0,'physical primal')
    return min(out)

def diagnostic(n,a,m,T):
    """Independent formulation: unshifted exponents, no eliminated variables."""
    import numpy as np
    I=np.eye(3*K+1)
    X,R,P=I[:K+1],I[K+1:2*K+1],I[2*K+1:]
    H=X[-1]
    rows=[]
    for i,(x,y,r,p) in enumerate(zip(X,X[1:],R,P)):
        s=R[i+1] if i+1<K else p
        rows.extend([y-x,r-y,p-r,a*x-p,s-p,m*a*x-(m-1)*a*y-p,
                     x-H-n*(r-p),y-H-n*(s-a*y),y-H+n*a*x-r-(n-1)*s])
    result=linprog(H, np.array(rows,dtype=float),np.zeros(len(rows)),bounds=[(1,1)]+[(0,1)]*(3*K),
                   method='highs',options={'primal_feasibility_tolerance':1e-9,
                                           'dual_feasibility_tolerance':1e-9})
    require(result.success and abs(result.fun-float(1/(1+(1-a)*T)))<2e-7,'SciPy unshifted')
    
def limit(n,a,m):
    a=sp.Rational(a)
    k=(m-1)*a
    A=m*a
    L=(sp.sqrt(k*k+4*A)-k)/2
    z=A+k+sp.Rational(1,n)
    lam=(z-sp.sqrt(z*z-4*k*A))/(2*k)
    c=sp.expand(A-k*lam+sp.Rational(1,n))
    gap=sp.expand(c-lam)
    zero(c*lam-A+k*lam)
    zero(c*(1-lam)-sp.Rational(1,n))
    require(0<lam<1 and L>sp.Rational(1,2),'quadratic')
    require(bool(gap>0)==bool(n*L*(1-L)<1),'threshold')
    result={'lambda':str(lam),'c':str(c),'L':str(L)}
    if gap>0:
        require(c> L and c+(n-1)*c*lam>n*a+lam,'connection tail')
        B=c
        P=sp.Integer(1)
        j=0
        while B<1:
            P=sp.expand(P*B)
            nxt=sp.radsimp(1/(n*(1-B)))
            require(nxt>B,'prefix')
            B=sp.expand(nxt)
            j+=1
        val=sp.radsimp(1/(1-a+gap*P))
        result['prefix']=j
    else:
        require((n-1)*lam**2>n*a,'saturated connection')
        val=1/(1-a)
        result['prefix']=None
    result.update(phi=str(val),endpoint=bool(n*L*(1-L)>1))
    return result,val

def strict(n,t,u,v):
    base=[F(1,100*n*4**i) for i in range(K)]+[F(0)]
    def mix(L,k):
        return [(1-ETA)*x+ETA*k*y for x,y in zip(L,base)]
    return mix(t,1),mix(u,5 if n==1 else 4),mix(v,3)

def floor6(q):
    z=int(q*10**6)
    require(q>=F(z,10**6) and q<F(z+1,10**6),'directed rounding')
    return '%d.%06d'%divmod(z,10**6)

@lru_cache(None)
def one(n,m):
    a=F(1,m)
    R=bounds(n,a,m)
    sol,prices=simplex(R)
    t,u=sol[:K]+[F(0)],sol[K:]
    v=[r-x/n for x,r in zip(t,u)]
    dual(R,prices,t[0])
    diagnostic(n,a,m,t[0])
    margins(n,a,m,*physical(a,t,u,v),False)
    orig=physical(a,*strict(n,t,u,v))
    small=margins(n,a,m,*orig,True)
    P=(1-orig[0][-1])/(1-a)
    opt=t[0]/(1+(1-a)*t[0])
    algebra,lim=limit(n,a,m)
    require(P<opt and sp.Rational(opt)<=lim,'envelope')
    return canonical(dict(n=n,p=m-1,closed=dict(t=t,u=u,v=v,phi=opt),
                          dual=prices,strict=dict(x=orig[0],r=orig[1],w=orig[2],
                          slack=small,phi=P),limit=algebra,
                          display=[floor6(P),floor6(opt),floor6(lim)]))

def recheck(z):
    n,m=z['n'],z['p']+1
    a=F(1,m)
    t,u,v=([F(x) for x in z['closed'][key]] for key in ('t','u','v'))
    dual(bounds(n,a,m),{k:F(v) for k,v in z['dual'].items()},t[0])
    margins(n,a,m,*physical(a,t,u,v),False)
    w=z['strict']
    orig=[[F(x) for x in w[key]] for key in ('x','r','w')]
    require(physical(a,*strict(n,t,u,v))==orig,'strict mixing')
    require(margins(n,a,m,*orig,True)==F(w['slack']),'margin')
    require(F(w['phi'])==(1-orig[0][-1])/(1-a),'strict power')
    require(F(z['closed']['phi'])==t[0]/(1+(1-a)*t[0]),'power')
    require(z==one(n,m),'record mismatch')

def symbolics():
    A,Z,R=sp.symbols('A Z R',positive=True)
    U=A-(A-Z)**4/A**3
    zero(U-Z*(4-6*Z/A+4*(Z/A)**2-(Z/A)**3))
    # Verify each symmetric partial, including the seam and the residual power
    # after extracting A^(1-k). An A derivative kills the linear Z term.
    partial={}
    for k in range(1,4):
        for i in range(k+1):
            j=k-i
            z=sp.diff(U,A,i,Z,j)
            zero((z-sp.diff(A,A,i,Z,j)).subs(Z,A))
            q=sp.factor((A**(k-1)*z).subs(Z,A*R))
            require(not q.has(A),'homogeneity')
            require(min(e[0] for e in sp.Poly(q,R).monoms())>=(max(0,2-j) if i else 0),'power at floor')
            partial['A'*i+'Z'*j]=str(q)
    zero(sp.diff(U,A).subs(Z,A*R)-R**2*(6-8*R+3*R**2))
    zero(sp.diff(U,Z).subs(Z,A*R)-4*(1-R)**3)
    # Check the composition against an independent Taylor series on an arbitrary ray.
    t=sp.Symbol('t')
    a1,a2,a3,z1,z2,z3=sp.symbols('a1 a2 a3 z1 z2 z3')
    dA=t*a1+t**2*a2/2+t**3*a3/6
    dZ=t*z1+t**2*z2/2+t**3*z3/6
    from math import factorial
    T=sum(sp.diff(U,A,i,Z,k-i)*dA**i*dZ**(k-i)/(factorial(i)*factorial(k-i))
          for k in range(4) for i in range(k+1))
    # Clear the denominator before comparison; terms of order >=4 disappear.
    jet=sp.series((A+dA-T)*(A+dA)**3-(A+dA-Z-dZ)**4,t,0,4).removeO()
    for i in range(4):
        zero(jet.coeff(t,i))
    step=35*t**4-84*t**5+70*t**6-20*t**7
    zero(sp.diff(step,t)-140*t**3*(1-t)**3)
    for endpoint in (0,1):
        for i in range(4):
            zero(sp.diff(step,t,i).subs(t,endpoint)-(endpoint if i==0 else 0))
    D,L,e,l1,nu,j=sp.symbols('Delta L eps L1 nu j',positive=True)
    length=(e/L)**(1/(nu-1))
    height=e*length
    S=D/height
    power=lambda x: sp.powsimp(sp.powdenest(sp.expand_power_base(x,force=True),force=True),force=True)
    zero(power(height/length**nu/L)-1)
    # Compare exponents in logs, for arbitrary real nu>1.
    d,h,f=sp.symbols('d h f')
    lx=(f-h)/(nu-1)
    zero(f+lx-j*lx+(1-j/nu)*(d-f-lx)-((1-j/nu)*d+j*h/nu))
    zero((height/length**2*S**(1-2/nu)).subs(nu,3)-D**sp.Rational(1,3)*L**sp.Rational(2,3))
    zero((D**sp.Rational(1,3)*L**sp.Rational(2,3)/l1)**3-D*L**2/l1**3)
    x,y,w,m,a,n,b,g,u,v=sp.symbols('x y w m a n b g u v')
    zero((x-w-2*y/3)-(x-w-2*a*y).subs(a,sp.Rational(1,3)))
    zero(x-w-(j-1)*a*y-(1-j*a)*x-(m*a*x-w-(m-1)*a*y)+(m-j)*a*(x-y))
    # Homogeneous template identities, substituting c=lambda^-1 * wall.
    z,k=sp.symbols('z k',positive=True)
    c=(a+k*(1-z))/z
    nn=1/(c*(1-z))
    zero(c+(nn-1)*c*z-nn*a-z-(1-z)*(c-z*a/(a+k*(1-z)))-z**2*(k-a)/(a+k*(1-z)))
    zero(c*z-(a+k*(1-z)))
    zero((c-z)*z-(a+k*(1-z)-z**2))
    # Paper A three-row relaxed dual (last two rows may be dummy).
    x0,x1,x2,x3,u0,u1,u2,u3=sp.symbols('x0 x1 x2 x3 u0 u1 u2 u3')
    tt=[x0,x1,x2,x3]; uu=[u0,u1,u2,u3]
    D0,N0,C0=[],[],[]
    for i in range(3):
        X,Y,r,s=tt[i],tt[i+1],uu[i],uu[i+1]
        D0.append(1+Y-r);N0.append(r-s-X/5);C0.append(r+4*s-5*X/2-Y)
    zero(sum(t*w for t,w in zip(D0+N0+C0,[445,1205,350,445,1600,1400,0,50,350]))-2000+89*x0)
    for n0,b0,y0,weights in [(2,12,5,[8,6,2,4,4,4]),
            (3,234,61,[162,156,6,72,144,72]),(4,192,25,[100,100,0,76,144,32,16,48,16])]:
        sl=[]
        for i in range(len(weights)//3):
            X,Y,r,s=tt[i],tt[i+1],uu[i],uu[i+1]
            sl.extend([1+Y-r,r-s-X/n0,r+(n0-1)*s-n0*X/2-Y])
        zero(sum(v*c for v,c in zip(sl,weights))-b0+y0*x0)
    # Krylov inversion scale, positive forcing elimination and dimension/gap trade.
    N=D*sp.sqrt(L)*e**(-sp.Rational(3,2)); M=sp.sqrt(l1)*(e*L)**(-sp.Rational(1,4))
    zero(N*M-D*sp.sqrt(l1)*L**sp.Rational(1,4)*e**(-sp.Rational(7,4)))
    zero((N**sp.Rational(1,3)/M**2)**3-D*L**2/l1**3)
    alpha,rho,bb,s0,dx,dv,F0=sp.symbols('alpha rho bb s dx dv F')
    q=rho*s0+alpha*F0+dx
    read=alpha*s0+bb*F0+dv
    zero(bb*q-alpha*(read-dv)-bb*dx-(rho*bb-alpha**2)*s0)
    # Rational endpoint parameters, verified against *local*, not length-shifted rows.
    ep={}
    for p,n0,r,y0 in [(2,5,F(721,1000),F(722,1000)),(1,6,F(782,1000),F(783,1000))]:
        a0=F(1,p+1); w0=r*y0
        sl=[1-y0,y0-r,r-w0,w0-a0,w0+(1-a0)*y0-1,
            n0*(r-w0)-1,n0*(w0-a0*y0)-y0,r+(n0-1)*w0-n0*a0-y0]
        require(min(sl)>0,'endpoint')
        ep[str(p)]=[r,y0,w0,sl]
    # Establish the affine change of coordinates for all eight physical rows.
    h,b=sp.symbols('h b',positive=True)
    t,y,u,v,s=sp.symbols('t y u v s')
    X,Y,U0,V0,S0=h*(1+b*t),h*(1+b*y),h*(a+b*u),h*(a+b*v),h*(a+b*s)
    physical_rows=[X-Y,Y-U0,U0-V0,V0-a*X,V0+(m-1)*a*Y-m*a*X,
                   n*(U0-V0)-X+h,n*(S0-a*Y)-Y+h,U0+(n-1)*S0-n*a*X-Y+h,V0-S0]
    reduced=[t-y,1+y-u,u-v,v-a*t,v+(m-1)*a*y-m*a*t,
             n*(u-v)-t,n*(s-a*y)-y,u+(n-1)*s-n*a*t-y,v-s]
    for phys,red in zip(physical_rows,reduced):
        zero((phys-h*b*red).subs(b,1-a))
    # Finite truncation of the homogeneous template.
    shift={t:t-z,y:y-z,u:u-a*z,v:v-a*z,s:s-a*z}
    for slack,delta in zip(reduced,[0,-(1-a)*z,0,0,0,z,z,z,0]):
        zero(slack.subs(shift,simultaneous=True)-slack-delta)
    # Affine dual recurrence and the common support point.
    B,H=sp.symbols('B H')
    zero((u-t/n-B*(u-1)+H)/(1-B)-(u-t/(n*(1-B))+(H+B)/(1-B)))
    zero((1/(c-z))/(nn*(1+1/(c-z)-c/(c-z)))-c)
    # Concrete spectral designs: exact short moments and inverse readout.
    tests={}
    for delay in (2,3,4,5):
        points=[4+32*delay**2*(1-sp.cos(sp.pi*j/(delay-1))) for j in range(delay)]
        weights=[sp.simplify(sp.prod((1-y)/(x-y) for y in points if y!=x)) for x in points]
        norm=sp.simplify(sum((-1)**i*w for i,w in enumerate(weights)))
        require(all((-1)**i*w>0 for i,w in enumerate(weights)) and norm<2,'alternation')
        zero(norm-sp.chebyshevt(delay-1,1+sp.Rational(6,64*delay**2)))
        for j in range(delay):
            zero(1-sum(w*x**j for x,w in zip(points,weights)))
        readout=sp.simplify((1-sum(w/x for x,w in zip(points,weights)))/(1+norm))
        require(readout>sp.Rational(1,6),'spectral separation')
        tests[delay]=str(readout)
    zero(limit(1,F(1,3),3)[1]-(4+5*sp.sqrt(10))/39)
    return canonical({'spectral':tests,'partials':partial,'cutoff':str(step),'endpoint':ep,
                      'wall':'w + 2y/3 > x','L1':'Delta^(1/3) L2^(2/3)',
                      'no_wall_d6':'2000/1089','cascade':str(N*M)})

def profiles():
    # All p>=2: rational endpoint witness valid by monotonicity in a.
    return [(3,n) for n in range(1,16)]+[(2,n) for n in range(2,10)]+[
            (m,n) for m in [4,5,6,9,13,21] for n in [4,5]]

def serial_lp(d,r,case):
    """Expand the sparse sheet LP independently. Exact upper: the cut in
    Theorem 8 maps any feasible point to dense depth <=K. Pad a shorter
    closed schedule by y=t=h, radius=width=old last width: the old last
    connection is unchanged and every new weak row holds. The existing
    depth-K dual bounds this lift. Check a matching primal and the full
    (not eliminated) sparse matrix independently using HiGHS."""
    import numpy as np
    n=d-r
    a=F(1,2)
    s=case['closed']
    x,rho,v=physical(a,*(list(map(F,s[k])) for k in ('t','u','v')))
    h=x[-1]
    ell=[u-h for u in x]
    require(2*ell[0]==F(s['phi']),'sheet objective')
    dual(bounds(n,a,2),{k:F(z) for k,z in case['dual'].items()},F(s['t'][0]))
    def violations(X,R,V,E):
        rows=[]
        for i in range(K):
            x,y,p,w=X[i],X[i+1],R[i],V[i]
            u=R[i+1] if i<K-1 else w
            l,b=E[i],E[i+1]
            rows.extend([y-x,p-y,w-p,a*x-w,u-w,x-w-a*y,
                         l-n*(p-w),b-n*(u-a*y),b+n*a*x-p-(n-1)*u,
                         b-l,l-b-r*(x-y),l-b-(x-y),l-x+X[-1]])
        return rows
    require(max(violations(x,rho,v,ell))<=0 and min(ell)==0,'lifted sheet primal')
    I=np.eye(4*K+2)
    X,R,V,E=I[:K+1],I[K+1:2*K+1],I[2*K+1:3*K+1],I[3*K+1:]
    rows=violations(X,R,V,E)
    result=linprog(-2*E[0],np.array(rows,dtype=float),np.zeros(len(rows)),
                   bounds=[(1,1)]+[(0,1)]*(4*K)+[(0,0)],method='highs',
                   options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    require(result.success and abs(result.fun+float(F(s['phi'])))<3e-7,'sparse sheet HiGHS')
    return {'phi25':s['phi'],'route_counts':list(map(str,ell)),
            'dual_ref':f'cases/1:{n}/dual','rows':len(rows)}

def structure():
    zz={}
    for d in range(4,11):
        entries={}
        for r in range(1,d-1):
            n=d-r
            case=one(n,2)
            entries[str(r)]={'sheet_lp':serial_lp(d,r,case),'codimension':n,'case':f'1:{n}',
                'limit':case['limit']['phi'],'end':case['limit']['endpoint']}
        zz[str(d)]=entries
    return zz

def tables(cases,sheets):
    out=[]
    rows=[['$d$','$n$','Strict','Closed',r'$\Phi_2$','Exact limit']]
    for n in range(2,16):
        z=cases[f'2:{n}']
        val={2:r'(13+5\sqrt{73})/69',3:r'(90+9\sqrt{3})/97',4:r'(1662+30\sqrt{145})/1523'}.get(n,'3/2')
        ref={2:(13+5*sp.sqrt(73))/69,3:(90+9*sp.sqrt(3))/97,
             4:(1662+30*sp.sqrt(145))/1523}.get(n,sp.Rational(3,2))
        zero(sp.sympify(z['limit']['phi'])-ref)
        rows.append([str(n+1),str(n),*z['display'],'$'+val+'$'])
    out.append(rows)
    rows=[['$d$']+['$r='+str(i)+'$' for i in range(1,9)]]
    for d in range(4,11):
        entries=sheets[str(d)]
        rows.append([str(d)]+[(cases[entries[str(i)]['case']]['display'][2][:5] if str(i) in entries else '--')
                              for i in range(1,9)])
    out.append(rows)
    return out

def make():
    cases={}
    for m,n in profiles():
        z=one(n,m)
        require(z['limit']['endpoint']==(n>=(6 if m==2 else 5)),'threshold')
        cases[f'{m-1}:{n}']=z
    sheets=structure()
    return dict(schema='G.1',K=K,eta=str(ETA),cases=cases,sheets=sheets,
                checks=symbolics(),tables=tables(cases,sheets))

def data_check(data,expected):
    require(set(data['cases'])==set(expected['cases']),'coverage')
    for key,z in data['cases'].items():
        recheck(z)
    require(data==expected,'unexpected data')

def tex_rows(rows):
    return '\n'.join(' & '.join(r)+r' \\' for r in rows)

# The seven cells are a small, fixed TeX grammar, not arbitrary LaTeX.
QUARTIC = (
    ('U_A', 'r^2(6-8r+3r^2)'),
    ('U_Z', '4(1-r)^3'),
    (r'A\nabla^2_{A,Z}U', r'-12(1-r)^2(-r,1)^{\otimes2}'),
    ('A^2 U_{AAA}', '12r^2(r-1)(5r-3)'),
    ('A^2 U_{AAZ}', '-24r(r-1)(2r-1)'),
    ('A^2 U_{AZZ}', '12(r-1)(3r-1)'),
    ('A^2 U_{ZZZ}', '24(1-r)'),
)

@lru_cache(None)
def printed_partials(cells):
    """Expand the accepted TeX, including the three entries of the rank-one Hessian."""
    R=sp.Symbol('R',positive=True)
    def poly(s):
        # Only exact, allow-listed RHS tokens below reach SymPy.
        s=re.sub(r'(?<=[0-9r)])(?=[r(])','*',s)
        return sp.sympify(s.replace('^','**'),locals={'r':R})
    out={}
    require(len(cells)==len(QUARTIC),'quartic cell count')
    for cell,(label,formula) in zip(cells,QUARTIC):
        lhs,eq,rhs=cell.partition('&=')
        require(eq and lhs==label.replace(' ','') and rhs==formula,
                'quartic equality: '+label)
        if r'\nabla' in lhs:
            factor,vector=rhs.removesuffix(r'^{\otimes2}').rsplit('(',1)
            x,y=map(poly,vector[:-1].split(','))
            out.update(AA=poly(factor)*x*x,AZ=poly(factor)*x*y,ZZ=poly(factor)*y*y)
        else:
            key=lhs.split('_')[1].strip('{}')
            out[key]=poly(rhs)
    return {key:str(sp.factor(q)) for key,q in out.items()}

def quartic_display(txt,expected):
    topic=r'\topic{The quartic explicitly}'
    require(txt.count(topic)==1,'quartic topic')
    section=txt.split(topic)[1].split(r'\topic{',1)[0]
    start,end=r'\begin{align*}',r'\end{align*}'
    require(section.count(start)==section.count(end)==1,'quartic display count')
    intro,_,tail=section.partition(start)
    body,_,after=tail.partition(end)
    require(''.join(intro.split())==r'For$m=3$write$r=Z/A<1$.Then$U=Z(4-6r+4r^2-r^3)$and'
            and after.lstrip().startswith('The $AAA$') and body.rstrip().endswith('.'),
            'quartic definition or display boundaries')
    cells=[s.strip() for s in re.split(r',(?:&|\\\\)',body.rstrip()[:-1])]
    normalized=tuple(''.join(s.split()) for s in cells)
    # symbolics() derives these nine polynomials by differentiating U before Z=A*R.
    require(printed_partials(normalized)==expected['checks']['partials'],'quartic derivatives')
    compact=''.join(txt.split())
    for cell in normalized:
        require(compact.count(cell.partition('&=')[0]+'&=')==1,'duplicate quartic label')
    return cells

def tex_check(txt,expected):
    txt=re.sub(r'(?<!\\)%[^\n]*','',txt)
    txt=txt.partition(r'\begin{document}')[2].partition(r'\end{document}')[0]
    require(not re.search(r'\\(?:if[a-zA-Z]*|begin\{comment\})',txt),'conditional manuscript')
    cells=quartic_display(txt,expected)
    pat=r'\\begin\{tabular\}\{[clr]+\}(.*?)\\end\{tabular\}'
    blocks=re.findall(pat,txt,re.S)
    require(len(blocks)==len(expected['tables'])==txt.count(r'\begin{tabular')==2,'table count')
    for block,rows in zip(blocks,expected['tables']):
        cleaned=re.sub(r'\\(?:toprule|midrule|bottomrule)','',block)
        require(''.join(cleaned.split())==''.join(tex_rows(rows).split()),'table cell or order')

    # Bind key displayed expressions to checked identities, independently of tables.
    anchors=[r'35u^4-84u^5+70u^6-20u^7',r'U&=A-(A-Z)_+^{k_0}/A^{k_0-1}',
             r"s'(u)=140u^3(1-u)^3",r'P(t_0)\le2000/1089<2',
             r'2000-89t_0={}&445D_0+1205D_1+350D_2',
             r'&+445R_0+1600R_1+1400R_2+50C_1+350C_2 .',
             r'P_{R_q}(U)=16\bigl(\sqrt{R_q^2+\norm U^2}-R_q\bigr)',
             r'\nabla^2 P_{R_q}(U)=16(I/s-UU^\top/s^3)',r'\max\{2P,8,16\}',
             r'ma x&< v+(m-1)a y',r'x-h&<n(r-v)',r'y-h&<n(s-ay)',
             r'y-h&<r+(n-1)s-na x',r'\Delta^{1/3}L_2^{2/3}\eps^{1/2-1/2}',
             r'(721,722)/1000',r'(782,783)/1000',r'(4+5\sqrt{10})/39',
             r'B_{i+1}=1/[n(1-B_i)]',r'\left(b+g\prod_{i=0}^{J-1}B_i\right)^{-1}',
             r'N+\min\{\sqrt D,NM\}',r'N\min\{d^{1/3},M,\sqrt N\}']
    for anchor in anchors:
        require(anchor in txt,'missing identity: '+anchor)
    return cells+anchors

def mutate(data,txt):
    killed=[]
    def reject(name,fn,*args):
        try:
            fn(*args)
        except ValueError:
            killed.append(name);return
        raise AssertionError('survived: '+name)
    anchors=tex_check(txt,data)
    for idx,anchor in enumerate(anchors):
        reject('display:'+str(idx),tex_check,txt.replace(anchor,'0'),data)
    # Single-site changes in the actual display; keep each wrong equality intact.
    before=len(killed)
    for cell in anchors[:len(QUARTIC)]:
        lhs,rhs=cell.split('&=')
        def change(kind,bad):
            require(txt.count(cell)==1 and cell!=bad,'quartic mutation target')
            reject('quartic:'+lhs+':'+kind,tex_check,txt.replace(cell,bad,1),data)
        def right(kind,bad):
            change(kind,lhs+'&='+bad)
        right('sign',rhs[1:] if rhs.startswith('-') else '-'+rhs)
        for token in re.finditer(r'\d+|[-+]',rhs):
            i,j=token.span()
            t=token.group()
            if t.isdigit():
                right('number'+str(i),rhs[:i]+str(int(t)+1)+rhs[j:])
            elif i:
                right('sign'+str(i),rhs[:i]+('+' if t=='-' else '-')+rhs[j:])
        if 'A^2' in lhs:
            right('insert',re.sub(r'\d','1'+r'\g<0>',rhs,count=1))
            change('scale',cell.replace('A^2','A^3',1))
            change('index',cell.replace('U_{A','U_{Z',1) if 'U_{A' in lhs
                   else cell.replace('U_{Z','U_{A',1))
    aaa,aaz,azz,zzz=anchors[3:7]
    reject('quartic:swap-LHS',tex_check,txt.replace('U_{AAA}','U_{tmp}').replace(
           'U_{AZZ}','U_{AAA}').replace('U_{tmp}','U_{AZZ}'),data)
    reject('quartic:duplicate',tex_check,txt.replace(aaa,aaa+',& '+aaa),data)
    reject('quartic:comment-decoy',tex_check,txt.replace(azz,azz.replace('=12','=-12')+
           ' % '+azz+'\n'),data)
    print('Additional quartic display mutants killed:',len(killed)-before)
    for old,new in [('445D_0','446D_0'),('140u^3','141u^3'),('2000/1089','2000/1088')]:
        reject('coefficient:'+old,tex_check,txt.replace(old,new,1),data)
    for key,z in data['cases'].items():
        for what in ['dual','strict','closed']:
            w=copy.deepcopy(z)
            if what=='dual':
                w['dual']['duration0']=str(F(w['dual']['duration0'])+1)
            elif what=='strict':
                w['strict']['w'][-1]='0'
            else:
                w['closed']['u'][0]='0'
            reject(key+':'+what,recheck,w)
    for i,tab in enumerate(data['tables']):
        orig=tex_rows(tab).replace("\n","\n\\midrule\n",1)
        require(txt.count(orig)==1,'mutation anchor')
        for j,row in enumerate(tab):
            for k,cell in enumerate(row):
                w=copy.deepcopy(tab);w[j][k]=cell+'9'
                reject(f'table:{i}:{j}:{k}',tex_check,txt.replace(orig,tex_rows(w).replace("\n","\n\\midrule\n",1)),data)
    require(len(set(killed))==len(killed)>=50,'mutants')
    print('Mutants attempted/killed:',len(killed),'/',len(killed),'survivors: 0')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for s in ['write','check','check-mutants']:
        parser.add_argument('--'+s,action='store_true')
    args=parser.parse_args()
    expected=make()
    if args.write:
        CERT.write_text(json.dumps(expected,indent=2,sort_keys=True)+'\n')
        b=CERT.read_bytes()
        print('readback:',CERT,b.splitlines()[0],len(b),hashlib.sha256(b).hexdigest())
    if args.check or args.check_mutants:
        data=json.loads(CERT.read_bytes())
        data_check(data,expected)
        tex=TEX.read_text()
        tex_check(tex,expected)
        print('All',len(data['cases']),'K=25 exact LP pairs, strict lifts, independent HiGHS,',
              sum(map(len,data['sheets'].values())),'sheet cases, jet and scaling checks PASS')
        print('Quartic display: 7 complete equalities, 9 scaled partials PASS')
        print('Table cells checked:',sum(len(row) for t in data['tables'] for row in t))
        if args.check_mutants:
            mutate(data,tex)
    else:
        for tab in expected['tables']:
            print(tex_rows(tab))
if __name__=='__main__':
    main()
