#!/usr/bin/env python3
"""Project F. Exact arithmetic is authoritative; HiGHS is diagnostic only."""
import argparse, copy, json, hashlib, re
from fractions import Fraction as Q
from pathlib import Path
import sympy as sp
from scipy.optimize import linprog
ROOT=Path(__file__).resolve().parents[1]
CERT=ROOT/'evidence/certificate_f.json'
TEX=ROOT/'paper/paper.tex'
K=25
BETAS=(Q(1),Q(3,4),Q(1,2),Q(1,4))
def need(ok,msg):
    if not ok: raise ValueError(msg)

def lp(n,a,k):
    """Sparse rows constant + row.x >= 0."""
    r=(3-2*a)/n
    M=a+r+(2-2*a-r)/n
    rows={}
    m=k
    for i in range(k):
        for key,b,x,y,u,v in [('O',0,1,-1,0,0),('D',1,0,1,-1,0),('W',0,-2*a-r,a,1,0),
                            ('L',0,-M,-Q(1,n),1,0),('N',0,-r,0,1,-1)]:
            if key=='N' and i==k-1:continue
            row={i:Q(x),m+i:Q(u),-1:Q(b)}
            if i+1<k: row.update({i+1:Q(y),m+i+1:Q(v)})
            rows[key+str(i)]={j:c for j,c in row.items() if c}
    return rows,m+k

# Dictionary pivot adapted from Wu, Paper A (same sparse convention).
def simplex(rows,k):
    # Sparse dictionary, -1 indexes the constant. Bland's rule.
    B={k+i:row.copy() for i,row in enumerate(rows.values())}
    obj={0:Q(1)}
    for step in range(10000):
        e=min((j for j,c in obj.items() if j>=0 and c>0),default=None)
        if e is None:
            sol=[B.get(i,{}).get(-1,Q(0)) for i in range(k)]
            dual={key:-obj.get(i+k,Q(0)) for i,key in enumerate(rows)}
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

def solve(n,a,k):
    rows,size=lp(n,a,k)
    z,du=simplex(rows,size)
    t=z[:k]+[Q(0)]
    u=z[-k:]
    return t,u,{l:w for l,w in du.items() if w}

def constants(n,a):
    r=(3-2*a)/n
    z=1-(3-2*a-r)/(n*a+1)
    c=2*a+r-a*z
    M=a+r+(2-2*a-r)/n
    return r,z,c,M

# These are candidate ratio witnesses, not assumed cutoffs: every lower dimension
# must return an upper certificate. Each row extends monotonically in n.
RHO=(Q(79,100),Q(83,100),Q(87,100),Q(9275,10000))
def endpoint(n,a,rho):
    r,z,c,M=constants(n,a)
    return min(rho*(1-rho)-r,rho*(1+a)-2*a-r,
               rho*(1-Q(1,n))-M,rho-a-r)

def check_rows(n,a,t,u,v,strict):
    """Independent reconstruction and physical (unshifted) inequalities."""
    b=1-a; h=1/(1+b*t[0]); k=1+2*b
    X=[h*(1+b*w) for w in t]; R=[h*(a+b*w) for w in u]; P=[h*(a+b*w) for w in v]
    need(len(u)==len(v)==K and len(t)==K+1 and X[0]==1 and X[-1]==h and h>0,'shape')
    sl=[h]
    for i,(x,y,f,p) in enumerate(zip(X,X[1:],R,P)):
        s=R[i+1] if i+1<K else p
        need(p>=s,'nest')
        sl.extend([x-y,y-f,f-p,p-a*x,p+a*y-2*a*x,
                  n*(f-p)-k*(x-h), n*(s-a*y)-k*(y-h),
                  f+(n-1)*p-n*a*x-(y-h)-2*b*(x-h),
                  f-a*x+(n-1)*(s-a*y)-k*(y-h)])
    need(min(sl)>0 if strict else min(sl)>=0,'physical rows')
    return min(sl)

def check_finite(n,a,rec,diagnostic=False):
    t,u,v=[[Q(x) for x in rec[l]] for l in ('t','u','v')]
    check_rows(n,a,t,u,v,False)
    rows,size=lp(n,a,K)
    du={key:Q(w) for key,w in rec['dual'].items()}
    need(du.keys()<=rows.keys() and min(du.values())>0,'support')
    # Nonnegative multipliers on variables may absorb negative coefficients.
    for i in range(-1,size):
        tot=sum(w*rows[l].get(i,0) for l,w in du.items())
        need(tot==t[0] if i==-1 else tot<=-int(i==0),'dual column '+str(i))
    tiny=[Q(1,100*n*4**i) for i in range(K)]+[Q(0)]
    def mix(L,c):return [x+(c*z-x)/10**9 for x,z in zip(L,tiny)]
    T,U,V=mix(t,1),mix(u,4),mix(v,3)
    margin=check_rows(n,a,T,U,V,True)
    need(str(margin)==rec['strict_margin'] and str(T[0])==rec['strict_T'],'strict witness')
    need(rec['finite']==powers(t[0],a),'finite exponents')
    if diagnostic:
        # Independently build a full t,u,v LP with terminal convention.
        import numpy as np
        I=np.eye(3*K); o=np.zeros(3*K); A=[]; rhs=[]
        for i in range(K):
            x=I[i]; y=I[i+1] if i+1<K else o
            f,p=I[K+i],I[2*K+i]; s=I[K+i+1] if i+1<K else p
            b=float(1-a); w=float(a); k=1+2*b
            A.extend([y-x,f-y,p-f,w*x-p,2*w*x-w*y-p,s-p,k*x-n*(f-p),
                    k*y-n*(s-w*y),n*w*x+y+2*b*x-f-(n-1)*p])
            rhs.extend([0,1,0,0,0,0,0,0,0])
        res=linprog(-I[0],A,rhs,method='highs',options={'primal_feasibility_tolerance':1e-9,
                                                        'dual_feasibility_tolerance':1e-9})
        need(res.success and abs(res.fun+float(t[0]))<1e-5*(1+float(t[0])),f'HiGHS {n} {a}: {res.message}')
    return t[0]

def S(x):
    return str(sp.radsimp(sp.cancel(x))).replace(' ','') if isinstance(x,sp.Basic) else str(x)
def powers(t,a):
    b=1-a
    if t is None:return [str(2+1/b),'3']
    return [S((1+2*b)*t/(1+b*t)),S(3*t/(1+t))]

def envelope(n,a,rho):
    r,z,c,M=constants(n,a); q=Q(1,n); A=2*a+r
    if endpoint(n,a,rho)>0:
        return None,dict(type='endpoint',ratio=str(rho),slack=str(endpoint(n,a,rho)))
    # W/N equalizer is earlier than W/L precisely when c*z>c-r.
    if c*z>c-r:
        x=sp.Rational(a); R=sp.Rational(r)
        l=(3*x+R-sp.sqrt(x*x+6*x*R+R*R))/(2*x)
        C=2*x+R-x*l
        zero(C*(1-l)-R)
        need(0<l<z and C>1 and C>=sp.Rational(M)+sp.Rational(q)*l,'algebraic tail')
        return sp.radsimp(1/(C-l)),dict(type='quadratic',ratio=S(l),price=S(C))
    need(0<z<c and c*z<=c-r and c==M+q*z,'geometric base')
    lines=[]
    for f,h in [(c,Q(0)),(M/(1-q),q/(1-q))]:
        for _ in range(9):
            lines.append((f,h))
            if f>=1:break
            f,h=r/(1-f),(f+h)/(1-f)
    # Each pair represents intercept and slope of a root upper bound in y.
    caps=[(1/A,(1+a)/A),(1/M,(1-q)/M)]+[((1+h)/r,(1-f)/r) for f,h in lines]
    def crosses():
        for i,(v,s) in enumerate(caps):
            for j,(w,g) in enumerate(caps):
                if s>0>=g:
                    y=(w-v)/(s-g)
                    yield v+s*y,y,i,j
    T,y,i,j=min(crosses())
    y=max((T-v)/s for v,s in caps if s>0)
    need(0<=y<=T and all(T<=v+s*y for v,s in caps),'root intersection')
    (v,s),(w,g)=caps[i],caps[j]
    need(sp.cancel((-g*v+s*w)/(s-g)-T)==0,'root dual')
    # Prove achievability by a finite prefix, followed by z^m times final state.
    path=[(T,1+y)]
    while (c-z)*y>1:
        u=max(f*y-h for f,h in lines)
        path.append((y,u)); y=u-1
        need(len(path)<=64,'prefix length')
    path.append((y,c*y))
    for (x,u),(Y,U) in zip(path,path[1:]+[(z*y,c*z*y)]):
        need(min(Y,x-Y,u-A*x+a*Y,u-M*x-q*Y,u-r*x-U,1+Y-u)>=0,'prefix slack')
    return T,dict(type='rational',pair=[i,j],lines=[[str(v),str(w)] for v,w in lines],
                  path=[[str(x),str(y)] for x,y in path],ratio=str(z))

def zero(expr):
    need(sp.cancel(expr)==0,'symbolic: '+str(expr))
def symbolic_grid():
    """SymPy-side support audit: rebuild signs, verify the scalar LP objective
    and the endpoint tests separately from the dictionary and certificate reader."""
    for beta,rho in zip(BETAS,RHO):
        a=1/(1+beta)
        A=sp.Rational(a); R=sp.Rational(rho); j=2*(1-A)
        for n in range(3,40):
            T,pr=envelope(n,a,rho)
            r=(1+j)/n
            if T is None:
                # physical rows at h=0, zero perturbation of u=R,v=R-r
                need(min(R-A-r, R-r-R**2, R-r+A*R-2*A,
                         n*(R**2-A*R)-(1+j)*R,
                         R+(n-1)*(R-r)-n*A-R-j)>0,'ratio signs')
                break
            X=sp.sympify(T)
            need(X>0,'finite positive')
            h=1/(1+(1-A)*X)
            zero(sp.cancel(2+(1-(1+j)*h)/(1-A)-(1+j)*X*h))
            zero(sp.cancel(2+(1-(1+j)*h)/(1-A*h)-3*X/(1+X)))
            if pr['type']=='quadratic':
                lam=(3*A+r-sp.sqrt(A**2+6*A*r+r**2))/(2*A)
                zero((2*A+r-(1+A)*lam)*X-1)
                continue
            # Reconstruct the supporting pair from the original motion row.
            q=sp.Rational(1,n); W=2*A+r; M=(n*A+j+(n-1)*r)/n
            z=(W-M)/(A+q); c=W-A*z
            ls=[]
            for f,g in [(c,sp.Integer(0)),(M/(1-q),q/(1-q))]:
                for _ in range(9):
                    ls.append(((1+g)/r,(1-f)/r))
                    if f>=1:break
                    f,g=r/(1-f),(g+f)/(1-f)
            ls=[(1/W,(1+A)/W),(1/M,(1-q)/M)]+ls
            i,k=pr['pair']; (v,s),(w,t)=ls[i],ls[k]
            need(s>0>=t,'slope signs')
            zero((s-t)*X+t*v-s*w)
            path=[[sp.Rational(v) for v in state] for state in pr['path']]
            x,u=path[-1]
            zero(u-c*x)
            zero(path[0][0]-X)
            for (x,u),(y,U) in zip(path,path[1:]+[[x*z,u*z]]):
                v=u-r*x
                need(min(x-y,y,1+y-u,v+A*y-2*A*x,v-U,U-(A+r)*y,
                         u+(n-1)*v-n*A*x-y-j*x)>=0,'full limiting rows')
        else: raise ValueError('no endpoint')
    print('SymPy: all four endpoint witnesses and every preceding all-depth support verified')

def physical_identities():
    """Positive parameters: log derivatives determine a monomial up to its value at one."""
    B,D,L,E,C,s,s0,d=sp.symbols('beta Delta L eps c0 sigma sigma0 d',positive=True)
    a=1/(1+B); b=1-a; alpha=1+1/B
    scale=C*D*L**(1/B)*E**(-alpha)
    mu=D/(3*scale)
    charge=mu**2*scale**(2-2*b)
    def degree(expr,x):
        return sp.cancel(x*sp.diff(expr,x)/expr)
    for x,target in [(D,2*a),(L,-2*a),(E,2),(C,-2*b)]:
        zero(degree(charge,x)-target)
    zero(charge.subs({D:1,L:1,E:1,C:1})-sp.Rational(1,9))
    # Scaling the objective multiplies all five dimensional parameters by c.
    def weight(expr):
        return sum(degree(expr,x) for x in (D,L,E,s,s0))
    exterior=D*L**(1/B)*E**(-2-alpha)
    for term in (exterior,d/s**2,1/s**2,(D/L)**(2*a)/s0**2,charge/(E*s0)**2):
        zero(weight(term)+2)
    print('SymPy Gaussian: (Delta,L,eps,c0) = (2a,-2a,2,-2b), constant 1/9; both precisions and exterior degree -2')

    # Coordinatewise polarization (sum over coordinates); a sharp quadratic
    # realizes the smoothness estimate even for an arbitrary inexact v.
    g,v,x,eta=sp.symbols('g v x eta',real=True)
    lower=eta*g*v-L*eta**2*v**2/2
    zero(2*lower/eta-(g**2+(1-L*eta)*v**2-(v-g)**2))
    step=1/(2*L)
    rhs=g**2+v**2/2-(v-g)**2
    zero(4*L*lower.subs(eta,step)-rhs)
    f=lambda z:L*(z-1)**2/2
    zero(4*L*(f(x)-f(x-step*v))-rhs.subs(g,sp.diff(f(x),x)))
    k=sp.Symbol('k',positive=True)
    increment=(L*step)**2/(2*k)
    zero(increment-1/(8*k))
    net=1-L*step-k*increment
    need(net==sp.Rational(3,8) and net>0,'SPIDER cancellation')
    m0=16*D*L/E**2
    refresh=s**2/(16*s**2/E**2)
    zero((2/step)*D/m0+refresh-5*E**2/16)
    print('SymPy SPIDER: tight quadratic, descent 4L, aggregate error 1/8, net 3/8, mean square <= 5 eps^2/16')

    # Enumerate both gates, including the shared-seed increment: the same
    # identity holds for components at x and for their differences x minus y.
    p,q=sp.symbols('p q',positive=True)
    u,w=sp.symbols('u w',real=True)
    mean=variance=0
    for i,pi in enumerate((1-p,p)):
        for j,pj in enumerate((1-q,q)):
            obs=i*u/p+j*w/q
            mean+=pi*pj*obs
            variance+=pi*pj*(obs-u-w)**2
    zero(mean-u-w)
    zero(variance-(1/p-1)*u**2-(1/q-1)*w**2)

def identities():
    physical_identities()
    a,n,t,y,u,v,s,h,p,g,H,X,m,sig=sp.symbols('a n t y u v s h p g H X m sig',positive=True)
    b=1-a; j=2*b; k=1+j; r=k/n
    zero(p*g/p-g)
    zero(p*(g/p-g)**2+(1-p)*g**2-(1-p)*g**2/p)
    zero(p*(g/p)**2-g**2/p)
    zero((g**2/(2*(sig**2/n)))-n*g**2/(2*sig**2))
    zero((u+(n-1)*(u-r*t)-n*a*t-j*t-y)/n-(u-(a+r+(j-r)/n)*t-y/n))
    w=b*h; x=h+w*t; Y=h+w*y; R=a*h+w*u; P=a*h+w*v; V=a*h+w*s
    for A,B in [(Y-R,1+y-u),(P-2*a*x+a*Y,v-2*a*t+a*y),
         (n*(R-P)-k*(x-h),n*(u-v)-k*t),(n*(V-a*Y)-k*(Y-h),n*(s-a*y)-k*y),
         (R+(n-1)*P-n*a*x-(Y-h)-j*(x-h),u+(n-1)*v-n*a*t-y-j*t)]:
        zero(A-w*B)
    leaf=1/(1+b*t)
    zero(2+(1-k*leaf)/b-k*t/(1+b*t))
    zero(2+(1-k*leaf)/(1-a*leaf)-3*t/(1+t))
    f,d=sp.symbols('f d')
    zero((u-r*t-f*(u-1)+d)/(1-f)-(u-r*t/(1-f)+(f+d)/(1-f)))
    A,Z=sp.symbols('A Z', positive=True)
    U=A-(A-Z)**3/A**2
    zero(sp.diff(U,A)-(Z/A)**2*(3-2*Z/A))
    zero(sp.diff(U,Z)-3*(1-Z/A)**2)
    vec=sp.Matrix([-Z/A,1])
    for elem in sp.hessian(U,(A,Z))+6*(1-Z/A)/A*vec*vec.T:zero(elem)
    # Deterministic reference curve (beta=1, Paper A).
    for N in (3,4,5):
        l=(3*N+2-sp.sqrt(N*N+12*N+4))/(2*N)
        zero(N*(2-l)*(1-l)-2*l)
        c=1-l/2+sp.Rational(1,N)
        val=1/(sp.Rational(1,2)+(c-l)*(1 if N==3 else c))
        zero(val-[sp.Rational(6,5),(25+sp.sqrt(17))/19,(695+15*sp.sqrt(89))/463][N-3])

def build():
    rows={}; stars={}
    for beta,rho in zip(BETAS,RHO):
        a=1/(1+beta)
        for n in range(3,40):
            T,proof=envelope(n,a,rho)
            if T is None:
                stars.setdefault(str(beta),n+1)
                if n>15:break
            t,u,du=solve(n,a,K)
            v=[w-(3-2*a)*x/n for x,w in zip(t,u)]
            tiny=[Q(1,100*n*4**i) for i in range(K)]+[Q(0)]
            mix=lambda L,c:[x+(c*z-x)/10**9 for x,z in zip(L,tiny)]
            margin=check_rows(n,a,mix(t,1),mix(u,4),mix(v,3),True)
            rec=dict(t=list(map(str,t)),u=list(map(str,u)),v=list(map(str,v)),
                     dual={k:str(v) for k,v in du.items()},strict_margin=str(margin),
                     strict_T=str(mix(t,1)[0]),finite=powers(t[0],a),
                     T=S(T) if T is not None else 'inf',proof=proof,limit=powers(T,a))
            check_finite(n,a,rec,True)
            rows[f'{beta}:{n+1}']=rec
        print('solved beta',beta,'first strict ratio',stars[str(beta)],flush=True)
    return dict(depth=K,stars=stars,rows=rows)

def validate(c,diagnostic=True):
    need(set(c)=={'depth','stars','rows'} and c['depth']==K,'depth')
    keys=set()
    for b,rho in zip(BETAS,RHO):
        a=1/(1+b)
        star=next(n+1 for n in range(3,40) if endpoint(n,a,rho)>0)
        need(star==c['stars'][str(b)],'threshold')
        for d in range(4,max(17,star)):
            key=f'{b}:{d}';keys.add(key); rec=c['rows'][key]
            t=check_finite(d-1,a,rec,diagnostic)
            check_limit(d-1,a,rho,rec,t)
    need(set(c['rows'])==keys and len(c['stars'])==4,'grid')

def table(c):
    B=[str(b) for b in BETAS]
    def row(seq):return ' & '.join(seq)+r' \\'
    def fmt(x):
        if x=='inf':return r'$\infty$'
        if 'sqrt' in x:return r'$T_{\rm q}$'
        return '$'+x+'$'
    def dec(x):
        n=int(Q(x)*10000)
        return '%d.%04d'%divmod(n,10000)
    out=[r'% BEGIN CERTIFIED',r'\begin{table}[!htbp]\centering\small',
         r'\caption{All-depth budgets ($T_{\rm q}$ from \eqref{eq:quad}), first saturation $d_\star$ and strict duration ratio $\rho$.}\label{tab:limits}',
         r'\begin{tabular}{r rrrr}\toprule',
         row([r'$d\backslash\beta$']+['$'+b+'$' for b in B]),r'\midrule']
    for d in range(4,max(c['stars'].values())):
        out.append(row([str(d)]+[fmt(c['rows'][f'{b}:{d}']['T'] if d<c['stars'][b] else 'inf') for b in B]))
    out += [r'\midrule',row([r'$d_\star$']+[str(c['stars'][b]) for b in B]),
            row([r'$\rho$']+['$'+str(q)+'$' for q in RHO]),r'\bottomrule\end{tabular}\end{table}',
            r'\begin{table}[!htbp]\centering\small\setlength{\tabcolsep}{4pt}',
            r'\caption{Depth $K=25$: closed LP powers rounded down. The RMS block starts with MSS.}\label{tab:finite}',
            r'\begin{tabular}{r rrrr rrrr}\toprule',
            row(['',r'\multicolumn{4}{c}{Bounded variance}',r'\multicolumn{4}{c}{Mean-square regularity}']),
            r'\cmidrule(lr){2-5}\cmidrule(lr){6-9}',
            row([r'$d\backslash\beta$']+['$'+b+'$' for b in B]*2),r'\midrule']
    for d in range(4,17):
        out.append(row([str(d)]+[dec(c['rows'][f'{b}:{d}']['finite'][i]) for i in [0,1] for b in B]))
    out+=[r'\bottomrule\end{tabular}\end{table}',r'% END CERTIFIED']
    return '\n'.join(out)

def check_limit(n,a,rho,rec,t):
    T,pr=envelope(n,a,rho)
    need(rec['proof']==pr and rec['T']==('inf' if T is None else S(T)),'limit')
    need(rec['limit']==powers(T,a) and (T is None or t<=T),'comparison')
    if T is not None:
        for e,L in zip(rec['limit'],((3-2*a)*T/(1+(1-a)*T),3*T/(1+T))):
            need(e==S(L),'power')

# Exact source contracts for the constants in physical_identities(). These
# deliberately fail closed on changed notation; they are not a TeX interpreter.
TEX_CLAIMS={
    'orders':r'\alpha=1+1/\beta$, $a=1/(1+\beta)$, $b=1-a=1/\alpha$',
    'mu':r'\mu=\Delta/(3S)',
    'scale':r'S=c_0\Delta L_\beta^{1/\beta}\eps^{-\alpha}',
    'precision':r'\left(\frac d{\sigma^2}+\frac{\Delta^{2a}}{L_\beta^{2a}\sigma_0^2}\right)^{-1}',
    'charge':r'\gamma=\frac{d e^2}{\sigma^2}+\frac{\mu^2 S^{2-2b}}{\sigma_0^2}',
    'substitution':r'\mu^2 S^{2-2b}=\frac{\Delta^2}{9}S^{-2b}=\frac{c_0^{-2b}}{9}\eps^2\Delta^{2a}L_\beta^{-2a}',
    'epochs':r'm=\lceil 16\Delta\lb/\eps^2\rceil$, $k=\lceil\sigma/\eps\rceil',
    'step':r'\eta=1/(2\lb)$ and $x_{i+1}=x_i-\eta v_i',
    'refresh':r'$\lceil 16\sigma^2/\eps^2\rceil$ fresh samples for $v_i$',
    'pairs':r'average of $2k$ independent paired differences',
    'increment':r'\lb^2\eta^2\norm{v_{i-1}}^2/(2k)=\norm{v_{i-1}}^2/(8k)',
    'variance':r'\sum_i\E\norm{e_i}^2\le m\eps^2/16+\tfrac18\sum_i\E\norm{v_i}^2',
    'descent':r'4\lb(f_i-f_{i+1})\ge 2\langle g_i,v_i\rangle-\tfrac12\norm{v_i}^2=\norm{g_i}^2+\tfrac12\norm{v_i}^2-\norm{e_i}^2',
    'net':r'1/2-1/8=3/8',
    'bound':r'\E\norm{g_I}^2\le 4\lb\Delta/m+\eps^2/16\le 5\eps^2/16',
    'quadratic':r'\label{eq:quad} T_{\rm q}=(C-l)^{-1}.',
    'powers':r'P_{\rm V}(T)=\frac{\kappa T}{1+bT},\qquad P_{\rm M}(T)=\frac{3T}{1+T}.',
}
MD_CLAIMS={
    'precision':'(d/σ² + Δ^(2a)/(Lβ^(2a) σ₀²))^−1',
    'substitution':'μ² S^(2−2b) = (c₀^(−2b)/9) ε² Δ^(2a) Lβ^(−2a)',
    'step':'η=1/(2L̄), m=⌈16ΔL̄/ε²⌉',
    'descent':'4L̄(fᵢ−fᵢ₊₁) ≥ ‖gᵢ‖² + ‖vᵢ‖²/2 − ‖eᵢ‖²',
    'variance':'1/2 − 1/8 = 3/8',
    'bound':'5ε²/16',
}
def tex_claims(c):
    return dict(TEX_CLAIMS,threshold=r'\beta='+','.join(map(str,BETAS))+
                r'$, respectively, let $d_\star='+','.join(str(c['stars'][str(b)]) for b in BETAS))
def compact(x):
    return ''.join(x.split())
def check_tables(c,src):
    match=re.findall(r'% BEGIN CERTIFIED.*?% END CERTIFIED',src,re.S)
    need(match==[table(c)] and src.count(r'\begin{tabular}')==2 and src.count(r'\begin{table}')==2,'TeX tables')
    need(r'\end{document}' in src,'TeX structure')
    body=compact(re.sub(r'%[^\n]*','',src))
    for label,formula in tex_claims(c).items():
        need(body.count(compact(formula))==1,'TeX '+label)
    need(body.index(r'\label{tab:finite}')<body.index(r'\section{Whatremainsopen}'),'float order')

def check_summary(c,md):
    for label,formula in MD_CLAIMS.items():
        need(md.count(formula)==1,'SUMMARY '+label)
    # Canonical rational/radical strings; never evaluate arbitrary Markdown.
    blocks=re.findall(r'(?:^\|[^\n]*\|[ \t]*\n)+',md.split('## Verification')[0]+'\n',re.M)
    need(len(blocks)==2,'SUMMARY table count')
    def parse(block,head):
        rows=[[x.strip() for x in ln.strip().strip('|').split('|')] for ln in block.splitlines()]
        need(rows[0]==head and len(rows[1])==len(head) and
             all(re.fullmatch(r':?-+:?',x) for x in rows[1]),'SUMMARY header')
        return rows[2:]
    B=list(map(str,BETAS))
    ends=parse(blocks[0],['β','first schedule dimension','bounded variance power','RMS power'])
    limits=parse(blocks[1],['d']+['β='+b for b in B])
    full={b:[str(3+1/Q(b)),'3'] for b in B}
    need(ends==[[b,str(c['stars'][b]),*full[b]] for b in B],'SUMMARY endpoints')
    need(len(limits)==19,'SUMMARY dimension count')
    for d,row in enumerate(limits,4):
        need(len(row)==5 and row[0]==str(d),'SUMMARY dimension '+str(d))
        for b,cell in zip(B,row[1:]):
            key=f'{b}:{d}'
            pair=c['rows'][key]['limit'] if d<c['stars'][b] else full[b]
            if key in c['rows']:need(pair==c['rows'][key]['limit'],'saturation '+key)
            need(cell=='`'+' ; '.join(pair)+'`','SUMMARY powers '+key)

def check_pdf(c):
    """Check Poppler's raw XML, not a sanitized derivative. Compare printed
    table rows with the same exact certificate used for the TeX check."""
    import subprocess
    import xml.etree.ElementTree as ET
    def output(*args):
        return subprocess.check_output(args,cwd=ROOT)
    pdf='paper/paper.pdf'
    for path in (pdf,'paper/fig1_stochastic_exponents.pdf'):
        fonts=output('pdffonts',path).decode().splitlines()[2:]
        need(fonts and all(line.split()[-5]=='yes' for line in fonts),'font embedding '+path)
        xml=ET.fromstring(output('pdftotext','-bbox-layout',path,'-'))
        pages=xml.findall('.//{*}page')
        need(pages,'no PDF pages')
        for page in pages:
            width,height=map(float,(page.get('width'),page.get('height')))
            words=page.findall('.//{*}word')
            need(words and all(0<=float(w.get('xMin'))<=float(w.get('xMax'))<=width
                 and 0<=float(w.get('yMin'))<=float(w.get('yMax'))<=height for w in words),'PDF bounds')
        print(path,len(pages),'pages; raw XML and bounds OK;',len(fonts),'embedded fonts')
    text=output('pdftotext','-layout',pdf,'-').decode()
    marks=['Finite witnesses and interpretation','Table 1:','Table 2:','What remains open']
    pos=[text.index(m) for m in marks]
    need(pos==sorted(pos) and all(text.count(m)==1 for m in marks),'PDF placement')
    # Ignore TeX rules, but retain order, column labels, infinities and quadratic subscripts.
    def plain(s):
        for a,b in [(r'd\backslash\beta','d\\β'),(r'T_{\rm q}','Tq'),(r'\infty','∞'),
                    (r'd_\star','d⋆'),(r'\rho','ρ'),('$','')]:
            s=s.replace(a,b)
        return s
    lines=[plain(x[:-2]).replace('&',' ').split() for x in table(c).splitlines()
           if x.endswith(r'\\') and r'\multicolumn' not in x]
    printed=[x.split() for x in text[pos[1]:pos[3]].splitlines()]
    headers=[i for i,x in enumerate(printed) if x and x[0]=='d\\β']
    need(len(headers)==2 and len(lines)==35,'PDF headers')
    for i,expected in zip(headers,(lines[:21],lines[21:])):
        actual=[r for r in printed[i:] if r][:len(expected)]
        need(actual==expected,'PDF table mismatch: '+str([(x,y) for x,y in zip(actual,expected) if x!=y][:1]))
    print('PDF: both tables matched; pages (§6.2, Table 1, Table 2, §7):',
          [1+text.count('\f',0,i) for i in pos])
    diagnostics=re.findall(r'(?im)^.*(?:^!|warning:|error:|LaTeX Warning|Missing character|Overfull|Underfull|undefined references).*$',
                           (ROOT/'paper/paper.log').read_text())
    need(not diagnostics,'TeX diagnostics: '+str(diagnostics))

def mutations(c,src,md):
    from collections import Counter
    counts=Counter()
    def trial(label,fn,*args):
        try:fn(*args)
        except ValueError:counts[label]+=1
        else:raise AssertionError('survivor: '+label+' #'+str(counts[label]+1))

    fields=('dual','t','t_terminal','u','v','strict_margin','strict_T','finite_0','finite_1')
    for key,rec in c['rows'].items():
        beta,d=key.split(':'); n=int(d)-1; a=1/(1+Q(beta))
        for field in fields:
            z=copy.deepcopy(rec)
            if field=='dual':
                j=next(iter(z[field]));z[field][j]=str(-Q(z[field][j]))
            elif field in ('strict_margin','strict_T'):z[field]='0'
            elif field.startswith('finite_'):z['finite'][int(field[-1])]='0'
            elif field=='t_terminal':z['t'][-1]='1'
            elif field=='u':z['u'][K//2]='-1'
            else:z[field][0]='-1'
            trial(field,check_finite,n,a,z)
        rho=RHO[BETAS.index(Q(beta))]
        for field in ('limit_0','limit_1','T','proof'):
            z=copy.deepcopy(rec)
            if field.startswith('limit_'):z['limit'][int(field[-1])]='0'
            else:z[field]='changed'
            trial(field,check_limit,n,a,rho,z,Q(rec['t'][0]))
        pr=rec['proof']
        targets={'rational':['lines','path','pair'],'quadratic':['price','ratio'],'endpoint':['slack','ratio']}
        for field in targets[pr['type']]:
            z=copy.deepcopy(rec); obj=z['proof'][field]
            if field in ('lines','path'):obj[len(obj)//2][1]='-1'
            elif field=='pair':obj[0]=-1
            else:z['proof'][field]='-1'
            trial(pr['type']+'.'+field,check_limit,n,a,rho,z,Q(rec['t'][0]))
    trial('depth',validate,dict(c,depth=K-1),False)
    for b in BETAS:
        z=copy.deepcopy(c);z['stars'][str(b)]+=1
        trial('stars',validate,z,False)

    block=table(c); start=src.index(block)
    for label,pat in [('tex.digits',r'\d+'),('tex.infinity',re.escape(r'$\infty$')),
                      ('tex.quadratic',re.escape(r'$T_{\rm q}$'))]:
        for m in re.finditer(pat,block):
            i=start+m.start()
            trial(label,check_tables,c,src[:i]+'9'+src[i:])
    # Normalize only the prose preceding the certified tables. Change actual
    # constants, leaving delimiters and the full certified block intact.
    prefix=compact(src[:start])
    check_tables(c,prefix+src[start:])  # Positive control for this exact normalization.
    for name,formula in tex_claims(c).items():
        target=compact(formula)
        need(prefix.count(target)==1,'mutation anchor '+name)
        ix={'precision':r'\Delta^{2a}', 'substitution':r'\Delta^{2a}', 'threshold':'14',
            'quadratic':'(C-l)^{-1}', 'step':r'2\lb', 'descent':r'4\lb',
            'variance':r'\tfrac18'}.get(name)
        corrupt=target.replace(ix,'0') if ix else re.sub(r'\d+', '987',target,count=1)
        need(corrupt!=target,'inert mutation '+name)
        trial('tex.claim',check_tables,c,prefix.replace(target,corrupt)+src[start:])
    for literal in MD_CLAIMS.values():
        trial('md.claim',check_summary,c,md.replace(literal,'0'))
    # Both coordinates of every pair, including radicals and the entire saturated tail.
    for m in re.finditer(r'`([^`;\n]+) ; ([^`;\n]+)`',md.split('## Verification')[0]):
        for i in (1,2):
            trial('md.power'+str(i),check_summary,c,md[:m.start(i)]+'0'+md[m.end(i):])
    for m in re.finditer(r'^\| (\S+) \| (\d+) \| ([\d/]+) \| (\d+) \|$',md,re.M):
        for i in range(1,5):
            trial('md.endpoint',check_summary,c,md[:m.start(i)]+'0'+md[m.end(i):])
    expected={f:57 for f in (*fields,'limit_0','limit_1','T','proof')}
    # Four quadratic tokens: one caption key and three budget cells.
    expected.update({'rational.lines':49,'rational.path':49,'rational.pair':49,
        'quadratic.price':3,'quadratic.ratio':3,'endpoint.slack':5,'endpoint.ratio':5,
        'depth':1,'stars':4,'tex.digits':378,
        'tex.infinity':20,'tex.quadratic':4,'tex.claim':len(TEX_CLAIMS)+1,
        'md.claim':len(MD_CLAIMS),'md.power1':76,'md.power2':76,'md.endpoint':16})
    need(counts==expected,'mutation inventory: '+str(counts))
    print('rejections by field:',json.dumps(counts,sort_keys=True))
    print('mutations rejected',sum(counts.values()),'survivors 0')

def main():
    p=argparse.ArgumentParser()
    for k in ('write','check','check-mutants'):p.add_argument('--'+k,action='store_true')
    a=p.parse_args()
    identities()
    symbolic_grid()
    if a.write:
        data=build()
        CERT.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
        print(CERT.name,CERT.stat().st_size,CERT.open().readline().strip())
    c=json.loads(CERT.read_text())
    validate(c,not a.write)
    print('proved arithmetic for',len(c['rows']),'rows; thresholds',c['stars'])
    if a.check or a.check_mutants:
        src=TEX.read_text()
        check_tables(c,src)
        print('all tables matched',hashlib.sha256(table(c).encode()).hexdigest())
        md=(ROOT/'SUMMARY.md').read_text()
        check_summary(c,md)
        print('SUMMARY: 4 endpoint rows and 152 exact limiting powers matched')
        check_pdf(c)
        if a.check_mutants:mutations(c,src,md)
if __name__=='__main__':main()
