"""Auxiliary scalar parts of the four-price proof; use lower bounds only."""
from fractions import Fraction as F
from decimal import Decimal as D, localcontext
from functools import lru_cache

@lru_cache(None)
def exp_low(x):
    p=F(1)
    for k in range(36,0,-1):p=1+x*p/k
    return p

def capcheck():
    def visit(l,r,x,y,d=0):
        assert d<48
        t=r+(1-l)*y
        g=min(cap,1/(1-r)**2) if r<1 else cap
        if g*(1-l)*t<1 or sum(l**i/(i+1) for i in range(32))*(l+exp_low(x)-1)>g*t*t:return 1
        if 4*(r-l)>y-x:
            m=(l+r)/2
            return visit(l,m,x,y,d+1)+visit(m,r,x,y,d+1)
        m=(x+y)/2
        return visit(l,r,x,m,d+1)+visit(l,r,m,y,d+1)
    n=0
    for i,j,c in zip([1,5,6,7,8,9],[5,6,7,8,9,10],[260,275,300,350,480,800]):
        cap=F(c,100)
        n+=visit(F(i,10),F(j,10),F(0),F(7))
    print('six caps, Taylor degree 36 leaves',n)

def scalar():
    eps=F(345,100000)
    loss=F(1)
    for j in range(1,2000):
        # Decimal.ln is correctly rounded to nearest. Add > 1 ulp at this precision.
        x=F(j,100000)
        a=F(-(D(j)/100000).ln())+F(1,10**45)
        loss+=max(0,1-4*(1-x)/a)
    assert loss<eps*100000
    for i in range(500):
        l,r=F(i,1000),F(i+1,1000)
        m=3-2*r
        c=2*m-m*m/50
        p=F('2.186')-F('.4')*l
        assert 4*p-2*c+2*(3-2*l)**2*r*(1-l)<=F('2.186')
        if i<495:assert 2*p<=max(c,2*m*(1-eps/l) if l else 0)
        else:
            for s in (l,r):assert F('2.186')-F('.4')*s<=(3-2*s)*(1-eps/F('.495'))
    q=list(map(lambda x:F(x,1000),[0,227,296,350,397,440,480,520,559,598,636,676,716,757,799,842,887,934,984]+[1000]*13))
    S=F(8); c=[F(0)]*32
    for j,b in enumerate(q):
        for i,a in enumerate(q[:j]):
            S+=1/b;c[i]+=a/b;c[j]-=(1+a*a)/(2*b*b)
    assert (S+sum(min(0,x) for x in c))/1024>F('.4019')
    assert sum(2*x/(1-x+x*x/3) for x in (F(i,2000) for i in range(2000)))>4280
    assert 1/(F('.42')*F('.245')*F('2.14'))+F('2.5')<F('7.05')
    print('clip, ordered triangles, fallbacks PASS')

def polygon():
    n=1000;N=2048;Q=10**12
    W=[1+int(-Q*(1-D(j)/N).ln()) for j in range(1,N)]
    a=[0,50,100,200,300,400,500,600,700,800,900,1000]
    b=[0,1400,2200,3160,3600,3700,3500,3080,2480,1780,925,0]
    assert sum((a[i+1]-a[i])*(b[i+1]+b[i]) for i in range(11))==4915000
    slopes=[F(b[i+1]-b[i],a[i+1]-a[i]) for i in range(11)]
    assert all(x>=y for x,y in zip(slopes,slopes[1:]))
    for i in range(25,n):
        k=next(k for k,t in enumerate(a[1:]) if t>=i+1)
        target=(b[k]+slopes[k]*(i+1-a[k]))/(10*(n-i-1)) if i<n-1 else -slopes[-1]/10
        row=sum(i*N*n*Q**2//((i*N+(n-i)*j)*max((2*n-i)*Q//2,i*Q+(n-i)*w,(i+1)*Q+(n-i-1)*w)) for j,w in enumerate(W,1))
        assert row>=target*Q*N,(i,row,target)
    print('concave polygon 975 x 2048 PASS')

def endpoint():
    # High-power flat face: bound G, b and A from below on each closed cell.
    with localcontext() as ctx:
        ctx.prec=190
        k=D(1)/16
        lower=D(10)
        for i in range(8000):
            lo,hi=D(i)/1000,D(i+1)/1000
            G=1-D(2).ln()-k*(hi+2).ln()
            if i:G=max(G,1-k*(1+2/lo).ln())
            b=max(1/(hi+2),-1-hi.ln())
            A=1/(1+k)+lo/((2+k)*(2+k+hi))
            z=G-k*(1+D('.4')*hi)
            assert z>D('1e-160')
            lower=min(lower,z*A+G*b-1-2*k/(1+lo-k))
        assert lower>D('.03')+D('1e-160')
        print('PASS d=1 flat 8000 cells; strict margin > .03')
    # Axis coefficients from integer factorial moments; independent of quadrature.
    from math import comb, factorial
    def mul(a,b):
        r=[0]*(len(a)+len(b)-1)
        for i,x in enumerate(a):
            for j,y in enumerate(b):r[i+j]+=x*y
        return r
    def sub(a,b,c=1):return [x-c*y for x,y in zip(a,b)]
    for d,expected in enumerate([[2,12,12],[2,24,108,192,144],
             [2,36,288,1248,3024,4320,2880],
             [2,48,552,3840,17280,51840,106560,138240,86400]],2):
        def m(n,j):return [comb(n,i)*factorial(i+j) for i in range(n+1)]
        T,R,S,V=[m(d-1,j) for j in range(4)]
        coeff=sub(mul(sub(mul(V,T),mul(S,R)),m(d,0)),mul(sub(mul(S,T),mul(R,R)),m(d,1)),2)
        while coeff[-1]==0:coeff.pop()
        assert coeff==expected,(d,coeff)
        print('PASS d=%d gamma=1 axis coefficients'%d,coeff)

if __name__=='__main__':
    with localcontext() as ctx:
        ctx.prec=60
        capcheck();scalar();polygon();endpoint()
