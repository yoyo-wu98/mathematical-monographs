"""D15 downward and upward sums, integer mesh, no floating decisions."""
from fractions import Fraction as Q
from math import isqrt
from mpmath import mp,iv
mp.dps=iv.dps=300
I=iv.mpf
D=10**12
def layer():
    # D15: Scaled Young row b(z)=1/(1+z); J increasing by rescaling.
    n=2000;N=4000
    O=[D]
    for i in range(1,n):
        z=I(i)/n
        O.append(1+int(mp.mpf((D*(1+z)*(1-z+z*iv.log(2*z/(1+z)))).b)))
    def cap(p):
        for a,c in [(5,260),(6,275),(7,300),(8,350),(9,480),(10,800)]:
            if p*10<=a*n*N:return c*D//100
    best=Q(0);arg=0;K=n*N
    for j in range(1,N+1):
        a=0;total=0
        for i in range(1,n+1):
            l=(i-1)*(j-1);r=i*j
            f=min(cap(l+1),D*K*K//(K-l)**2)
            g=cap(r) if K==r else min(cap(r),1+D*K*K//(K-r)**2)
            a+=(2*i-1)*(1+g*n//(n+i-1))
            t=f*(2*D-O[i-1])//(2*D)-1-a*(n+i)//(4*n*i*i)
            assert t>0
            total+=1+D*D//t
        s=Q(N-j+1,N)
        k=Q('.993') if s<=Q('.7') else min(Q(1),Q('.993')+Q('.07')*(s-Q('.7')))
        phi=k/s if 2*s>=1 else Q('2.186')-Q('.4')*s
        val=Q(total*j,n*D*N)+s/phi
        if val>best:best=val;arg=j
    print('layer maximum',arg,best,float(best),flush=True)
    assert best<Q('1.006')
def root3(i,n):
    a,b=0,D
    while a+1<b:
        m=(a+b)//2
        if m**3*n<=i*D**3:a=m
        else:b=m
    return a
def late(limit):
    # tangent at a simple step function for the convex quadratic on probability ranks
    n=1000;l=Q(limit,1000)
    b=[Q(max(0,min(limit,((1540*n-2667*i)//(n+i)))),1000) for i in range(n)]
    m=sum(b)/n
    c=Q(1,2)+m*m/4
    for i,h in enumerate(b):
        x=Q(i,n)
        c+=(-h*h*(1+x)/4+l*min(0,Q(2,3)*(2*x-1)+((1+x)*h-m)/2))/n
    print('late lower',c,float(c),flush=True)
    assert c>Q('.44')
    return c
def trace():
    n=1200;N=1024
    w=[int(mp.mpf((-D*iv.log(1-I(i)/N)).b))+1 for i in range(1,N)]
    H=[];row=[]
    for i in range(n):
        H.append([(i*N+(n-i)*j,max(i*D+(n-i)*W,(i+1)*D+(n-i-1)*W)) for j,W in enumerate(w,1)])
        # b(u)=u^(-1/3)(1-0.7u); upper incoming/outgoing ratios
        x=Q(i,n);y=x+Q(1,n);c=Q('.7')
        r=Q(root3(i,n),D);R=Q(root3(i+1,n)+1,D)
        val=1-(Q(3,5)-c*x*Q(3,8)+Q(3,4)*(1-x*r)-3*c*x*(1-R))/(2*(1-c*y))
        assert val>0
        row.append(int(D*val))
    K=20*n;cut=23*n//100
    logs=[-iv.log(1-I(j)/K) for j in range(1,K)]
    offset=I(23)/77+iv.log(I(77)/100)
    cases=[(Q(5,2),1/(Q('.60')*Q('.245')))]
    data=[(-1,100,9,67),(0,60,30,65),(60,70,38,65),(70,75,42,65),(75,80,44,65),
          (80,85,46,63),(85,88,49,62),(88,91,52,56),(91,94,57,43),(94,97,60,37),(97,100,63,32)]
    for bot,top,f0,cc in data:
        start=0 if bot>=0 else cut;beta=max(bot,40);w=Q(f0,100);c=Q(cc,100)
        C=[0]*n;S=0
        for j in range(K,20,-1):
            z=K-j
            s=min(D*K//j,D*z*K*K//(j*j*(K+j)))
            if bot>=0 and cut*20<j<K:
                v=I(j)/K
                y=v+(logs[j-1]-v+offset)*100/beta
                u=(10000+beta*beta)*z
                b=D*K*K*u//(j*(j*u+10000*(j*j+(cut*20)**2)))
                s=max(s,min(D*K//j,max(b,int(mp.mpf((D/(v*y)).a)))))
            S+=s
            if (j-1)%20==0:
                i=(j-1)//20
                C[i-1]=max(D*(n-i)//(4*n),int(mp.mpf((S/(-K*iv.log(I(i)/n))).a)))
        g=Q('.35');F=[8*C[i]//10 for i in range(n)]
        for i in range(n-1,start-1,-1):
            u=Q(i,n);b=max(i+1,cut)
            weight=min(Q('.8'),D*w*((1-u)/(1-c*u))**2/C[i]) if i<n-1 else min(Q('.8'),4*w*(1-u)/(1-c)**2)
            lower=min(n-i,n*top//100)*D
            # Strengthened kernel, integral first term plus positive linear displacement.
            p=max(0,bot,40 if i>=cut else 0)
            slope=min(100*n*n*12,p*(6*n*n+4*i*n+3*i*i))
            cap=max(0,i*i-cut*cut)*D//(2*n) if bot>=0 else 0
            h=sum(i*N*D*D*n*(12*100*n**3*N+slope*(n-i-1)*j)//(12*100*n**3*N*v*max(lower,t-cap)) for j,(v,t) in enumerate(H[i],1))//N
            if i>=n//2:assert h*10>=8*D
            B=(1-weight)*h/D
            if i>=n*97//100:
                assert B>=2*g,(bot,i,float(B))
                continue
            t=max(0,bot)*(n-i-1)
            m=int(D*min(Q(n,5),w/(1-c*(1-Q(1,n)))**2)*(Q(max(40*(n-b),t),100*n))**2)
            for j in range(i,n-1):
                r=100*(n-j);v=max(r+40*max(0,j-b),t)
                m=min(m,F[j]*v*v//(r*r),D*f0*max(r-100+40*max(0,j+1-b),t)**2//(100*(100*n-cc*j)**2))
            assert m>0
            A=Q(m*row[i],D*D)
            g=Q(int(D*(g-max(0,2*g-B)**2/(4*n*A))),D)
            assert g>0
        high=1/(Q('.60')*Q('.275')) if bot<0 else Q(top,25)
        print('row',bot,top,g,'individual early',float(1/g+Q('.3')*high),flush=True)
        cases.append((1/g,high))
    peaks=[-1]+[a[0] for a in data]
    n=4000
    fallback=1/(Q('.42')*Q('.245')*Q('2.14'))+Q('2.5')
    print('fallback',fallback,float(fallback))
    assert fallback<Q('7.15')
    for m in [0,60,70,75,80,85,88,91,94,97]:
        allowed=[c for p,c in zip(peaks,cases) if p<=m]
        h=0
        for i in range(1,n+1):
            t=Q(i,n);j=t*(1-t+t*t/3)
            val=max(a+b*j for a,b in allowed)
            h+=Q((2*i-1)*(int(val*D)+1),n*n*D)
        cost=h+1/late(min(420,1000-10*m))
        print('class',m,'early',h,float(h),'TV',cost,float(cost),flush=True)
        assert cost<Q('7.15')
if __name__=='__main__':layer();trace()
