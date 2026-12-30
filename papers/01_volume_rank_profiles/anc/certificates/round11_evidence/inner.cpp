// Binary64 enclosing accelerator. No system log/exp; nearest, no fast math or FMA contraction.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>
#include <limits>
using namespace std;
static_assert(numeric_limits<double>::is_iec559);
struct I {
 double a,b;
 I(double x=0):a(x),b(x){}
 I(double x,double y):a(x),b(y){assert(x<=y);}
 double mid()const{return (a+b)*.5;}
 double w()const{return b-a;}
};
inline I pad(double x,double y) {
 double d=(max(abs(x),abs(y))*0x1p-50+1e-190);
 return {x-d,y+d};
}
inline I operator+(I x,I y){return pad(x.a+y.a,x.b+y.b);}
inline I operator-(I x){return {-x.b,-x.a};}
inline I operator-(I x,I y){return x+(-y);}
inline I operator*(I x,I y){
 double a=x.a*y.a,b=x.b*y.b,c=x.a*y.b,d=x.b*y.a;
 return pad(min(min(a,b),min(c,d)),max(max(a,b),max(c,d)));
}
inline I operator/(I x,I y){assert(y.a>0);return x*pad(1/y.b,1/y.a);}
I cut(I x,double lo,double hi){return I(max(x.a,lo),min(x.b,hi));}
I slowlog(double x){
 int e; double r=frexp(x,&e)*2;
 I u=(I(r)-1)/(I(r)+1),v=u*u,h=0;
 for(int j=33;j>0;j-=2) h=h*v+I(1)/j;
 return 2*u*h+(e-1)*I(.6931471805599452,.6931471805599455)+I(-2e-17,2e-17);
}
I lg(double x){
 static I a[129];int e;double r=2*frexp(x,&e);int i=int(128*r)-128;
 double v=1+i/128.;if(a[i].b==0)a[i]=slowlog(v);
 double u=(r-v)/(r+v),s=u*u;
 double y=2*u*(1+s*(1./3+s*(.2+s/7)));
 return a[i]+I(y-1e-16,y+1e-16)+(e-1)*I(.6931471805599452,.6931471805599455);
}
I logi(I x){assert(x.a>0);return I(lg(x.a).a,lg(x.b).b);}
I slowexp(double x){
 assert(abs(x)<256);
 I u=I(x)/256,h=1;
 for(int j=21;j>0;j--)h=1+h*u/j;
 h=h+I(-4e-21,4e-21);
 for(int j=0;j<8;j++)h=h*h;
 return h;
}
I ex(double x){
 if(x < -200) return I(0,1e-86);
 static I T[16385]; assert(abs(x)<256);int i=int(x*32); I &v=T[i+8192]; if(!v.b)v=slowexp(i/32.);
 double u=x-i/32.,a=1;for(int j=8;j>0;j--)a=1+a*u/j;
 return v*I(a-1e-14,a+1e-14);
}
I expi(I x){return I(ex(x.a).a,ex(x.b).b);}
I power(I x,I y){
 assert(x.a>=0 && y.b>=0);
 if(y.a<=0){
   assert(y.a>-1e-10);
   if(x.b==0)return I(0,1);
   I a=expi(logi(I(x.b))*y.b);
   if(x.a==0)return I(0,max(1.,a.b));
   I b=expi(logi(I(x.a))*y.b);
   return I(min(1.,b.a),max(1.,a.b));
 }
 if(x.b==0)return 0;
 if(x.a==0)return I(0,expi(lg(x.b)*y).b);
 return expi(logi(x)*y);
}
I xl(I L){
 I a=L.a>0?L.a*lg(L.a):I(0),b=L.b>0?L.b*lg(L.b):I(0);
 return I(L.a<.368 && L.b>.367 ? -.368:min(a.a,b.a),max(a.b,b.b));
}
struct J {
 I x,l,y,k;
 J(double a=0):x(a){}
 J(I a,I b=0,I c=0,I d=0):x(a),l(b),y(c),k(d){}
};
J operator+(J a,J b){return {a.x+b.x,a.l+b.l,a.y+b.y,a.k+b.k};}
J operator-(J a,J b){return {a.x-b.x,a.l-b.l,a.y-b.y,a.k-b.k};}
J operator*(J a,J b){return {a.x*b.x,a.l*b.x+a.x*b.l,a.y*b.x+a.x*b.y,a.k*b.x+a.x*b.k};}
J operator/(J a,J b){
 I r=I(1)/b.x,s=a.x*r;
 return {s,(a.l-s*b.l)*r,(a.y-s*b.y)*r,(a.k-s*b.k)*r};
}
struct Node{I x,w;};
vector<Node> nodes;
long calls=0;
// Frozen d=log(1/w); tangent w d/dl (solid), w d/dw (axis).
I phi(double x){
 if(abs(x)>.0625)return x>0?(ex(x)-1)/x:(1-ex(x))/(-x);
 I q=1;for(int i=13;i>=2;i--)q=1+q*x/i;
 return q+I(-1e-20,1e-20);
}
I sq(I x){I h=x*x;return cut(h,0,1e100);}
struct Law{J m,u,v,j,h;};
Law law(I a,J L,I k){
 J r=J(1)/J(a),s=r,t=r*r;
 J m,u,v,j,h;
 for(int i=0;i<=18;i++){
   // raw beta integrals u^(a-1) exp(L(1-u))
   J f=J(a)/J(a+i+1);
   m=m+r;u=u+r*f;v=v+r*f*J(a+1)/J(a+i+2);
   j=j-J(k)*s*r;h=h+J(k*k)*(s*s+t)*r;
   J b=J(1)/J(a+i+1);s=s+b;t=t+b*b;r=r*L*b;
 }
 I e(-1e-18,1e-18);for(J *x:{&m,&u,&v,&j,&h}) *x=*x+J(e,e);
 return {m,u/m,v/m,j/m,h/m};
}
I expwt(double t,bool d){
 if(t==0)return 0;
 if(t<1./128)return I(0,1e-52);
 I w=expi(-I(1)/t);return d?w/t:w;
}
long ct[5]={};double minA=100,minB=100,minD=100,maxRatio=0;
bool test(I T,I theta,I e,bool axis,int dep){
 ++calls;
 I w(expwt(T.a,false).a,expwt(T.b,false).b),v(expwt(T.a,true).a,expwt(T.b,true).b);
 I eta=e;
 if(!axis)eta.b=min(e.b,(8*w*T).b);
 if(eta.a>eta.b){ct[0]++;return true;}
 I k=1-eta, l=theta*w, c=(1-theta)*w;
 I b=axis?I(0):cut(power(cut(l,0,1),eta/k),0,1),L=l*b,H=theta*v*b;
 I alpha=axis?I(1):I(1)/5,dl=axis?0:1,dc=alpha-dl,rp=dl*b/k;
 J Ls(L,w*rp),Hs(H,v*rp);
 Law p=law(1+k,Ls,k),q=law(k,Ls,k);
 I exl=expi(-L),mass=p.m.x*exl,pm=w*L*mass,ps=w*(alpha*L-w*dl*b)*mass;
 // t=L+x. Sums unshifted by exp(-L) until after the loop.
 I z,j,h,a0,a1,a2,u0,u1,i0,i1,i2,o0,o1,o2,y0,y1;
 for(const Node& n:nodes){
   I x=n.x,t=cut(L+x,x.a,500),lx=logi(t),r=c+expi(k*lx);
   r=cut(r,max(w.a,min(1.,x.a)),1000);
   I y=logi(r),E=-eta*lx,K=-lx*I(phi(E.a).a,phi(E.b).b);
   I W=n.w,V=W*K,Y=y*y,wr=cut(w/r,0,1);
   z=z+W*r;j=j+W*r*y;h=h+W*r*Y;
   a0=a0+W;a1=a1+W*t;a2=a2+W*t*t;u0=u0+W*y;u1=u1+W*Y;
   i0=i0+V;i1=i1+V*t;i2=i2+V*t*t;o0=o0+V*y;o1=o1+V*Y;
   y0=y0+V*wr;y1=y1+V*wr*y;
 }
 I err(-1e-10,1e-10);
 for(I* x:{&z,&j,&h,&a0,&a1,&a2,&u0,&u1,&i0,&i1,&i2,&o0,&o1,&y0,&y1})*x=*x*exl+err;
 I Z=z+pm;
 I B=(j+mass*L*(w*p.j.x-v))/Z;
 I V=(h+mass*H*(v-2*w*p.j.x+w*T*p.h.x))/Z-sq(B);
 I hh=k*c*exl/Z, a=1+k-hh, A=1+k-hh*(eta+hh+L);
 I am=(ps*(L*p.u.x-a)+w*dc*(a1-a*a0))/Z;
 I Am=(ps*(sq(a)-A-2*a*L*p.u.x+L*L*p.v.x)+w*dc*(a2-2*a*a1+(sq(a)-A)*a0))/Z;
 I rb=mass*(alpha*L-w*dl*b),g=1-B;
 I bm=(rb*(w*(g+p.j.x)-v)+w*dc*(u0+g*a0))/Z;
 I vm=(mass*(alpha*H-v*dl*b)*(v-2*w*(g+p.j.x)+w*T*(sq(g)-1-V+2*g*p.j.x+p.h.x))
       +w*dc*(u1+2*g*u0+(sq(g)-1-V)*a0))/Z;
 J aa(a,am),AA(A,Am),gg(g,-bm),VV(V,vm),G=J(T)*gg+J(-1,T*alpha);
 J M=aa*aa-AA-2*aa*Ls*p.u+Ls*Ls*p.v;
 if(M.x.a<=0)return false;
 J m=(G*G+2*G*J(T)*p.j+J(T*T)*(p.h-1-VV))/M;
 J factor=J(k)*q.m*J(exl,-exl*w*rp);
 J C=factor*(2*G*(q.j-p.j)+J(T)*(q.h-p.h)
    -m*Hs*(Ls*(q.v-p.v)-2*aa*(q.u-p.u)));
 I NM=i2-2*a*i1+(sq(a)-A)*i0,NN=o1+2*g*o0+(sq(g)-1-V)*i0;
 I R=k*(m.x*NM-T*T*NN);
 I U=C.x;
 I rho=I(0,8);
 if(axis){
    if(R.a>0 && (eta*R-w*T*U).a>0){ct[1]++;return true;}
    if(U.a>0 && (w*T*U-eta*R).a>0 && (eta-8*w*T).b<0){ct[2]++;return true;}
    if(R.a<=0 || U.a<=0 || (U/R).b>=8)return false;
    rho=U/R;
 }else{
    if(R.b<=0 && U.a>0){ct[2]++;return true;}
    if(R.a>0){
      I rr=U/R;
      if(rr.a>8 || rr.b<0){ct[2]++;return true;}
      rho=cut(rr,0,8);
    }
 }
 I Mn=-2*am*(i1-a*i0)-Am*i0;
 I Nn=2*dc*(y1+g*y0)-2*bm*(o0+g*i0)-vm*i0;
 I edge=-2*G.x*p.j.x-T*p.h.x-m.x*H*(L*(1-p.v.x)-2*a*(1-p.u.x));
 I d=alpha*U+C.l+rho*k*(T*T*Nn-m.l*NM-m.x*Mn)-exl*(dl-k*rp)*edge;
 if(d.a>0){ct[3]++;minD=min(minD,d.a);return true;}
 if(dep>=52)cerr<<"deriv "<<d.a<<" "<<d.b<<" A "<<U.a<<" B "<<R.a<<endl;
 return false;
}
void go(I t,I theta,I e,bool axis,int dep=0){
 if(test(t,theta,e,axis,dep))return;
 if(dep>54){cerr<<"open "<<axis<<" "<<t.a<<" "<<t.b<<" "<<theta.a<<" "<<theta.b<<" "<<e.a<<" "<<e.b<<endl;exit(2);}
 double a=t.w()*6,b=theta.w()*.5,c=e.w()*(axis?8:32);
 if(a>=b && a>=c){go(I(t.a,t.mid()),theta,e,axis,dep+1);go(I(t.mid(),t.b),theta,e,axis,dep+1);}
 else if(b>=c){go(t,I(theta.a,theta.mid()),e,axis,dep+1);go(t,I(theta.mid(),theta.b),e,axis,dep+1);}
 else{go(t,theta,I(e.a,e.mid()),axis,dep+1);go(t,theta,I(e.mid(),e.b),axis,dep+1);}
}
int main(){
 double x,w;while(cin>>x>>w)nodes.push_back({pad(x,x),pad(w,w)});
 assert(nodes.size()==624);
 for(int a:{1,0})for(int i=0;i<10;i++){
    I t(i/32.,min((i+1)/32.,.2890625));
    go(t,I(0,1-a),I(0,a?51./256:5./64),a);
    long leaves=0;for(long n:ct)leaves+=n;
    assert(calls==2*leaves-(i+1+(1-a)*10));
    cout<<"axis "<<a<<" block "<<i<<" cumulative ";
    for(long n:ct)cout<<n<<" ";
    cout<<"min derivative "<<minD<<" calls "<<calls<<endl;
 }
}
