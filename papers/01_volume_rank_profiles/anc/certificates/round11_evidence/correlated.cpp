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
J eval(I l0,I y0,I k0,bool &discard,bool origin=false,int end=0){
 ++calls; assert(k0.a>=205./256 && k0.b<=1);
 
 J l(l0,1),y(y0,0,1),k(k0,0,0,1);
 I A,LL; J L,lambda;
   A=power(l0,I(1)/k0);
   if(A.a>=10){discard=true;return 0;}
   if(A.b>11)return J(I(-1e30,1e30));
   LL=xl(A);
   I beta=power(l0,I(1)/k0-1);
   if(end)beta=I(end<0?beta.a:beta.b);
   L=J(A,beta/k0,0,-LL/k0);
   lambda=L/k;
 J P,B,C,G,H,b=1/(1+k),s=b,t=b*b;
 for(int n=0;n<=82;n++){
   J d=J(n+1)/(n+2+k);
   P=P+b; B=B+k*s*b; C=C+k*k*(s*s+t)*b;
   G=G+b*d; H=H+b*d*(n+2)/(n+3+k);
   J r=1/(n+2+k);
   b=b*L*r; s=s+r; t=t+r*r;
 }
 I err(-1e-12,1e-12);
 for(J* p:{&P,&B,&C,&G,&H}) *p=*p+J(err,err,err,err);
 J R,F,O,T,U,W,X;
 for(const Node& node:nodes){
   I x=node.x,w=node.w,base=cut(A+x,x.a,300),lb=logi(base),a=expi(k0*lb);
   I zz=cut(a-l0,0,1e10);
   I rat=cut(A/base,0,1);
   I dk=lb-LL/base;
   I alt=(1-rat)*lb-xl(rat);
   dk=cut(dk,alt.a,alt.b);
   J z(zz,(end?beta*expi((k0-1)*lb):power(rat,1-k0))-1,0,a*dk);
   I q=1+y0*zz,iy=y0/q;
   J j(logi(q),iy*z.l,zz/q,iy*z.k);
   J r=J(w)*z,v=J(w)*j;
   R=R+r;F=F+v;O=O+v*j;T=T+r*j;U=U+r*j*j;
   W=W+r*J(x-1);X=X+r*J(x*(x-2));
 }
 double tol = y0.b<=1024 ? 1e-8 : 1e-7;
 I e(-tol,tol);
 for(J* p:{&R,&F,&O,&T,&U,&W,&X}) *p=*p+J(e,e,e,e);
 if(R.x.a<=0)return J(I(-1e30,1e30));
 J Z=1+L*P+y*R,hh=(1-l*y)/Z,h=k*hh,jj=1-hh,j=k*jj;
 J g=1+(L*B-F-y*T)/Z;
 J v1=(C-2*g*B)/P,v2=O+2*g*F,v3=(U+2*g*T)/R;
 J u1=2*(jj-lambda)+(2*(1+j-L)*lambda*G+lambda*L*H)/P;
 J u3=(X+2*(L-j)*W)/(k*R);
 if(origin){u1=2*jj;u3=1+k-2*j;}
 return u1*(v3-v2)-u3*(v1-v2);
}
long stats[10]={},visits=0;
void go(I l,I y,I k,int mode,int depth=0){
 ++visits;bool drop=false;
 if(mode==0 && (l*y).a>1){stats[0]++;return;}
 J f=eval(l,y,k,drop,mode!=0);
 if(drop){stats[1]++;return;}
 if(mode==3 && f.x.a>0){stats[9]++;return;}
 if(mode==1 && (f.y.b<0 || f.x.a>0 || f.x.b<0)){stats[4]++;return;}
 if(mode==2 && f.x.b<0){stats[5]++;return;}
 if(!mode && y.a>=6 && f.x.b<0){stats[5]++;return;}
 if(!mode && f.x.a>0){stats[2]++;return;}
 if(!mode && y.a>=6 && f.l.a>0){stats[3]++;return;}
 if(f.x.b<1e25){
   J m=eval(l.mid(),y.mid(),k.mid(),drop,mode!=0);
   if(!drop && m.x.b<1e25){
    I z=m.x+f.l*(l-l.mid())+f.y*(y-y.mid())+f.k*(k-k.mid());
    if(mode==1 && (z.a>0 || z.b<0)){stats[4]++;return;}
    if(!mode && y.a>=6 && z.b<0){stats[7]++;return;}
    if(!mode && z.a>0){stats[6]++;return;}
    if(mode==3 && z.a>0){stats[9]++;return;}
    if(mode==2 && z.b<0){stats[7]++;return;}
   }
 }
 if(!mode && y.a>=6 && l.b<=.25 && f.x.b<1e25){
   J left=eval(l,y,k,drop,false,-1),right=eval(l,y,k,drop,false,1);
   if(!drop && left.l.a>0 && right.l.a>0){stats[8]++;return;}
 }
 if(depth>85){
   cerr<<"unresolved "<<mode<<" l "<<l.a<<" "<<l.b<<" y "<<y.a<<" "<<y.b<<" k "<<k.a<<" "<<k.b<<" f "<<f.x.a<<" "<<f.x.b<<" fl "<<f.l.a<<" "<<f.l.b<<" fy "<<f.y.a<<" "<<f.y.b<<endl;
   exit(2);
 }
 double x=l.w()*(l.a<.2?5:1),z=y.w()/(1+y.a),r=k.w()*4;
 if(x>=z && x>=r){go(I(l.a,l.mid()),y,k,mode,depth+1);go(I(l.mid(),l.b),y,k,mode,depth+1);}
 else if(z>=r){go(l,I(y.a,y.mid()),k,mode,depth+1);go(l,I(y.mid(),y.b),k,mode,depth+1);}
 else {go(l,y,I(k.a,k.mid()),mode,depth+1);go(l,y,I(k.mid(),k.b),mode,depth+1);}
}
int main(){
 double x,w;
 while(cin>>x>>w)nodes.push_back({pad(x,x),pad(w,w)});
 assert(nodes.size()==320);
 for(int i=25;i<32;i++){
    I k(i==25?205./256:i/32.,(i+1)/32.);
    go(0,I(0,6),k,3);
    go(0,I(6,32),k,1);
    go(I(0,10),I(0,32),k,0);
    long leaves=0;for(long n:stats)leaves+=n;
    assert(visits==2*leaves-3*(i-24));
    cout<<"k32 "<<i<<" cumulative ";
    for(long n:stats)cout<<n<<" ";
    cout<<"visits "<<visits<<" evaluations "<<calls<<endl;
 }
}
