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
 assert(x.a>=0 && y.a>0);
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
J eval(I l0,I y0,I k0,bool &discard,bool origin=false){
 ++calls;
 
 J l(l0,1),y(y0,0,1),k(k0,0,0,1);
 I A,LL; J L,lambda;
 bool flat=k0.b<=.0625;
 if(flat){
   assert(l0.b<=.5);
   A=I(0,1./65536);LL=xl(A);
   L=J(A,I(0,.0005),0,I(0,.003));
   lambda=J(I(0,1./4096),I(0,.008),0,I(0,.05));
   if(l0.b==0){A=0;LL=0;L=0;lambda=0;}
 }else{
   A=power(l0,I(1)/k0);
   if(A.a>=8){discard=true;return 0;}
   if(A.b>9)return J(I(-1e30,1e30));
   LL=xl(A);
   L=J(A,power(l0,I(1)/k0-1)/k0,0,-LL/k0);
   lambda=L/k;
 }
 J P,B,C,G,H,b=1/(1+k),s=b,t=b*b;
 for(int n=0;n<=70;n++){
   J d=J(n+1)/(n+2+k);
   P=P+b; B=B+k*s*b; C=C+k*k*(s*s+t)*b;
   G=G+b*d; H=H+b*d*(n+2)/(n+3+k);
   J r=1/(n+2+k);
   b=b*L*r; s=s+r; t=t+r*r;
 }
 I err(-1e-12,1e-12);
 for(J* p:{&P,&B,&C,&G,&H}) *p=*p+J(err,err,err,err);
 if(!origin && (I(1)/(1+A*P.x)*(1+A)).b<.035){discard=true;return 0;}
 J R,F,O,T,U,W,X;
 for(const Node& node:nodes){
   I x=node.x,w=node.w,base=cut(A+x,x.a,300),lb=logi(base),a=expi(k0*lb);
   I zz=cut(a-l0,0,1e10);
   I rat=cut(A/base,0,1);
   I dk=lb-LL/base;
   I alt=(1-rat)*lb-xl(rat);
   dk=cut(dk,alt.a,alt.b);
   J z(zz,power(rat,1-k0)-1,0,a*dk);
   I q=1+y0*zz,iy=y0/q;
   J j(logi(q),iy*z.l,zz/q,iy*z.k);
   J r=J(w)*z,v=J(w)*j;
   R=R+r;F=F+v;O=O+v*j;T=T+r*j;U=U+r*j*j;
   W=W+r*J(x-1);X=X+r*J(x*(x-2));
 }
 I e(-1e-8,1e-8);
 for(J* p:{&R,&F,&O,&T,&U,&W,&X}) *p=*p+J(e,e,e,e);
 if(R.x.a<=0)return J(I(-1e30,1e30));
 J Z=1+L*P+y*R,hh=(1-l*y)/Z,h=k*hh,jj=1-hh,j=k*jj;
 if(!origin && (hh*(1-k+h+L)).x.b<.035){discard=true;return 0;}
 J g=1+(L*B-F-y*T)/Z;
 J v1=(C-2*g*B)/P,v2=O+2*g*F,v3=(U+2*g*T)/R;
 J u1=2*(jj-lambda)+(2*(1+j-L)*lambda*G+lambda*L*H)/P;
 J u3=flat? (R+l+(k+L-2*j)*(R+l-lambda*R))/R : (X+2*(L-j)*W)/(k*R);
 if(origin){u1=2*jj;u3=1+k-2*j;}
 return u1*(v3-v2)-u3*(v1-v2);
}
long stats[10]={};
void go(I l,I y,I k,int mode,int depth=0){
 bool drop=false;
 if(mode==0 && (l*y).a>1){stats[0]++;return;}
 J f=eval(l,y,k,drop,mode!=0);
 if(drop){stats[1]++;return;}
 if(mode==3 && f.x.a>0){stats[9]++;return;}
 if(mode==1 && (f.y.b<0 || f.x.a>0 || f.x.b<0)){stats[4]++;return;}
 if(mode==2 && f.x.b<0){stats[5]++;return;}
 if(!mode && f.x.a>0){stats[2]++;return;}
 if(!mode && l.a==0 && y.a>=4 && f.l.a>0){stats[3]++;return;}
 if(mode!=1 && f.x.b<1e25){
   J m=eval(l.mid(),y.mid(),k.mid(),drop,mode!=0);
   if(!drop && m.x.b<1e25){
    I z=m.x+f.l*(l-l.mid())+f.y*(y-y.mid())+f.k*(k-k.mid());
    if(!mode && z.a>0){stats[6]++;return;}
    if(mode==3 && z.a>0){stats[9]++;return;}
    if(mode==2 && z.b<0){stats[7]++;return;}
   }
 }
 if(!mode && y.a>=4){
   bool skip=false;J a=eval(0,y,k,skip,true);
   if(a.x.b<0){stats[8]++;return;}
   J b=eval(0,y.mid(),k.mid(),skip,true);
   if((b.x+a.y*(y-y.mid())+a.k*(k-k.mid())).b<0){stats[8]++;return;}
 }
 if(!mode && l.a>0 && l.b<=.125 && y.a>=4){
   J a=eval(I(0,l.b),y,k,drop);
   if(!drop && a.l.a>0){stats[3]++;return;}
 }
 if(depth>65){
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
 for(int i=0;i<=21;i++){
    if(i>=12 && i<20)continue; // existing central interval
    I k(i/32.,i==21?171./256:(i+1)/32.);
    double low=i<2?.125:0;
    go(0,I(low,4),k,3);
    go(0,I(4,8),k,1);
    go(0,I(8,1024),k,2);
    go(I(0,i<2?.5:4.125),I(low,8),k,0);
    cout<<"k32 "<<i<<" cumulative ";
    for(long n:stats)cout<<n<<" ";
    cout<<"evaluations "<<calls<<endl;
 }
}
