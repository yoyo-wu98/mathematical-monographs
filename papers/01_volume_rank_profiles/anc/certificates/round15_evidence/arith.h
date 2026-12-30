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
// Axis (0), level face (1), solid (2), projection (3), reciprocal face (4).
int d; double Y;
long calls=0, leaves[12]={};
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
 for(int i=0;i<=32;i++){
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
