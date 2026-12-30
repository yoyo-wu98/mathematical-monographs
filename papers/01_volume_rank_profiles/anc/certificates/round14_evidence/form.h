// Three shared unit variables plus a symmetric interval error. All scale
// terms in round() are absolute; no dependence on relative cancellation.
#include "arith.h"
struct F {
 double c,x,y,z,e;
 F(double v=0):c(v),x(0),y(0),z(0),e(0){}
 F(I a):F(a.mid()){e=max(c-a.a,a.b-c)*1.000000000000001+1e-160;}
 F(double v,double i,double j,double k,double r):c(v),x(i),y(j),z(k),e(r){}
 double lin()const{return abs(x)+abs(y)+abs(z);}
 double rad()const{return (lin()+e)*1.000000000000002+1e-160;}
 double size()const{return abs(c)+lin()+e;}
 I range()const{double r=rad();return pad(c-r,c+r);}
};
F var(I a,int i){
 F b(a);if(i==0)b.x=b.e;else if(i==1)b.y=b.e;else b.z=b.e;b.e=0;return b;
}
inline F operator+(F a,F b){
 return {a.c+b.c,a.x+b.x,a.y+b.y,a.z+b.z,a.e+b.e+2e-14*(a.size()+b.size())+1e-160};
}
inline F operator-(F a){return {-a.c,-a.x,-a.y,-a.z,a.e};}
inline F operator-(F a,F b){return a+(-b);}
inline F operator*(F a,F b){
 return {a.c*b.c,a.x*b.c+a.c*b.x,a.y*b.c+a.c*b.y,a.z*b.c+a.c*b.z,
   abs(a.c)*b.e+abs(b.c)*a.e+(a.lin()+a.e)*(b.lin()+b.e)+3e-14*a.size()*b.size()+1.e-160};
}
struct Split {};
inline F operator/(F a,F b){
 I q=b.range();if(q.a<=0)throw Split();
 double m=a.c/b.c;
 F t=a-F(m)*b;
 double v=1/b.c;
 F r=F(m)+t*F(v);
 r.e+=t.size()*(b.rad()/q.a+1e-14)*v*1.00000000000001+1e-160;
 return r;
}
F tight(F a,I b){
 I v=a.range();
 if(v.a>b.b||v.b<b.a){cerr<<"bad intersection "<<v.a<<" "<<v.b<<" "<<b.a<<" "<<b.b<<endl;abort();}
 if(v.w()>1.7*b.w())return F(b);
 return a;
}
F logf(F a,I b){
 if(b.a<=0)throw Split();
 if(a.c<=0||a.rad()>.75*a.c)return F(logi(b));
 F f=F(lg(a.c))+(a-a.c)*F(pad(1/a.c,1/a.c));
 double v=a.rad()/a.c;
 f.e+=.50000000000001*v*v/(1-v)+1e-160;
 return f;
}
F expf(F a){
 double r=a.rad();
 if(r>.8)return F(expi(a.range()));
 F b=F(1)+(a-a.c);b.e+=r*r*(.50000000000001+.22*r)+1e-160;
 return F(ex(a.c))*b;
}
F phif(F a){
 I q=a.range();
 if(a.rad()>.4)return F(I(phi(q.a).a,phi(q.b).b));
 if(abs(a.c)>.51)return a.c>0?(expf(a)-1)/a:(1-expf(a))/(-a);
 F b=1;
 for(int i=13;i>=2;i--)b=1+b*a*F(pad(1./i,1./i));
 b.e+=5e-11;return b;
}
struct A {
 F x,l;
 A(double a=0):x(a){}
 A(F a,F b=0):x(a),l(b){}
};
A operator+(A a,A b){return {a.x+b.x,a.l+b.l};}
A operator-(A a,A b){return {a.x-b.x,a.l-b.l};}
A operator*(A a,A b){return {a.x*b.x,a.l*b.x+a.x*b.l};}
A operator/(A a,A b){F x=a.x/b.x;return {x,(a.l-x*b.l)/b.x};}
struct Beta {A m,u,v,j,h;};
Beta beta0(F a,A L,F k,int N){
 A r=A(1)/A(a),s=r,t=r*r;
 A m,u,v,j,h;
 for(int i=0;i<=N;i++){
   A f=A(a)/A(a+i+1);
   m=m+r;u=u+r*f;v=v+r*f*A(a+1)/A(a+i+2);
   j=j-A(k)*s*r;h=h+A(k*k)*(s*s+t)*r;
   A b=A(1)/A(a+i+1);s=s+b;t=t+b*b;r=r*L*b;
 }
 for(A *x:{&m,&u,&v,&j,&h}) {x->x.e+=1e-12;x->l.e+=1e-12;}
 return {m,u/m,v/m,j/m,h/m};
}
