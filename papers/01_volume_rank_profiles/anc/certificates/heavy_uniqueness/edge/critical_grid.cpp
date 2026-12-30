// Rectangular certification for the critical edge. Strict IEEE arithmetic.
#ifdef NDEBUG
#error assertions required
#endif
#ifdef __FAST_MATH__
#error fast-math forbidden
#endif
#include <array>
#include <cfloat>
#include <cfenv>
#include <cmath>
#include <stdexcept>
#include <cassert>
#include <algorithm>
#include <iostream>
#include <iomanip>
#include <limits>
#include <cstdio>
#include <ctime>
#include <cstdint>
#include <bit>
#include <string>
#include <utility>
#include <vector>
using namespace std;
static_assert(FLT_EVAL_METHOD == 0 && numeric_limits<double>::is_iec559 && numeric_limits<double>::digits==53);
struct Retry {int row;};
inline void need(bool b,int i=1){if(!b)throw Retry{i};}
static const double G=0x1p-48,H=0x1p-43,TINY=0x1p-950;

// Independent variables in [-1,1]. A does not assume independence of remainders.
// r: uniform error; e: error at the center. Both include binary arithmetic.
struct A{
 double v,s,t,r,e;
 A(double z=0):v(z),s(0),t(0),r(0),e(0){}
 A(double z,double a,double b,double d,double f):
     v(z),s(a),t(b),r(d),e(f){}
 double mag()const{return (abs(s)+abs(t)+r)*(1+G)+TINY;}
 double upper()const{return (abs(v)+abs(s)+abs(t)+r)*(1+G)+TINY;}
 bool ok()const{return isfinite(v)&&isfinite(s)&&isfinite(t)&&isfinite(e)&&isfinite(r)&&r>=0&&e>=0;}
 double hi()const{return v+mag()+G*abs(v);}
 double lo()const{return v-mag()-G*abs(v);}
 A operator-()const{return A(-v,-s,-t,r,e);}
 A plus(double z,double h)const{return A(v,s,t,(r+z)*(1+G)+TINY,(e+h)*(1+G)+TINY);}
};
A band(double x,double e){return A(x,0,0,e,e);}
A operator+(const A& x,const A& y){
 double z=x.v+y.v,a=x.s+y.s,b=x.t+y.t;
 double f=G*abs(z)+TINY;
 return A(z,a,b,(x.r+y.r+f+G*(abs(a)+abs(b)))*(1+G)+TINY,
    (x.e+y.e+f)*(1+G)+TINY);
}
A operator-(const A& x,const A& y){return x+(-y);}
A operator*(const A& x,double k){
 double v=x.v*k,a=x.s*k,b=x.t*k,u=G*abs(v)+TINY;
 return A(v,a,b,(abs(k)*x.r+u+G*(abs(a)+abs(b)))*(1+G)+TINY,
   (abs(k)*x.e+u)*(1+G)+TINY);
}
A operator*(double k,const A& x){return x*k;}
A operator*(const A& x,const A& y){
 double z=x.v*y.v,a=x.s*y.v,b=x.v*y.s,c=x.t*y.v,d=x.v*y.t;
 double f=G*abs(z)+TINY,X=abs(x.v),Y=abs(y.v);
 double t=G*(abs(a)+abs(b)+abs(c)+abs(d));
 return A(z,a+b,c+d,(f+t+X*y.r+Y*x.r+x.mag()*y.mag())*(1+G)+TINY,
  (f+X*y.e+Y*x.e+x.e*y.e)*(1+G)+TINY);
}
// Central value and slope known to absolute errors cv,cs; B bounds the second order remainder
// coefficient about x.v (the reciprocal uses its exact expansion). e<=mag is not assumed.
A local(const A& x,double val,double sl,double cv,double cs,double B){
 double a=sl*x.s,b=sl*x.t,R=x.mag();
 double r=(cv+G*(abs(a)+abs(b))+abs(sl)*x.r+cs*R+B*R*R)*(1+H)+TINY;
 double e=(cv+(abs(sl)+cs)*x.e+B*x.e*x.e)*(1+H)+TINY;
 return A(val,a,b,r,e);
}
A recip(const A& x){
 double a=abs(x.v),l=(a-max(x.mag(),x.e))*(1-G)-TINY;
 need(l>0,2);
 double v=1/x.v,s=-v*v;
 return local(x,v,s,G*abs(v),G*abs(s),abs(s)/l*(1+G));
}
A operator/(const A& x,const A& y){return x*recip(y);}
A sq(const A& x){return x*x;}
A radical(const A& x){
 double l=(x.v-max(x.mag(),x.e))*(1-G)-TINY;
 need(l>0,3);
 double a=sqrt(x.v),s=.5/a;
 return local(x,a,s,G*a,G*s,.126/(l*sqrt(l)));
}
// Argument reduction uses exact division by powers of two.
double ex0(double t){
 need(abs(t)<704,4);
 if(t==0)return 1;
 int k=0;while(abs(t)>.25){t*=.5;++k;}
 double u=1;for(int i=13;i>0;--i)u=1+t*u/i;
 while(k--)u*=u;
 return u;
}
double expE(double t){return 0x1p-47*max(1.,abs(t)*8);}
A ex(const A& x){
 double a=ex0(x.v),d=expE(x.v)*a;
 double r=max(x.mag(),x.e);
 double B=a*(r<.21?.63:r<.6?.92:r<1?1.37:ex0(r)*.51);
 return local(x,a,a,d,d,B);
}
double ln0(double x){
 int k; double m=frexp(x,&k)*2;
 double u=(m-1)/(m+1),z=u*u,p=0;
 for(int i=18;i>=0;--i)p=1./(2*i+1)+z*p;
 return 2*u*p+(k-1)*0x1.62e42fefa39efp-1;
}
A ln(const A& x){
 double l=(x.v-max(x.mag(),x.e))*(1-G)-TINY;
 need(l>0,5);double v=ln0(x.v),sl=1/x.v;
 return local(x,v,sl,(1+abs(v))*0x1p-47,sl*G,.501/(l*l));
}
// u, u' for expm1(x)/x and v,v' for log1p(y)/y, close to zero only
pair<A,A> smallU(const A& x){
 A u=1,v=0;need(x.upper()<.55,6);
 for(int i=16;i>=1;--i){
   double c=1./(i+1);A ci=band(c,G*c);
   v=(u+x*v)*ci;u=1+(x*u)*ci;
 }
 return {u.plus(1e-18,1e-18),v.plus(1e-16,1e-16)};
}
pair<A,A> smallV(const A& y){
 need(y.upper()<.39,7);
 // v(y)=atanh r * 2/y with r=y/(2+y)
 A b=recip(2+y),r=y*b,a=r*r,f=0,g=0;
 for(int i=16;i>=0;--i){
   double v=1./(2*i+1);
   g=f+a*g;f=band(v,G*v)+a*f;
 }
 A v=2*b*f,h=2*b*(4*b*b*r*g-b*f);
 return {v.plus(1e-20,1e-20),h.plus(1e-17,1e-17)};
}
enum {Y0,Y1,Yz,Yv,Y2,Yk,NY};
enum {IZ,IA,ID,IU,IM,IP,NX,IV=NX};
using Vars=array<A,NX>;
struct Raw{
 A a[NY][NX+1]{};
 void add(const Raw& b,const A& scale){for(int i=0;i<NY;i++)for(int j=0;j<=NX;j++)
     a[i][j]=a[i][j]+b.a[i][j]*scale;}
 void error(double delta){for(auto& row:a)for(auto& x:row)x=x.plus(delta,delta);}
};
struct Layer{
 A z,a,D,U,m,p;
 explicit Layer(Vars x):z(x[0]),a(x[1]),D(x[2]),U(x[3]),m(x[4]),p(x[5]){}
 // derivatives at fixed t
 void prefix(Raw& R,const A& t,const A& wt)const{
   A x=p*t,J,F,Jz,Jp,Fz,Fp,Z;
   if(x.v<=.30){
     auto [u,v]=smallU(x);
     A y=z*x*u;
     auto [c,g]=smallV(y);
     A B=recip(1+y);
     J=z*t*u*c;
     Jz=t*u*B;F=z*Jz;Fz=Jz*B;
     Z=(z+y)*B;
     Jp=sq(t)*z*(v*c+u*g*z*(u+x*v));
     Fp=sq(t)*z*(v-z*u*u)*B*B;
   }else{
     A ip=recip(p);
     A E=ex(x)-1,T=1+z*E,B=recip(T);
     Z=z*(1+E)*B;
     J=ln(T)*ip;Jz=E*B*ip;F=z*Jz;Fz=Jz*B;
     Jp=(Z*t-J)*ip; Fp=(t*Z*B-F)*ip;
   }
   A v=t-a,g=1+J-D,w=ex(J-t)*wt;
   A jm=t*(a-.5*t),d0=.5*J*J+J-D*(1+J)+m*jm;
   A y=w*d0,y1=y*F,E=p*Jp;
   A yv=w*v,yv2=yv*v;
   A za=(y+w*g)*Jz,pa=(y+w*g)*Jp;
   A ea=w*(m*t),ed=-w*(1+J),em=w*jm;
   A Ez=t*Z*(1-Z)/(z*(1-z))-Jz;
   auto add=[&](int i,int k,const A& V){R.a[i][k]=R.a[i][k]+V;};
   add(Y0,IV,y);add(Y1,IV,y1);
   add(Y0,IZ,za);add(Y1,IZ,za*F+y*Fz);
   add(Y0,IP,pa);add(Y1,IP,pa*F+y*Fp);
   add(Y0,IA,ea);add(Y0,ID,ed);add(Y0,IM,em);
   add(Y1,IA,ea*F);add(Y1,ID,ed*F);add(Y1,IM,em*F);
   add(Yz,IV,w);add(Yz,IZ,w*Jz);add(Yz,IP,w*Jp);
   add(Yv,IV,yv);add(Yv,IZ,yv*Jz);add(Yv,IP,yv*Jp);add(Yv,IA,-w);
   add(Y2,IV,yv2);add(Y2,IZ,yv2*Jz);add(Y2,IP,yv2*Jp);add(Y2,IA,-2*yv);
   // Yk = integral of D/2 times (tz-j); derivatives by convective evaluation.
   add(Yk,IV,y*E);
   add(Yk,IZ,za*E+y*Ez);
   add(Yk,IP,pa*E+y*(t*t*Z*(1-Z)-Jp));
   add(Yk,IA,ea*E);add(Yk,ID,ed*E);add(Yk,IM,em*E);
 }
 void tail(Raw& R,const A& t,const A& wt)const{
   A v=t-a,mj=t*(.5*t-a);
   A g=radical(1+D*D+2*m*mj);
   A w=wt*ex(g+D-1-t);
   A b=w/g,d=b*D+w,u=-m*t*b,l=b*mj;
   auto add=[&](int i,int k,const A& V){R.a[i][k]=R.a[i][k]+V;};
   for(int i:{Yz,Yv,Y2}){
     add(i,IV,w);add(i,ID,d);add(i,IA,u);add(i,IM,l);
     if(i==Yz)add(Yv,IA,-w);
     if(i==Yv)add(Y2,IA,-2*w);
     w=w*v;d=d*v;u=u*v;l=l*v;
   }
 }
};
constexpr int N=40;
array<double,N> xg,wg;
unsigned long long panels=0;
void panel(Raw& v,const Layer& y,double l,double r,bool tail){
 A c=A(r)-l;
 ++panels;
 for(int i=0;i<N;i++){
   A t=A(l)+c*band(xg[i],0x1p-54),w=c*band(wg[i],0x1p-57);
   if(tail)y.tail(v,t,w);else y.prefix(v,t,w);
 }
}
struct Stats {
 A y[7][NX+1]{}; // 4 equations, normalized A, K, ell
};
Stats integrate(const Vars& x){
 Layer f(x);
 auto [z,a,D,U,m,p]=f;
 need(z.lo()>.01 && z.hi()<.75 && a.lo()>.95 && a.hi()<4 && D.lo()>.1 && D.hi()<4 &&
     U.lo()>1 && U.hi()<11 && m.lo()>.28 && m.hi()<.64 && p.hi()<1.03,8);
 A E=ex(U),V=1+z*(E-1),JL=ln(V),g=JL+p*(1-D),r=U-p*a;
 auto ZL=z*E/V;
 A C=1+D*D-m*a*a;
 Stats stats;
 auto& v=stats.y;
 v[3][IV]=g*g-m*U*(U-2*p*a)-p*p*(1+D*D);
 v[3][IZ]=2*g*(E-1)/V;v[3][IU]=2*g*ZL-2*m*r;
 v[3][IP]=2*g*(1-D)+2*m*U*a-2*p*(1+D*D);
 v[3][IM]=U*(2*p*a-U);v[3][IA]=2*m*U*p;v[3][ID]=-2*p*(JL+p);
 need(JL.hi()<.83*U.lo(),9);
 const bool cut=U.v>430*p.v;
 double B=cut?395.:U.v/p.v;
 if(cut)need(U.lo()>400.0001*p.hi(),10);
 need(B>3 && B<435 && B*p.hi()<13 && p.lo()>-1.e-12,11);
 Raw W;
 for(double l=0;l<B;){
   double r1=min({B,l+1.99/p.hi(),l+1.7*(l+2.98)});need(r1>l);
   panel(W,f,l,r1,false);
   l=r1;
 }
 if(!cut){
   A ip=recip(p);
   A L=U*ip;
   need(L.lo()>2*a.hi()&&L.hi()<600&&p.lo()>.0021,12);
   need(B>a.hi()+.91 && C.upper()<.46*m.lo()*(B-a.hi())*(B-a.hi()),13);
   for(double l=B;l<490;){
     double r1=min(490.,l+.46*(l-a.hi()));need(r1>l);
     panel(W,f,l,r1,true);
     l=r1;
   }
   // Derivatives integrate at fixed t. Only the difference between the
   // centered and varied endpoints remains, apart from the jump term.
   A h=L-B;
   A t=B+h*band(.5,.5);
   need(t.lo()>a.hi() && p.hi()*t.hi()<14,14);
   Raw R;
   f.prefix(R,t,h);f.tail(R,t,-h);
   W.add(R,1.);
   A gs=radical(m*r*r+p*p*C);
   A eb=ex((JL-U)*ip),w2=ex((gs-U)*ip+D-1);
   A w1=eb;
   A cur=.5*v[3][IV]*ip*ip*w1;
   A H1=(1-recip(V))*ip;
   A B2=L-a;
   A G0=(w1-w2);
   A edge[NY]={cur,cur*H1,G0,G0*B2,G0*B2*B2,cur*(ZL*L-JL*ip)};
   for(int i=0;i<NY;i++){
     // Corrections for all points, including those off the four equations
     W.a[i][IU]=W.a[i][IU]+edge[i]*ip;
     W.a[i][IP]=W.a[i][IP]-edge[i]*ip*L;
   }
 }
 W.error(cut?1.e-11:2.e-14);
 auto& w=W.a;
 auto B2=w[Y2][IV]/w[Yz][IV];
 auto ps=2*w[Yk][IV]/w[Yz][IV];
 for(int k=0;k<=NX;k++){
    v[0][k]=w[Y0][k];v[1][k]=w[Y1][k];v[2][k]=w[Yv][k];
    if(k==IV)continue;
    v[4][k]=(w[Y2][k]-B2*w[Yz][k])/w[Yz][IV];
    v[6][k]=(k==IM? a*a:k==IA?2*m*a:k==ID?-2*D:A(0));
    v[5][k]=v[6][k]-(k==IM?1:0)-
        (2*w[Yk][k]-ps*w[Yz][k])/w[Yz][IV];
 }
 v[4][IV]=B2;
 v[6][IV]=m*a*a-D*D;
 v[5][IV]=v[6][IV]-1-m-ps;
 for(auto& row:v)for(auto& h:row)need(h.ok(),24);
 return stats;
}
using Row=array<double,4>;
using Mat=array<Row,4>;
using Pair=array<double,2>;
using Direction=array<Pair,4>;
Mat invert(Mat x){
 Mat y{};for(int i=0;i<4;i++)y[i][i]=1;
 for(int i=0;i<4;i++){
   int p=i;
   for(int j=i+1;j<4;j++)if(abs(x[j][i])>abs(x[p][i]))p=j;
   swap(x[i],x[p]);swap(y[i],y[p]);
   double h=x[i][i];need(abs(h)>1.e-15,15);
   for(int j=0;j<4;j++){x[i][j]/=h;y[i][j]/=h;}
   for(int k=0;k<4;k++)if(k!=i){
     h=x[k][i];
     for(int j=0;j<4;j++){x[k][j]-=h*x[i][j];y[k][j]-=h*y[i][j];}
   }
 }
 return y;
}
struct Probe{
 double Am=0,Ap=0,Kp=0,ratio=0,as=0,ks=0,minH=0,minXp=0;
 double am=0,xp=0,corner=0,step=0,amin=0,k0=0,kh=0,low=0,rate=0;
 A AA,KK,AM,AP,KP,KM,EM,EP,LX,EL;
 A sJ[4][NX+1]{},direction[2][4]{};
};
using Center=array<double,6>;
void check(Center xc,Direction U, Pair ds,Row rad,Probe& Q,bool dbg=false){
 Vars x;for(int j=0;j<4;j++){
    double a=U[j][0]*ds[0],b=U[j][1]*ds[1];
    double e=(abs(a)+abs(b))*G+TINY;
    x[j]=A(xc[j],a,b,(rad[j]+e)*(1+G),0);
 }
 x[4]=A(xc[4],ds[0],0,0,0);
 x[5]=A(xc[5],0,ds[1],0,0);
 auto V=integrate(x);
 auto& y=V.y;Mat B;
 for(int i=0;i<4;i++)for(int j=0;j<4;j++)B[i][j]=y[i][j].v;
 auto C=invert(B);
 for(int i=0;i<4;i++)for(int k=0;k<=NX;k++)Q.sJ[i][k]=y[i][k];
 A M[4][4]{},R[2][4]{},F[4]{};
 for(int i=0;i<4;i++)for(int k=0;k<4;k++){
    F[i]=F[i]+C[i][k]*band(y[k][IV].v,y[k][IV].e);
    for(int j=0;j<4;j++)M[i][j]=M[i][j]-C[i][k]*y[k][j];
    for(int j=0;j<2;j++)R[j][i]=R[j][i]-C[i][k]*y[k][4+j];
 }
 double worst=0,contraction=0;
 for(int i=0;i<4;i++){
   double u=0,bound=F[i].upper();
   for(int j=0;j<2;j++){
     for(int k=0;k<4;k++)R[j][i]=R[j][i]+M[i][k]*U[k][j];
     A r=R[j][i];
     // error along the segment (parameters measured relative to the center)
     bound+=ds[j]*(abs(r.v)+.5*(abs(r.s)+abs(r.t))+r.r);
   }
   M[i][i]=M[i][i]+1;
   for(int k=0;k<4;k++)u+=M[i][k].upper()*rad[k];
   if(dbg)printf("row %d center error %.3g change %.3g gain %.4g box %.3g\n",
      i,F[i].upper(),bound,u/rad[i],rad[i]);
   need(isfinite(u+bound)&&rad[i]>1e-15,26);
   worst=max(worst,(u+bound)/rad[i]);contraction=max(contraction,u/rad[i]);
 }
 Q.ratio=worst;
 need(worst<.88,16);
 // Bound the response error (I-M)^(-1)R uniformly on the whole rectangle.
 A out[3][2]{};
 for(int j=0;j<2;j++){
   double g=0;A b[4]{},a[4]{};
   for(int i=0;i<4;i++)g=max(g,R[j][i].upper()/rad[i]);
   for(int i=0;i<4;i++)a[i]=band(0,1.00001*g*rad[i]/(1-1.000001*contraction));
   for(int l=0;l<9;l++){
      for(int i=0;i<4;i++){
         b[i]=R[j][i];
         for(int k=0;k<4;k++)b[i]=b[i]+M[i][k]*a[k];
      }
      for(int i=0;i<4;i++)a[i]=b[i];
   }
   for(int i=0;i<4;i++)Q.direction[j][i]=U[i][j]+a[i];
   for(int i=0;i<3;i++){
     A h=y[i+4][4+j];
     for(int k=0;k<4;k++)h=h+y[i+4][k]*(U[k][j]+a[k]);
     out[i][j]=h;
   }
 }
 A p=x[5],m=x[4],aa=y[4][IV],K=y[5][IV],ell=y[6][IV];
 A Am=out[0][0],Ap=out[0][1],Kp=out[1][1],Xp=aa-1+p*Ap;
 A H0=Xp*Xp-p*Am*Kp;
 Q.AA=aa;Q.KK=K;Q.AM=Am;Q.AP=Ap;Q.KP=Kp;Q.KM=out[1][0];Q.EM=out[2][0];Q.EP=out[2][1];
 Q.LX=Xp;Q.EL=ell;
 need(Am.ok() && Ap.ok()&& Kp.ok()&&Xp.ok()&&H0.ok()&&out[1][0].ok()&&out[2][0].ok(),25);
 need((out[1][0]-Xp).lo()<=0 && (out[1][0]-Xp).hi()>=0,27);
 need((out[2][0]-aa).lo()<=0 && (out[2][0]-aa).hi()>=0,28);
 Q.Am=Am.v;Q.Ap=Ap.v;Q.Kp=Kp.v;Q.as=aa.v;Q.ks=K.v;Q.minH=H0.lo();Q.minXp=Xp.lo();
 if(dbg){
    auto show=[](const char*t,A x){printf("%s %.7g [% .7g,% .7g] +-%.3g\n",t,x.v,x.lo(),x.hi(),x.mag());};
    show("A",aa);show("K",K);show("Am",Am);show("Km",out[1][0]);show("Xp",Xp);
    show("Kp",Kp);show("H",H0);
 }
 Q.am=Am.lo();Q.xp=Xp.lo();Q.corner=1e6;Q.step=1e6;Q.amin=1e6;
 Q.k0=Q.kh=Q.low=Q.rate=1e6;
 need(Q.am>4.01 && Q.xp>.81,17);
 if(!(K.lo()>0 || K.hi()<0)){
    Q.corner=H0.lo();
    Q.amin=aa.lo()-1;
    Q.step=Q.corner/Xp.hi();
    need(Q.corner>12.1&&Q.amin>5.01&&aa.hi()<7.49&&Q.step>2.51&&m.lo()>.49001&&m.hi()<.61999,18);
 }
 if(m.lo()<=19./64){
    A S=aa-1,P=1+m-ell;
    A gap=2*(P+m*S)-(1+sq(radical(1+2*S)-1));
    Q.low=gap.lo();
    Q.rate=P.lo()-.5;
    Q.k0=-K.hi();
    need(Q.rate>.15&&gap.lo()>.15&&Q.k0>.69&&S.hi()<2.24,19);
 }
 if(m.hi()>=.625){Q.kh=K.lo();need(Q.kh>.0201,20);}
}
// Numerical predictors only; they never certify a sign or a location.
constexpr int KX=42,KY=128;
Row grid[KX+1][KY+1]{};
template<int n>
array<double,n> weights(double x,int i,bool deriv,double scale=1.){
 array<double,n> y{};
 for(int k=0;k<n;k++){
   double s=1,t=0,den=1;
   for(int j=0;j<n;j++)if(j!=k){t=s+t*(x-i-j);s*=x-i-j;den*=k-j;}
   y[k]=(deriv?t*scale:s)/den;
 }
 return y;
}
void guess(Center& c,Direction& u){
 double x=(c[4]-19./64)*128,y=KY*sqrt(c[5]);
 int i=clamp(int(x)-3,0,KX-7),j=clamp(int(y)-3,0,KY-7);
 auto a=weights<8>(x,i,false),b=weights<8>(y,j,false);
 auto s=weights<8>(x,i,true,128),t=weights<8>(y,j,true,KY/(2*sqrt(c[5])));
 for(int k=0;k<4;k++){
   double v=0,m=0,p=0;
   for(int h=0;h<8;h++)for(int l=0;l<8;l++){
      double w=grid[i+h][j+l][k];
      v+=a[h]*b[l]*w;m+=s[h]*b[l]*w;p+=a[h]*t[l]*w;
   }
   c[k]=v;u[k]={m,p};
 }
}
struct Count{
 long long visits=0,leaves=0,miss=0;
 double maxgain=0;
 array<long long,32> bad{};
 int depth=0;
 array<double,9> minima{};
 Count(){minima.fill(1.e8);}
 void record(const Probe& q){
   ++leaves;maxgain=max(maxgain,q.ratio);
   array<double,9> v{q.am,q.xp,q.corner,q.step,q.amin,q.k0,q.kh,q.low,q.rate};
   for(int i=0;i<9;i++)minima[i]=min(minima[i],v[i]);
 }
 void display(int n){
   cout<<"slab "<<n<<" visited "<<visits<<" leaves "<<leaves<<" failed "<<miss
       <<" height "<<depth<<" factor "<<maxgain<<" bounds";
   for(double x:minima)cout<<" "<<x;
   cout<<" splits";
   for(int i=0;i<32;i++)if(bad[i])cout<<" "<<i<<":"<<bad[i];
   cout<<" panels "<<panels<<" CPU "<<double(clock())/CLOCKS_PER_SEC<<endl;
 }
 void verify(double l,double r,double b,double e,int level){
   visits++;
   depth=max(depth,level);
   double m=(l+r)*.5,p=(b+e)*.5,h=(r-l)*.5,g=(e-b)*.5;
   assert(m>l&&m<r&&p>b&&p<e&&l==m-h&&r==m+h&&b==p-g&&e==p+g&&level<=38);
   double w=g/((p+.04)*2.25),t=max(h,w);
   int rc=0;
   if(t<.0013){
     Center c={0,0,0,0,m,p};
     Direction u;guess(c,u);Row rad;
     double f=1080*t*t;
     for(int i=0;i<4;i++)rad[i]=f*c[i];
     Probe q;
     try{check(c,u,{h,g},rad,q);record(q);return;}
     catch(Retry re){rc=re.row;}
   }
   if(level>=36 || visits>=1250000){
     miss++;
     if(miss<=4)cerr<<setprecision(14)<<"failed "<<m<<" "<<p<<" "<<h<<" "<<g<<" "<<rc<<"\n";
     return;
   }
   ++bad[rc];
   if(h>w){verify(l,m,b,e,level+1);verify(m,r,b,e,level+1);}
   else{verify(l,r,b,p,level+1);verify(l,r,p,e,level+1);}
 }
};
void load(int mode){
 for(int i=0;i<N;i++){
   uint64_t x,w;cin>>x>>w;xg[i]=bit_cast<double>(x);wg[i]=bit_cast<double>(w);
   assert(cin&&xg[i]>0&&xg[i]<1&&wg[i]>0);
 }
 if(mode)for(auto& row:grid)for(auto& a:row)for(auto& y:a){cin>>y;assert(cin&&isfinite(y)&&y>0);}
}
#ifndef GRID_HEADER
int main(int argc,char**argv){
 assert(fegetround()==FE_TONEAREST&&argc>=2);
 string mode=argv[1];cout<<setprecision(11);
 if(mode=="audit"){
    load(0);Center c;Direction u;Pair h;double tol;int dbg;
    while(cin>>dbg>>tol>>h[0]>>h[1]){
       for(auto& x:c)cin>>x;
       for(auto& v:u)cin>>v[0]>>v[1];
       assert(cin);Row r;
       for(int i=0;i<4;i++)r[i]=tol*c[i];
       Probe q;int rc=0;
       try{check(c,u,h,r,q,dbg);}catch(Retry rr){rc=rr.row;}
       cout<<rc<<' '<<q.ratio;
       for(auto a:{q.AA,q.EL,q.KK,q.AM,q.AP,q.KP,q.KM,q.EM,q.EP}){
         cout<<' '<<setprecision(17)<<a.v<<' '<<a.mag()<<' '<<a.e;
       }
       cout<<'\n';
    }
    return 0;
 }
 load(1);
 unsigned bugs=0;
 for(int j=1;j<argc;j++){
   int i=stoi(argv[j]);assert(i>=19&&i<40);
   panels=0;Count c;c.verify(i/64.,(i+1)/64.,0.,1.,0);c.display(i);
   if(c.miss||c.visits!=2*c.leaves-1)bugs++;
 }
 return bugs?1:0;
}

#endif
