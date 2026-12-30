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
J logj(J z){return {logi(z.x),z.l/z.x,z.y/z.x,z.k/z.x};}
J widen(J z,double e){I a(-e,e);return z+J(a,a,a,a);}
struct Out {J f,D;bool valid=false,drop=false;};
Out test(I l0,I y0,I g0,int mode){
 ++calls;
 bool rev=mode==4,proj=mode==3;
 J g(g0,0,0,1),l(l0,1),y(y0,0,1),k=d*g;
 I A=power(l0,I(1)/g0);
 if(A.a>=12)return {0,0,false,true};
 if(A.b>13)return {};
 I LL=xl(A);
 J L(A,power(l0,I(1)/g0-1)/g0,0,-LL/g0);
 J P,G,H,B,C,b=1/(1+k),s=b,t=b*b;
 if(!l0.b){P=b;B=b*k*s;C=b*k*k*(s*s+t);G=b/(2+k);H=2*G/(3+k);}
 else{
  for(int n=0;n<=88;n++){
   J h=J(n+1)/(n+2+k);
   P=P+b;G=G+b*h;H=H+b*h*(n+2)/(n+3+k);
   B=B+b*k*s;C=C+b*k*k*(s*s+t);
   J r=1/(n+2+k);b=b*L*r;s=s+r;t=t+r*r;
  }
  for(J *p:{&P,&G,&H,&B,&C}) *p=widen(*p,1e-12);
 }
 J T,R,X,F,O,V,W,H0,H1,K0,K1;
 // Use a fixed centering constant for the log moments throughout each box.
 I mid=expi(g0*logi(1+A))-l0;
 J offset=rev?J(0):J(d*lg(1+y0.mid()*max(0.,mid.mid())).mid());
 for(auto &node:nodes){
   I x=node.x,base=cut(A+x,x.a,500),lb=logi(base),a=expi(g0*lb);
   I zz=cut(a-l0,0,100);
   I rat=cut(A/base,0,1),dk=lb-LL/base,alt=(1-rat)*lb-xl(rat);
   dk=cut(dk,alt.a,alt.b);
   J z(zz,power(rat,1-g0)-1,0,a*dk);
   J q=rev?y+z:1+y*z;
   if(q.x.a<=0)return {};
   J v=J(node.w)*(d==2?q:q*q),r=v*z;
   T=T+v;R=R+r;X=X+v*J(x);
   if(proj)continue;
   J j=d*logj(q)-offset;
   F=F+v*j;O=O+v*j*j;V=V+r*j;W=W+r*j*j;
   // x (L+x)^(g-1), using its regular derivatives
   I frac=cut(x/base,0,1);
   J m(frac*a,(g0-1)*frac*power(rat,1-g0)/g0,0,frac*a*(lb-(g0-1)*(rat*lb+xl(rat))/g0));
   J h=J(node.w)*m*(d==2?J(1):q);
   J h0=h*(d-1)*(rev?J(1):y),h1=h*(rev?y+d*z:1+d*y*z);
   H0=H0+h0;H1=H1+h1;K0=K0+h0*J(x);K1=K1+h1*J(x);
 }
 for(J *p:{&T,&R,&X,&F,&O,&V,&W,&H0,&H1,&K0,&K1}) *p=widen(*p,1e-9);
 if(P.x.a<=0||T.x.a<=0||R.x.a<=0)return {};
 J Z=rev?y*T+R:L*P+T+y*R;
 if(Z.x.a<=0)return {};
 J h=k*(rev?y:1-l*y)*T/Z,j=k-h;
 J D=h/k*(L-j+X/T);
 if(proj)return {0,D,true};
 J b0=rev?(y*F+V)/Z:(y*V+F-L*(B+P*offset))/Z;
 J a0=1-b0;
 J u2=g*(K0+2*(L-j)*H0)/T,u3=g*(K1+2*(L-j)*H1)/R-u2;
 J u1=L*(2*(1+j-L)*G+L*H)/P+2*(j-L)-u2;
 J v2=(O+2*a0*F)/T,v3=(W+2*a0*V)/R-v2;
 J v1;
 if(rev){
   if(u3.x.a<=0)return {};
   I r=d*lg(y0.b),m=B.x/P.x;
   if((r-m+a0.x).b>=0)return {};
   I low=(C.x/P.x-2*r*m+r*r+2*a0.x*(r-m))-v2.x;
   I v=u1.x*v3.x-u3.x*I(low.a);
   return {J(v),D,true};
 }
 v1=(C-2*(a0-offset)*B)/P+offset*(offset-2*a0)-v2;
 return {u1*v3-u3*v1,D,true};
}
void go(I l,I y,I g,int mode,int dep=0){
 if((mode==2||mode==3)&&(l*y).a>1){leaves[0]++;return;}
 Out v=test(l,y,g,mode);
 if(v.drop){leaves[1]++;return;}
 I f=v.f.x,D=v.D.x;
 if(v.valid){
   if(mode==4 && f.b<0){leaves[2]++;return;}
   if(mode==0 && v.f.y.b<0){leaves[3]++;return;}
   if(mode==3 && v.D.l.b<0){leaves[4]++;return;}
   if(mode==2 && v.f.l.a>0 && v.D.l.b<0){leaves[5]++;return;}
   auto ok=[&](I a,I b){
    if(mode==0)return a.a>0||a.b<0;
    if(mode==1)return a.b<0&&b.a>.1;
    if(mode==2)return a.a>0||b.b<.1;
    return mode==3&&b.b<.1;
   };
   if(ok(f,D)){leaves[6+mode]++;return;}
   if(mode!=4){
    Out m=test(l.mid(),y.mid(),g.mid(),mode);
    if(m.valid){
      auto cen=[&](J u,J z){return z.x+u.l*(l-l.mid())+u.y*(y-y.mid())+u.k*(g-g.mid());};
      if(ok(cen(v.f,m.f),cen(v.D,m.D))){leaves[10]++;return;}
    }
   }
 }
 if(dep>100||calls>30000000){
   cerr<<"unresolved "<<mode<<" l "<<l.a<<" "<<l.b<<" y "<<y.a<<" "<<y.b<<" g "<<g.a<<" "<<g.b<<" valid "<<v.valid<<" f "<<f.a<<" "<<f.b<<" fl "<<v.f.l.a<<" fy "<<v.f.y.b<<" D "<<D.a<<" "<<D.b<<" Dl "<<v.D.l.b<<endl;
   exit(2);
 }
 double a=l.w()*(l.b>1?2/g.a:2),b=y.w()/(1+y.a),c=g.w()*(g.a<.16?7:3);
 if(a>=b&&a>=c){go(I(l.a,l.mid()),y,g,mode,dep+1);go(I(l.mid(),l.b),y,g,mode,dep+1);}
 else if(b>=c){go(l,I(y.a,y.mid()),g,mode,dep+1);go(l,I(y.mid(),y.b),g,mode,dep+1);}
 else{go(l,y,I(g.a,g.mid()),mode,dep+1);go(l,y,I(g.mid(),g.b),mode,dep+1);}
}
int main(int argc,char**argv){
 double x,w;while(cin>>x>>w)nodes.push_back({pad(x,x),pad(w,w)});
 assert(nodes.size()==400&&argc==4);
 d=atoi(argv[1]);Y=d==2?2.:1.;
 for(int i=atoi(argv[2]);i<atoi(argv[3]);i++){
   I g(i==1?51./1024:i/32.,i==21?683./1024:(i+1)/32.);
   go(0,Y,g,1);
   go(0,I(0,8),g,0);
   go(0,I(0,.125),g,4);
   go(I(0,1/Y),I(Y,64),g,3);
   go(I(0,6),I(0,Y),g,2);
   cout<<"d "<<d<<" i "<<i<<" calls "<<calls<<" leaves";
   for(long a:leaves)cout<<" "<<a;cout<<" unresolved 0"<<endl;
 }
}
