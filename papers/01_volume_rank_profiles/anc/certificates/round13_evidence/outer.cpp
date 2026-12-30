#include "arith.h"
bool low,high; double floorD;
J logj(J z){return {logi(z.x),z.l/z.x,z.y/z.x,z.k/z.x};}
J widen(J z,double e){I a(-e,e);return z+J(a,a,a,a);}
struct Out {J f,D;bool valid=false,drop=false;};
Out test(I l0,I y0,I g0,int mode,int side=0){
 ++calls;
 bool rev=mode==4,proj=mode==3;
 J g(g0,0,0,1),l(l0,1),y(y0,0,1),k=d*g;
 I A,Beta,lam,gl,gk;
 if(high){
   if(l0.b>.625)return {};
   auto bound=[&](int n){
     if(!l0.b||!g0.b)return I(0);
     I z=expi(lg(l0.b)/g0.b);
     if(n>0)z=z/g0.b;
     if(n>1)z=z/g0.b;
     return I(0,z.b);
   };
   A=bound(0);lam=bound(1);gk=bound(2);
   gl=l0.b?cut(gk/l0.b,0,1):I(0);
   Beta=gl*g0;
 }else{
   A=power(l0,I(1)/g0);
   if(A.a>=12)return {0,0,false,true};
   if(A.b>13)return {};
   Beta=power(l0,I(1)/g0-1);
   if(side)Beta=I(side<0?Beta.a:Beta.b);
   gl=Beta/g0;
 }
 J L(A,gl,0,high?I(0):-xl(A)/g0);
 J lambda(lam,high?gl:I(0));
 if(high)L.l=gl*g0;
 J P,G,H,B,C,b=1/(1+k),s=b,t=b*b;
 if(!l0.b){P=b;B=b*k*s;C=b*k*k*(s*s+t);G=b/(2+k);H=2*G/(3+k);}
 else{
  for(int n=0;n<=98;n++){
   J h=J(n+1)/(n+2+k);
   P=P+b;G=G+b*h;H=H+b*h*(n+2)/(n+3+k);
   B=B+b*k*s;C=C+b*k*k*(s*s+t);
   J r=1/(n+2+k);b=b*L*r;s=s+r;t=t+r*r;
  }
  for(J *p:{&P,&G,&H,&B,&C}) *p=widen(*p,1e-12);
 }
 I lo,hi; J T,R,X,F,O,V,W,H0,H1,K0,K1;
 // Use a fixed centering constant for the log moments throughout each box.
 I mid=expi(g0*logi(1+A))-l0;
 J offset=(rev||(high&&y0.b<=.0625))?J(0):J(d*lg(1+y0.mid()*max(0.,mid.mid())).mid());
 for(auto &node:nodes){
   I x=node.x,base=cut(A+x,x.a,510),lb=logi(base),a=expi(g0*lb);
   I zz=cut(a-l0,0,510);
   I rat=cut(A/base,0,1),dk=lb-xl(A)/base,alt=(1-rat)*lb-xl(rat);
   dk=cut(dk,alt.a,alt.b);
   I corr=power(rat,1-g0);
   if(side)corr=Beta*a/base;
   J z(zz,corr-1,0,high?I(0):a*dk);
   J q=rev?y+z:1+y*z;
   if(q.x.a<=0)return {};
   J qp=1;
   for(int j=2;j<d;j++)qp=qp*q;
   J v=J(node.w)*qp*q,r=v*z;
   T=T+v;R=R+r;X=X+v*J(x);
   if(proj)continue;
   if(high&&!rev&&y0.b<=.0625){
      lo=lo+v.x*zz/q.x;hi=hi+r.x*zz*(2+d*y0*zz);
   }
   J j=d*logj(q)-offset;
   F=F+v*j;O=O+v*j*j;V=V+r*j;W=W+r*j*j;
   // x (L+x)^(g-1), using its regular derivatives
   I frac=cut(x/base,0,1);
   J m(frac*a,(g0-1)*frac*(high?gl*g0*a/base:corr/g0),0,high?I(0):frac*a*(lb-(g0-1)*(rat*lb+xl(rat))/g0));
   J h=J(node.w)*m*qp;
   J h0=h*(d-1)*(rev?J(1):y),h1=h*(rev?y+d*z:1+d*y*z);
   H0=H0+h0;H1=H1+h1;K0=K0+h0*J(x);K1=K1+h1*J(x);
 }
 for(J *p:{&T,&R,&X,&F,&O,&V,&W,&H0,&H1,&K0,&K1}) *p=widen(*p,1e-9);
 if(P.x.a<=0||T.x.a<=0||R.x.a<=0)return {};
 J Z=rev?y*T+R:L*P+T+y*R;
 if(Z.x.a<=0)return {};
 J frac=(rev?y:1-l*y)*T/Z,j0=d*(1-frac),j=g*j0;
 J D=frac*(L-j+X/T);
 if(proj)return {0,D,true};
 J b0=rev?(y*F+V)/Z:(y*V+F-L*(B+P*offset))/Z;
 J a0=1-b0;
 J u2=(K0+2*(L-j)*H0)/T,u3=(K1+2*(L-j)*H1)/R-u2;
 J u1=(high?lambda:L/g)*(2*(1+j-L)*G+L*H)/P+2*(j0-(high?lambda:L/g))-u2;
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
 if(high && y0.b<=.0625 && a0.x.a>0){
    // use unshifted scores, prefix strictly negative; 0<=V3-V2<= y times a bound
    I a=a0.x,T0=T.x;
    if((2*a*B.x-C.x).a>0 || (a.a>.6 && A.b<.001)){
      I lower=2*a*d*(lo+I(-1e-9,1e-9))/T0;
      I upper=d*(hi+I(-1e-9,1e-9))*I(max(1.,a.b))/R.x;
      if(u3.x.a>0 && (u3.x*lower+I(min(0.,u1.x.a))*upper).a>0)
        return {J(1),D,true};
    }
 }
 v1=(C-2*(a0-offset)*B)/P+offset*(offset-2*a0)-v2;
 return {u1*v3-u3*v1,D,true};
}
void go(I l,I y,I g,int mode,int dep=0){
 if(mode>=2&&mode!=4&&(l*y).a>1){leaves[0]++;return;}
 Out v=test(l,y,g,mode);
 if(v.drop){leaves[1]++;return;}
 I f=v.f.x,D=v.D.x;
 if(v.valid){
   if(mode==4 && f.b<0){leaves[2]++;return;}
   if(mode==0 && v.f.y.b<0){leaves[3]++;return;}
   if(mode==3 && v.D.l.b<0){leaves[4]++;return;}
   auto orient=[&](Out o){return o.valid&&o.D.l.b<0&&(o.f.l.a>0||f.b<0);};
   if(mode==2&&orient(v)){leaves[5]++;return;}
   auto ok=[&](I a,I b){
    if(mode==0)return a.a>0||a.b<0;
    if(mode==1)return a.b<0&&b.a>floorD;
    if(mode==2)return a.a>0||(!low&&b.b<floorD);
    return mode==3&&b.b<floorD;
   };
   if(ok(f,D)){leaves[6+mode]++;return;}
   if(mode!=4&&!high){
    Out m=test(l.mid(),y.mid(),g.mid(),mode);
    if(m.valid){
      auto cen=[&](J u,J z){return z.x+u.l*(l-l.mid())+u.y*(y-y.mid())+u.k*(g-g.mid());};
      if(ok(cen(v.f,m.f),cen(v.D,m.D))){leaves[10]++;return;}
    }
   }
   if(low&&mode==2&&l.b<=.25&&orient(test(l,y,g,mode,-1))&&orient(test(l,y,g,mode,1))){leaves[11]++;return;}
 }
 if(dep>110||calls>60000000){
   cerr.precision(14);cerr<<"unresolved "<<mode<<" l "<<l.a<<" "<<l.b<<" y "<<y.a<<" "<<y.b<<" g "<<g.a<<" "<<g.b<<" valid "<<v.valid<<" f "<<f.a<<" "<<f.b<<" fl "<<v.f.l.a<<" fy "<<v.f.y.b<<" D "<<D.a<<" "<<D.b<<" Dl "<<v.D.l.b<<endl;exit(2);
 }
 double a=l.w()*(l.b>1?2/g.a:2),b=y.w()/(1+y.a),c=g.w()*(high?10:3);
 if(a>=b&&a>=c){go(I(l.a,l.mid()),y,g,mode,dep+1);go(I(l.mid(),l.b),y,g,mode,dep+1);}
 else if(b>=c){go(l,I(y.a,y.mid()),g,mode,dep+1);go(l,I(y.mid(),y.b),g,mode,dep+1);}
 else{go(l,y,I(g.a,g.mid()),mode,dep+1);go(l,y,I(g.mid(),g.b),mode,dep+1);}
}
int main(int argc,char**argv){
 double x,w;while(cin>>x>>w)nodes.push_back({pad(x,x),pad(w,w)});
 assert(nodes.size()==1001&&argc==4);
 d=atoi(argv[1]);int band=atoi(argv[2]),i=atoi(argv[3]);low=band==1;high=band==2;
 I g=low?I(max(682./1024,i/32.),(i+1)/32.):high?I(i/128.,min((i+1)/128.,52./1024)):I(255./1024,257./1024);
 Y=d==2?2:d==3?1.0625:d==4?.5625:.40625;
 floorD=d==2?.3125:d==3?.4375:d==4?.5:.5625;
 if(low){
   double H=d==2?4:2;
   go(0,I(0,H),g,0);go(I(0,12),I(0,H),g,2);
 }else{
   go(0,Y,g,1);go(0,I(0,8),g,0);go(0,I(0,.125),g,4);
   go(I(0,high?.625:1/Y),I(Y,64),g,3);
   go(I(0,high?.625:2),I(0,Y),g,2);
 }
 cout<<d<<" "<<band<<" "<<i<<" calls "<<calls<<" leaves";
 for(long a:leaves)cout<<" "<<a;
 cout<<" unresolved 0"<<endl;
}
