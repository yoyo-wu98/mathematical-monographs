#include "arith.h"
bool test(I L,I g,I l,I y){
 ++calls;
 I w=power(L,g);
 if(w.a>l.b||w.b<l.a){leaves[0]++;return true;}
 l=cut(l,w.a,w.b);
 if((l*y).a>1){leaves[1]++;return true;}
 I k=d*g,h=1/(1+k),s=h,t=s*s,P,G,H,B,C;
 for(int n=0;n<=98;n++){
   I b=I(n+1)/(n+2+k);
   P=P+h;G=G+h*b;H=H+h*b*(n+2)/(n+3+k);
   B=B+h*s;C=C+h*k*(s*s+t);
   I r=1/(n+2+k);h=h*L*r;s=s+r;t=t+r*r;
 }
 I err(-1e-12,1e-12);for(I* v:{&P,&G,&H,&B,&C})*v=*v+err;
 I T,R,X,F,U0,U1,K0,K1,M,N,J;
 double a=L.mid();
 I off=lg(1+a)*phi((g*lg(1+a)).mid());
 for(const auto &n:nodes){
   I x=n.x,b=cut(L+x,x.a,510),lb=logi(b),e=lb*g,r=expi(e);
   I z=cut(r-l,0,3),q=1+y*z,qp=d==4?q*q:q*q*q,wt=n.w*qp*q;
   I shift=lb*I(phi(e.a).a,phi(e.b).b)-off;
   T=T+wt;R=R+wt*z;X=X+wt*x;F=F+wt*q*d*logi(q);
   M=M+wt*shift;N=N+wt*sq(shift);
   // z/g >= l log(1+x/L); use smooth lower integrand at L upper endpoint
   J=J+wt*logi(1+x/L.b)/q;
   I u=n.w*x*r/b*qp,u0=u*(d-1)*y,u1=u*(1+d*y*z);
   U0=U0+u0;U1=U1+u1;K0=K0+x*u0;K1=K1+x*u1;
 }
 for(I* v:{&T,&R,&X,&F,&M,&N,&J,&U0,&U1,&K0,&K1})*v=*v+I(-1e-9,1e-9);
 if(T.a<=0||P.a<=0)return false;
 I Z=L*P+T+y*R;if(Z.a<=0)return false;
 I frac=(1-l*y)*T/Z,j=k*(1-frac),D=frac*(L-j+X/T);
 if(D.b<(d==4?.54:.61)){leaves[2]++;return true;}
 I a0=1-(F-L*k*B)/Z;
 if(a0.a<=0)return false;
 I u2=(K0+2*(L-j)*U0)/T;
 I u3=K1+2*(L-j)*U1-R*u2;
 I u1=L*(2*(1+j-L)*G+L*H)/P+2*(j-L)-g*u2;
 I v1=d*(2*a0*B-C)/P+2*a0*d*y*l*J/T;
 I gain=a0.b>=d?I(a0.b):d*expi(I(a0.b)/d-1);
 I v3=2*gain*d*y*(N-sq(M)/T);
 if(u3.a>0&&v1.a>0&&(v1*u3+min(0.,u1.a)*v3).a>0){leaves[3]++;return true;}
 return false;
}
void go(I L,I g,I l,I y,int dep=0){
 if(test(L,g,l,y))return;
 if(dep>96||calls>20000000){
   cerr<<"open "<<L.a<<" "<<L.b<<" g "<<g.a<<" "<<g.b<<" l "<<l.a<<" "<<l.b<<" y "<<y.a<<" "<<y.b<<endl;exit(2);
 }
 array<I,4>a{L,g,l,y};double h[4]={L.w()/(1+L.a),12*g.w(),l.w()*2,y.w()};
 int i=max_element(h,h+4)-h;
 double r=a[i].b,m=a[i].mid();a[i].b=m;go(a[0],a[1],a[2],a[3],dep+1);
 a[i]=I(m,r);go(a[0],a[1],a[2],a[3],dep+1);
}
int main(int argc,char**argv){
 double x,w;while(cin>>x>>w)nodes.push_back({pad(x,x),pad(w,w)});
 assert((nodes.size()==1345||nodes.size()==1457)&&(argc==2));d=atoi(argv[1]);
 go(I(0,12),I(0,.125),I(.75,1.5),I(0,1.5));
 cout<<d<<" calls "<<calls<<" leaves";
 for(long a:leaves)cout<<" "<<a;
 cout<<" unresolved 0"<<endl;
}
