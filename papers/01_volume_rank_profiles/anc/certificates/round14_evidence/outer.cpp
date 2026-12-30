#include "form.h"
// Hold y fixed in the solid; the axis derivative is in y instead.
double Dmin;
bool test(I li,I yi,I gi,int mode,int side=0){
 if(!side)++calls;
 bool axis=mode==0, rev=mode==4, proj=mode==3;
 F l=var(li,0),y=var(yi,1),g=var(gi,2),k=d*g;
 I Li=power(li,1/gi);
 if(Li.a>=12){leaves[1]++;return true;}
 if(Li.b>13)return false;
 F L(Li),beta;
 if(!axis&&!rev&&mode!=1){
    I bi=power(li,1/gi-1);
    beta=bi;
    if(li.a>0)beta=tight(expf(logf(l,li)*(1/g-1)),bi);
    L=tight(l*beta,Li);
    if(side)beta=F(side<0?bi.a:bi.b);
 }
 A Ls(L,beta/g);
 if(axis||mode==1||rev)Ls=A(0);
 Beta p=beta0(1+k,Ls,k,li.b==0?0:Li.b<=1?26:Li.b<=4?46:98);
 A T,R,X,J2,H2,J3,H3,K0,K1,B0,B1;
 double o=rev?0:d*lg(1+yi.mid()*max(0.,expi(gi*logi(1+Li)).mid()-li.mid())).mid();
 F j0(o);
 for(auto n:nodes){
    F x(n.x),base=L+x;
    I ti=cut(Li+n.x,n.x.a,510);
    F lb=logf(base,ti),a=expf(g*lb);
    F zz=tight(a-l,I(0,510));
    F corr;
    if(mode==2||proj){
        I ri=cut(Li/ti,0,1);
        corr=side?beta*F(expi((gi-1)*logi(ti))):F(power(ri,1-gi));
        if(base.range().a>0)corr=tight(beta*a/base,corr.range());
    }
    A z(zz,(mode==2||proj)?corr-1:F(0));
    A q=rev?A(y)+z:1+A(y,axis?1:0)*z;
    I qi=cut(q.x.range(),rev?power(n.x,gi).a:1,40000);
    A qp=1;
    for(int i=2;i<d;i++)qp=qp*q;
    A v=A(F(n.w))*qp*q,r=v*z;
    T=T+v;R=R+r;X=X+v*A(x);
    if(proj)continue;
    A j(d*logf(q.x,qi)-j0,rev?F(0):d*q.l/tight(q.x,qi));
    J2=J2+v*j;H2=H2+v*j*j;J3=J3+r*j;H3=H3+r*j*j;
    F frac=base.range().a>0?tight(x/base,I(0,1)):F(cut(n.x/ti,0,1));
    A m(frac*a,(g-1)*frac*corr/g);
    A m0=A(F(n.w))*m*qp;
    A v0=m0*(d-1)*(rev?A(1):A(y,axis?1:0)),v1=m0*(rev?A(y)+d*z:1+d*A(y,axis?1:0)*z);
    B0=B0+v0;B1=B1+v1;K0=K0+v0*A(x);K1=K1+v1*A(x);
 }
 for(A *p0:{&T,&R,&X,&J2,&H2,&J3,&H3,&K0,&K1,&B0,&B1}){p0->x.e+=1e-9;p0->l.e+=1e-9;}
 A ys(y,axis?1:0),ls(l,mode==2||proj?1:0),Z=rev?ys*T+R:Ls*p.m+T+ys*R;
 A frac=(rev?ys:1-ls*ys)*T/Z,jj=d*(1-frac),j=A(g)*jj;
 A D=frac*(Ls-j+X/T);
 if(mode>=2&&!rev&&d>=4&&D.x.range().b<Dmin){leaves[2]++;return true;}
 if(proj){if(D.l.range().b<0){leaves[3]++;return true;}return false;}
 A b0=rev?(ys*J2+J3)/Z:(ys*J3+J2+Ls*p.m*(p.j-o))/Z;
 A a0=1-b0;
 A u2=(K0+2*(Ls-j)*B0)/T,u3=(K1+2*(Ls-j)*B1)/R-u2;
 A u1=Ls/A(g)*(2*(1+j-Ls)*(1-p.u)+Ls*(1-2*p.u+p.v))+2*(jj-Ls/A(g))-u2;
 A v2=(H2+2*a0*J2)/T,v3=(H3+2*a0*J3)/R-v2;
 if(rev){
   if(u3.x.range().a<=0)return false;
   F r=d*F(lg(yi.b));
   if((r+p.j.x+a0.x).range().b>=0)return false;
   F low=p.h.x+2*r*p.j.x+r*r+2*a0.x*(r+p.j.x)-v2.x;
   if((u1.x*v3.x-u3.x*low).range().b<0){leaves[4]++;return true;}return false;
 }
 A v1=p.h+2*(a0-o)*p.j+o*(o-2*a0)-v2;
 A f=u1*v3-u3*v1;
 I s=f.x.range();
 if(axis&&(s.a>0||s.b<0||f.l.range().b<0)){leaves[5]++;return true;}
 if(mode==1&&s.b<0&&D.x.range().a>Dmin){leaves[6]++;return true;}
 if(mode==2){
   if(s.a>0){leaves[7]++;return true;}
   if(D.l.range().b<0&&(s.b<0||f.l.range().a>0)){leaves[8]++;return true;}
 }
 return false;
}
void go(I l,I y,I g,int mode,int dep=0){
 if(mode>=2&&mode!=4&&(l*y).a>1){leaves[0]++;return;}
 try{
   if(test(l,y,g,mode))return;
   if(d<4&&mode==2&&l.b<=.25){
     long saved[12];copy(leaves,leaves+12,saved);bool ok=false;
     try{ok=test(l,y,g,mode,-1)&&test(l,y,g,mode,1);}catch(Split&){}
     copy(saved,saved+12,leaves);if(ok){leaves[9]++;return;}
   }
 }catch(Split&){}
 if(dep>95||calls>600000){cerr<<"open "<<mode<<" "<<l.a<<" "<<l.b<<" "<<y.a<<" "<<y.b<<" "<<g.a<<" "<<g.b<<endl;exit(2);}
 double a=l.w()*(l.b>1?1/g.a:1),b=y.w()/(1+y.a),c=g.w()*3;
 if(a>=b&&a>=c){go(I(l.a,l.mid()),y,g,mode,dep+1);go(I(l.mid(),l.b),y,g,mode,dep+1);}
 else if(b>=c){go(l,I(y.a,y.mid()),g,mode,dep+1);go(l,I(y.mid(),y.b),g,mode,dep+1);}
 else{go(l,y,I(g.a,g.mid()),mode,dep+1);go(l,y,I(g.mid(),g.b),mode,dep+1);}
}
int main(int argc,char**argv){
 double x,w;while(cin>>x>>w)nodes.push_back({pad(x,x),pad(w,w)});
 assert((nodes.size()==1001||nodes.size()==1101)&&argc==6);
 d=atoi(argv[1]);I g(atof(argv[2]),atof(argv[3]));Y=atof(argv[4]);Dmin=atof(argv[5]);
 if(d<4){
   go(0,I(0,Y),g,0);go(I(0,12),I(0,Y),g,2);
 }else{
   go(0,Y,g,1);go(0,I(0,8),g,0);go(0,I(0,.125),g,4);
   go(I(0,2/Y),I(Y,64),g,3);go(I(0,4),I(0,Y),g,2);
 }
 cout<<d<<" calls "<<calls<<" leaves";for(long a:leaves)cout<<" "<<a;
 cout<<" unresolved 0"<<endl;
}
