#include "form.h"
bool middle;
bool test(I t0,I h0,I e0,bool axis,int side=0){
 if(!side)++calls;
 F T=var(t0,0),theta=var(h0,1),eta=var(e0,2);
 I wi(expwt(t0.a,false).a,expwt(t0.b,false).b);
 I vi(min(expwt(t0.a,true).a,expwt(t0.b,true).a),
      t0.b<=1?expwt(t0.b,true).b:.368);
 F w(wi),v(vi);
 if(t0.a>1./128 && T.range().a>0){w=tight(expf(-F(1)/T),wi);v=tight(w/T,vi);}
 if(middle){ T=1;w=var(t0,0);v=w;wi=t0; }
 F H0=middle?-d*logf(w,wi):F(d);
 F gamma=1-eta,k=d*gamma,l=theta*w,c=(1-theta)*w;
 I li=cut(h0*wi,0,2);
 I bi=axis?I(0):cut(power(li,e0/(1-e0)),0,2);
 F b(bi);
 if(!axis&&li.a>0)b=tight(expf(logf(l,li)*(eta/gamma)),bi);
 F L=l*b,H=theta*v*b;
 I Li=li*bi;
 if(side)b=F(side<0?bi.a:bi.b);
 F alpha=axis?F(1):F(.125),dl=axis?0:1,dc=alpha-dl,rp=dl*b/gamma;
 A Ls(L,w*rp),Hs(H,v*rp);
 Beta p=beta0(1+k,Ls,k,32),q=beta0(k,Ls,k,32);
 F exl=expf(-L),mass=p.m.x*exl,wm=d==4?w*w*w:w*w*w*w,wd=wm*w,pm=wd*L*mass;
 F ps=d*wd*(alpha*L-w*dl*b)*mass;
 F z,j,h,a0,a1,a2,u0,u1,i0,i1,i2,o0,o1,y0,y1,y2,y3,y4;

 for(const Node& n:nodes){
   F x(n.x),t=L+x;
   I ti=cut(Li+n.x,n.x.a,510);
   F lx=logf(t,ti),r=c+expf(gamma*lx);
   I ri=cut(r.range(),max(wi.a,min(1.,n.x.a)),1000);
   F y=d*logf(r,ri),E=-eta*lx,K=-lx*phif(E);
   F W=F(n.w)*(d==4?r*r*r:r*r*r*r),V=W*K,Y0=y*y;
   F wr=r.range().a>0?tight(w/r,I(0,1)):F(I(0,1));
   z=z+W*r;j=j+W*r*y;h=h+W*r*Y0;
   a0=a0+W;a1=a1+W*t;a2=a2+W*t*t;u0=u0+W*y;u1=u1+W*Y0;
   i0=i0+V;i1=i1+V*t;i2=i2+V*t*t;o0=o0+V*y;o1=o1+V*Y0;
   y0=y0+V*wr;y1=y1+V*wr*y;y2=y2+V*wr*Y0;y3=y3+V*wr*t;y4=y4+V*wr*t*t;
 }
 F err(I(-1e-9,1e-9));
 for(F* x:{&z,&j,&h,&a0,&a1,&a2,&u0,&u1,&i0,&i1,&i2,&o0,&o1,&y0,&y1,&y2,&y3,&y4})*x=*x*exl+err;
 F Z=z+pm;if(Z.range().a<=0)return false;
 F B=(j+mass*L*wm*(w*p.j.x-H0*v))/Z;
 F V=(h+mass*H*wm*(H0*H0*v-2*H0*w*p.j.x+w*T*p.h.x))/Z-(B*B);
 F a=1+k-k*c*a0/Z,Var=(2+k)*a-k*c*a1/Z-(a*a);
 F am=(ps*(L*p.u.x-a)+w*dc*d*(a1-a*a0))/Z;
 F MP=(a*a)-Var-2*a*L*p.u.x+L*L*p.v.x,MQ=(a*a)-Var-2*a*L*q.u.x+L*L*q.v.x;
 F Am=(ps*MP+w*dc*d*(a2-2*a*a1+((a*a)-Var)*a0))/Z;
 F rb=d*wm*mass*(alpha*L-w*dl*b),g=1-B;
 F bm=(rb*(w*(g+p.j.x)-H0*v)+d*w*dc*(u0+g*a0))/Z;
 F vm=(d*wm*mass*(alpha*H-v*dl*b)*(H0*H0*v-2*H0*w*(g+p.j.x)+w*T*((g*g)-1-V+2*g*p.j.x+p.h.x))
       +d*w*dc*(u1+2*g*u0+((g*g)-1-V)*a0))/Z;
 A aa(a,am),AA(Var,Am),gg(g,-bm),VV(V,vm),G=A(T)*gg+A(-H0,d*T*alpha);
 A M=aa*aa-AA-2*aa*Ls*p.u+Ls*Ls*p.v;
 if(M.x.range().a<=0)return false;
 A m=(G*G+2*G*A(T)*p.j+A(T*T)*(p.h-1-VV))/M;
 A factor=A(k)*q.m*A(exl,-exl*w*rp);
 A C=factor*(2*G*(q.j-p.j)+A(T)*(q.h-p.h)
    -m*Hs*(Ls*(q.v-p.v)-2*aa*(q.u-p.u)));
 F NM=i2-2*a*i1+((a*a)-Var)*i0,NN=o1+2*g*o0+((g*g)-1-V)*i0;
 F R=k*(m.x*NM-T*T*NN);
 F U=C.x,sign=wd*T*U-eta*R;
 if(sign.range().a>0||(U.range().a>0&&R.range().b<=0)){leaves[0]++;return true;}
 if(!axis){
   F core=(alpha*theta-1)*b*mass*MP+(1-alpha)*exl*q.m.x*MQ;
   if(Am.range().a<=0 && !(core.range().a>0&&NM.range().a>=0) && (wd*core+(1-alpha)*eta*NM).range().a<=0)return false;
 }
 if(sign.range().b<0||(U.range().b<0&&R.range().a>=0)){leaves[1]++;return true;}
 F rho;
 if((wd*T).range().a>0&&eta.range().a>0&&eta.rad()<.25*eta.c&&w.rad()<.08*w.c)rho=eta/(wd*T);
 else if(R.range().a>0)rho=U/R;
 else if(R.range().b<0)rho=(-U)/(-R);
 else if((wd*T).range().a>0)rho=eta/(wd*T);
 else return false;
 if(rho.range().b<0){leaves[2]++;return true;}
 F Mn=-2*am*(i1-a*i0)-Am*i0+(d-1)*dc*(y4-2*a*y3+((a*a)-Var)*y0);
 F Nn=2*d*dc*(y1+g*y0)-2*bm*(o0+g*i0)-vm*i0+(d-1)*dc*(y2+2*g*y1+((g*g)-1-V)*y0);
 F edge=-2*G.x*p.j.x-T*p.h.x-m.x*H*(L*(1-p.v.x)-2*a*(1-p.u.x));
 F dot=d*alpha*U+C.l+rho*k*(T*T*Nn-m.l*NM-m.x*Mn)-d*exl*(dl-gamma*rp)*edge;
 if(dot.range().a>0){leaves[3]++;return true;}
 return false;
}
void go(I t,I theta,I e,bool axis,int dep=0){
 try{
   if(test(t,theta,e,axis))return;
   if(!axis&&theta.a==0){
     long saved[12];copy(leaves,leaves+12,saved);bool ok=false;
     try{ok=test(t,theta,e,axis,-1)&&test(t,theta,e,axis,1);}catch(Split&){}
     copy(saved,saved+12,leaves);if(ok){leaves[9]++;return;}
   }
 }catch(Split&){}
 if(dep>86||calls>3000000){cerr<<"open "<<axis<<" "<<t.a<<" "<<t.b<<" "<<theta.a<<" "<<theta.b<<" "<<e.a<<" "<<e.b<<endl;exit(2);}
 double a=t.w()*1.5,b=theta.w(),c=e.w()*6;
 if(a>=b && a>=c){go(I(t.a,t.mid()),theta,e,axis,dep+1);go(I(t.mid(),t.b),theta,e,axis,dep+1);}
 else if(b>=c){go(t,I(theta.a,theta.mid()),e,axis,dep+1);go(t,I(theta.mid(),theta.b),e,axis,dep+1);}
 else{go(t,theta,I(e.a,e.mid()),axis,dep+1);go(t,theta,I(e.mid(),e.b),axis,dep+1);}
}

int main(int argc,char**argv){
 double x,w;while(cin>>x>>w)nodes.push_back({pad(x,x),pad(w,w)});
 assert((nodes.size()==1345||nodes.size()==1457)&&argc==7);
 d=atoi(argv[1]);middle=atoi(argv[6]);
 for(int a:{1,0})go(I(atof(argv[2]),atof(argv[3])),I(0,1-a),I(atof(argv[4]),atof(argv[5])),a);
 cout<<d<<" calls "<<calls<<" leaves";
 for(long a:leaves)cout<<" "<<a;
 cout<<" unresolved 0"<<endl;
}
