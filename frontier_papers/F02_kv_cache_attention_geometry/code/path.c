// CPU-only backward path. Row-major arrays; no global state.
#include <math.h>
#include <stddef.h>
int path(int n,int H,int d,int k,int local,const double *p,const double *v,
         const double *o,int *order,double *loss){
    if(k<1 || k>=n || n>512 || d<1 || d>64 || H<1 || H>7) return 1;
    int live[512]={0};
    double mass[7],mean[7][64],target[7][64];
    for(int i=0;i<n;i++) live[i]=1;
    for(int j=0;j<n*H;j++)if(!isfinite(p[j]) || p[j]<0)return 2;
    for(int j=0;j<n*d;j++)if(!isfinite(v[j]))return 3;
    for(int j=0;j<H*d;j++)if(!isfinite(o[j]))return 3;
    for(int t=0;t<n-k;t++){
        for(int h=0;h<H;h++){
            double r=0;
            for(int i=0;i<n;i++) if(live[i]) r+=p[h*n+i];
            if(!(r>0) || !isfinite(r))return 2;
            mass[h]=r;
            for(int j=0;j<d;j++)mean[h][j]=0;
            for(int i=0;i<n;i++)if(live[i]){
                double a=p[h*n+i]/r;
                for(int j=0;j<d;j++)mean[h][j]+=a*v[i*d+j];
            }
            for(int j=0;j<d;j++)target[h][j]=local?mean[h][j]:o[h*d+j];
        }
        double best=INFINITY; int pick=-1;
        for(int i=0;i<n;i++) if(live[i]){
            double cost=0;
            for(int h=0;h<H;h++){
                double w=p[h*n+i],r=mass[h]-w,sum=0;
                if(r<=mass[h]*1e-6){
                    r=0;
                    for(int l=0;l<n;l++)if(live[l] && l!=i)r+=p[h*n+l];
                    if(!(r>0) || !isfinite(r))return 2;
                    double u[64]={0};
                    for(int l=0;l<n;l++)if(live[l] && l!=i){
                        double a=p[h*n+l]/r;
                        for(int j=0;j<d;j++)u[j]+=a*v[l*d+j];
                    }
                    for(int j=0;j<d;j++){
                        double e=u[j]-target[h][j];sum+=e*e;
                    }
                }else{
                    double ratio=w/r;
                    for(int j=0;j<d;j++){
                        double m=mean[h][j];
                        double e=(m-target[h][j])+ratio*(m-v[i*d+j]);
                        sum+=e*e;
                    }
                }
                cost+=sum;
            }
            if(!isfinite(cost))return 3;
            if(cost<best){best=cost;pick=i;}
        }
        if(pick<0)return 3;
        live[pick]=0;order[t]=pick;loss[t]=best/(H*d);
    }
    return 0;
}
