// Faithful port of first_passage_labels() from neoethos-search (legacy asymmetric cost mode)
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
int main(int argc,char**argv){
  FILE*f=fopen(argv[1],"rb"); long n; if(fread(&n,8,1,f)!=1) return 1;
  double*h=malloc(8*n),*l=malloc(8*n),*c=malloc(8*n),*atr=malloc(8*n),*tr=malloc(8*n);
  if(fread(h,8,n,f)!=(size_t)n||fread(l,8,n,f)!=(size_t)n||fread(c,8,n,f)!=(size_t)n) return 1;
  long end=atol(argv[2]); if(end>n||end<=0) end=n;
  for(long i=0;i<n;i++){double pc=i?c[i-1]:c[i];double a=h[i]-l[i],b=fabs(h[i]-pc),d=fabs(l[i]-pc);tr[i]=a>b?(a>d?a:d):(b>d?b:d);}
  double s=0; for(long i=0;i<n;i++){s+=tr[i]; if(i>=14) s-=tr[i-14]; atr[i]=s/(i<13?i+1:14);}
  double sl_mult=atof(argv[3]), rr=atof(argv[4]); int hold=atoi(argv[5]); double pip=1e-4;
  printf("cost_pips  long_win  long_loss  short_win  short_loss | win%% long  short | avg_loss_barrier_pips avg_take_pips\n");
  for(int k=6;k<argc;k++){
    double cost=atof(argv[k])*pip; long up=0,dn=0,sw=0,sl=0; double mlb=0,mtk=0; long m=0;
    for(long i=0;i<end-1;i++){
      double e=c[i],a=atr[i]; if(!(a>0)) continue;
      double sd=sl_mult*a, td=rr*sd;
      double ltp=e+td+cost, lsl=e-sd+cost, stp=e-td-cost, ssl=e+sd-cost;
      mlb+=(e-lsl)/pip; mtk+=(ltp-e)/pip; m++;
      long hz=i+hold; if(hz>end-1) hz=end-1; int ld=0,sdn=0;
      for(long j=i+1;j<=hz&&!(ld&&sdn);j++){
        if(!ld){int u=h[j]>=ltp,d=l[j]<=lsl; if(u&&d) ld=1; else if(u){up++;ld=1;} else if(d){dn++;ld=1;}}
        if(!sdn){int u=l[j]<=stp,d=h[j]>=ssl; if(u&&d) sdn=1; else if(u){sw++;sdn=1;} else if(d){sl++;sdn=1;}}
      }
    }
    printf("%8.2f %9ld %10ld %10ld %11ld | %8.1f %6.1f | %10.1f %10.1f\n",atof(argv[k]),up,dn,sw,sl,100.0*up/(up+dn),100.0*sw/(sw+sl),mlb/m,mtk/m);
  }
  return 0;
}
