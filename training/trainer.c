#include <time.h>
// MCCFR trainer for Guillotine Hold'em (bucketed cards, small betting tree).
// usage: trainer <deals> <seconds> <threads> <out.bin> [share of practice against opponent models] [seconds between snapshots] [warm start .reg] [regret scale] [average scale] [thousands of iterations so far]
// environment: RICH=opponent model files, TBASE=balanced strategy mixed into the models, TMIX=how much of it per street, STRONG=1 practises only against the strongest opponents
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
typedef unsigned int u32; typedef unsigned long long u64; typedef unsigned char u8;
#define STACK 5000
// ---------- evaluator (same order as eval52)
static int POPC[8192],HI[8192],ST[8192],TOP1[8192],TOP2[8192],TOP3[8192],TOP5[8192];
static int topn(int m,int n){int out=0,k=0;for(int r=12;r>=0&&k<n;r--)if(m>>r&1){out=out<<4|(r+1);k++;}while(k<n){out<<=4;k++;}return out;}
static void init_eval(){for(int m=0;m<8192;m++){int c=0,h=-1;for(int r=0;r<13;r++)if(m>>r&1){c++;h=r;}POPC[m]=c;HI[m]=h;ST[m]=-1;
 for(int t=12;t>=4;t--)if(((m>>(t-4))&31)==31){ST[m]=t;break;} if(ST[m]<0&&(m&0x100f)==0x100f)ST[m]=3;
 TOP1[m]=topn(m,1);TOP2[m]=topn(m,2);TOP3[m]=topn(m,3);TOP5[m]=topn(m,5);}}
typedef struct{int s[4];}M;
static inline void add(M*m,int c){m->s[c&3]|=1<<(c>>2);}
static inline int eval(const M*m){int a=m->s[0],b=m->s[1],c=m->s[2],d=m->s[3],any=a|b|c|d,fl=-1;
 for(int i=0;i<4;i++)if(POPC[m->s[i]]>=5){if(ST[m->s[i]]>=0)return 8<<20|(ST[m->s[i]]+1)<<16;fl=TOP5[m->s[i]];}
 int four=a&b&c&d;if(four){int q=HI[four];return 7<<20|(q+1)<<16|TOP1[any&~(1<<q)]<<12;}
 int three=(a&b&(c|d))|(c&d&(a|b)),two=(a&b)|(c&d)|((a|b)&(c|d));
 if(three){int t=HI[three],r=two&~(1<<t);if(r)return 6<<20|(t+1)<<16|(HI[r]+1)<<12;}
 if(fl>=0)return 5<<20|fl; if(ST[any]>=0)return 4<<20|(ST[any]+1)<<16;
 if(three){int t=HI[three];return 3<<20|(t+1)<<16|TOP2[any&~(1<<t)]<<8;}
 if(two){int p=HI[two],r=two&~(1<<p);if(r){int q=HI[r];return 2<<20|(p+1)<<16|(q+1)<<12|TOP1[any&~(1<<p)&~(1<<q)]<<8;}
  return 1<<20|(p+1)<<16|TOP3[any&~(1<<p)]<<4;}
 return TOP5[any];}
// ---------- rng
typedef struct{u64 x;}R; static inline u32 rnd(R*r){r->x^=r->x<<13;r->x^=r->x>>7;r->x^=r->x<<17;return (u32)((r->x*2685821657736338717ULL)>>32);}
static inline int rn(R*r,int n){return (int)(((u64)rnd(r)*n)>>32);} static inline float rf(R*r){return rnd(r)*(1.0f/4294967296.0f);}
// ---------- buckets
static const float EQ[]={0.12,0.17,0.21,0.25,0.29,0.33,0.36,0.39,0.42,0.45,0.48,0.51,0.54,0.57,0.6,0.63,0.66,0.69,0.72,0.75,0.78,0.81,0.84,0.865,0.89,0.91,0.93,0.95,0.97};
static const float SG[]={0.05,0.12,0.22,0.4,0.75};
static const float GK[]={.12,.25,.38,.5,.62,.74,.84,.92,.97};
static const float GS[]={.15,.35,.5,.65,.78,.9,.97};
static const float GO[]={.35,.55,.72,.86,.95};
static const float RV[]={.04,.08,.12,.16,.2,.24,.28,.32,.36,.4,.44,.48,.52,.56,.59,.62,.65,.68,.71,.74,.765,.79,.815,.84,.86,.88,.9,.92,.935,.95,.963,.975,.985,.992,.997};
#define N(a) ((int)(sizeof(a)/sizeof(a[0])))
static int bin(const float*e,int n,float x){int i=0;while(i<n&&x>=e[i])i++;return i;}
#define BPRE 169
#define BF 180
#define BG 480
#define BR 36
static int doomed(const int*b){int k=0;for(int i=1;i<5;i++)if((b[i]>>2)>(b[k]>>2))k=i;return k;}
typedef struct{int s4,s5,s5b,sac;}H; // 2+4, 2+5, best 1+5, index sacrificed
static H hscore(const int*h,const int*b,int dk){H o;M m4={{0}},m5;for(int i=0;i<5;i++)if(i!=dk)add(&m4,b[i]);m5=m4;add(&m5,b[dk]);
 M a=m4;add(&a,h[0]);add(&a,h[1]);o.s4=eval(&a);a=m5;add(&a,h[0]);add(&a,h[1]);o.s5=eval(&a);
 M x=m5;add(&x,h[0]);int s0=eval(&x);x=m5;add(&x,h[1]);int s1=eval(&x);if(s0>=s1){o.s5b=s0;o.sac=1;}else{o.s5b=s1;o.sac=0;}return o;}
#define ROLL 500
static int rollbucket(const int*h,const int*b,int nb,R*r){int used[52]={0};used[h[0]]=used[h[1]]=1;for(int i=0;i<nb;i++)used[b[i]]=1;
 float w=0;int strong=0;int bd[5];for(int i=0;i<nb;i++)bd[i]=b[i];
 for(int k=0;k<ROLL;k++){int c[7],n=0;int need=2+5-nb;while(n<need){int x=rn(r,52);if(!used[x]){used[x]=1;c[n++]=x;}}
  for(int i=0;i<n;i++)used[c[i]]=0;for(int i=nb;i<5;i++)bd[i]=c[2+i-nb];int dk=doomed(bd);H m=hscore(h,bd,dk),o=hscore(c,bd,dk);
  int ms=(m.s5b>>20)>(m.s4>>20),os=(o.s5b>>20)>(o.s4>>20),x,y;
  if(ms==os){x=m.s4;y=o.s4;}else if(ms){x=m.s5b;y=o.s5;}else{x=m.s5;y=o.s5b;}
  w+=x>y?1:x==y?.5f:0;strong+=(x>>20)>=3;}
 return bin(EQ,N(EQ),w/ROLL)*6+bin(SG,N(SG),(float)strong/ROLL);}
static int prebucket(const int*h){int a=h[0]>>2,b=h[1]>>2;if(a<b){int t=a;a=b;b=t;}return (h[0]&3)==(h[1]&3)?a*13+b:b*13+a;}
typedef struct{u8 pre[2],fl[2],tu[2];unsigned short g[2];u8 r[2][3];signed char win[3];}D; // r: 0 KK,1 I sacrificed,2 opp sacrificed; win: seat0 result for 0 KK,1 seat0 sac,2 seat1 sac
static void gen(D*d,R*r){int c[9],n=0;u64 u=0;while(n<9){int x=rn(r,52);if(!(u>>x&1)){u|=1ULL<<x;c[n++]=x;}}
 int*b=c+4;int dk=doomed(b);H h[2]={hscore(c,b,dk),hscore(c+2,b,dk)};
 M m4={{0}},m5;for(int i=0;i<5;i++)if(i!=dk)add(&m4,b[i]);m5=m4;add(&m5,b[dk]);
 int list[47],nl=0;u64 bu=0;for(int i=0;i<5;i++)bu|=1ULL<<b[i];for(int x=0;x<52;x++)if(!(bu>>x&1))list[nl++]=x;
 static __thread int P4[52][52],P5[52][52],S5[52];
 for(int i=0;i<nl;i++){M x=m5;add(&x,list[i]);S5[list[i]]=eval(&x);for(int j=i+1;j<nl;j++){M a=m4;add(&a,list[i]);add(&a,list[j]);P4[list[i]][list[j]]=eval(&a);a=x;add(&a,list[j]);P5[list[i]][list[j]]=eval(&a);}}
 for(int s=0;s<2;s++){int*me=c+2*s;H*q=&h[s];d->pre[s]=prebucket(me);d->fl[s]=rollbucket(me,b,3,r);d->tu[s]=rollbucket(me,b,4,r);
  int w4=0,ws=0,nn=0,wo=0,no=0,wo2=0,no2=0;int oc=c[2*(1-s)+h[1-s].sac];
  for(int i=0;i<nl;i++){int x=list[i];if(x==me[0]||x==me[1])continue;int v=q->s5>S5[x]?2:q->s5==S5[x];wo+=v;no++;if(x!=oc){wo2+=v;no2++;}
   for(int j=i+1;j<nl;j++){int y=list[j];if(y==me[0]||y==me[1])continue;int e=P4[x][y];w4+=q->s4>e?2:q->s4==e;e=P5[x][y];ws+=q->s5b>e?2:q->s5b==e;nn++;}}
  float k=w4*.5f/nn,sv=ws*.5f/nn,o=wo*.5f/no,o2=wo2*.5f/no2;
  d->g[s]=(bin(GK,N(GK),k)*8+bin(GS,N(GS),sv))*6+bin(GO,N(GO),o);
  d->r[s][0]=bin(RV,N(RV),k);d->r[s][1]=bin(RV,N(RV),sv);d->r[s][2]=bin(RV,N(RV),o2);}
#define SG3(a,b) ((a)>(b)?1:(a)<(b)?-1:0)
 d->win[0]=SG3(h[0].s4,h[1].s4);d->win[1]=SG3(h[0].s5b,h[1].s5);d->win[2]=SG3(h[0].s5,h[1].s5b);}
// ---------- tree
enum{BET,FOLD,SHOW,GUI,SCL};static int LIM=0,LVL=0;static int FROOT[2][4][3];
typedef struct{int type,pl,na,street,g,off,ch[6];float amt;short f[6];int spot,cell;float nx[13];float ai;}Nd; // f: 0 fold, 1 check/call, else 100*pot fraction, 9999 all in
static float Z1=0,Z2=0;static int PAG=-1,PS=0,BT[2]={0,0},BS[2]={0,0};static Nd*T;static int nT=0,nI=0;static int cnt[5];
static int newn(){return nT++;}
static int build(int st,int g,int*put,int*wg,int pl,int lvl,int acted);
static int next_street(int st,int g,int*put){int n;if(st==3){n=newn();T[n].type=SHOW;T[n].g=g;T[n].amt=put[0]/20.f;return n;}
 if(st==2||put[0]>=STACK){n=newn();T[n].type=GUI;T[n].street=4;T[n].nx[0]=logf(put[0]/20.f)/5.52f;T[n].nx[1]=put[0]>=STACK;T[n].na=2;T[n].off=nI;nI+=2*BG*2;cnt[4]++;int ai=put[0]>=STACK;
  for(int a=0;a<2;a++)for(int b=0;b<2;b++){int gg=a+2*b;int k;if(ai){k=newn();T[k].type=SHOW;T[k].g=gg;T[k].amt=put[0]/20.f;}else{int w[2]={0,0};k=build(3,gg,put,w,1,0,0);}T[n].ch[gg]=k;}return n;}
 int w[2]={0,0};if(st==0&&LVL>0){int l=LVL>3?3:LVL,s=put[0],c,nom;if(l==1){c=s>70;nom=c?88:60;}else if(l==2){c=s>220;nom=c?300:170;}else{c=s>650;nom=c?900:500;}int lm=LIM;int*fr=&FROOT[lm][l][c];if(!*fr){int q[2]={nom,nom};int lv=LVL;int x=build(1,0,q,w,1,0,0);*fr=x;LVL=lv;LIM=lm;}
  n=newn();T[n].type=SCL;T[n].ch[0]=*fr;T[n].amt=(float)s/nom;T[n].f[0]=(short)(1000.f*s/nom+.5f);return n;}
 return build(st+1,0,put,w,1,0,0);}
static inline float AM(const Nd*n,float sc){float a=n->amt;if(a>=STACK/20.f-.01f)return a;a*=sc;return a>STACK/20.f?STACK/20.f:a;}
static int build(int st,int g,int*put,int*wg,int pl,int lvl,int acted){int n=newn();int sv[3]={PS,BS[0],BS[1]};if(st>0&&!acted){PS=put[0]+put[1];BS[0]=BT[0];BS[1]=BT[1];}int o=1-pl,cost=wg[o]-wg[pl];
 static const float F[4][4][5]={ // street, level, pot fractions; 99 = all in
  {{.6,1.0,1.7,99},{1.0,1.7,99},{1.0,99},{99}},
  {{.4,.9,1.8,99},{1.0,99},{99},{99}},
  {{.5,1.1,2.2,99},{1.0,99},{99},{99}},
  {{.4,.9,2.0,99},{1.0,99},{99},{99}}};
 int nb=st==0?BPRE:st==3?BR:BF;int a=0;int ch[6];short f[6];
 if(cost>0){int k=newn();T[k].type=FOLD;T[k].pl=pl;T[k].amt=put[pl]/20.f;ch[a]=k;f[a++]=0;}
 {int p[2]={put[0],put[1]},w[2]={wg[0],wg[1]};p[pl]+=cost;w[pl]+=cost;int k;
  if(st==0){LVL=lvl;if(lvl==0&&!acted)LIM=1;}if((acted&&1)||(p[pl]>=STACK)){int pg=PAG;float y1=Z1,y2=Z2;if(st<3)PAG=lvl>0?o:-1;if(st>0){Z2=Z1;Z1=lvl>0?logf(1+(float)cost/(put[0]+put[1]-cost)):0;if(Z1>2.5f)Z1=2.5f;}k=next_street(st,g,p);PAG=pg;Z1=y1;Z2=y2;}else k=build(st,g,p,w,o,lvl,1);if(st==0&&lvl==0&&!acted)LIM=0;ch[a]=k;f[a++]=1;}
 if(put[o]<STACK){int L=lvl>3?3:lvl;int pot=put[0]+put[1]+cost;int done=0;for(int i=0;i<5&&F[st][L][i]>0&&!done;i++){float fr=F[st][L][i];int add=fr>90?1<<20:(int)(fr*pot+.5f);
   if(add<20)add=20;int np=put[o]+add;int ai=0;if(np>=STACK||(np-put[pl])>0.6*(STACK-put[pl])){np=STACK;ai=1;done=1;}
   int p[2]={put[0],put[1]},w[2]={wg[0],wg[1]};w[pl]+=np-put[pl];p[pl]=np;BT[pl]++;ch[a]=build(st,g,p,w,o,lvl+1,1);BT[pl]--;f[a++]=ai?9999:(short)(fr*100+.5f);}}
 T[n].type=BET;{int cx=PAG<0?0:PAG==pl?2:1;T[n].cell=st==0?0:(cx*3+(PS<150?0:PS<500?1:2))*3+(Z1<.5f?0:Z1<.875f?1:2);if(st>0){float zz=cost>0?(float)cost/(put[0]+put[1]-cost):0;float q[13]={pl==0,logf(PS/40.f)/3,cost>0,cost>0?logf(1+zz):0,lvl*.5f,put[o]>=3000,BS[o]/3.f,BS[pl]/3.f,cx==2,cx==1,BT[pl]>BS[pl],Z1,Z2};memcpy(T[n].nx,q,52);}else{T[n].nx[0]=lvl>0&&cost>0?(float)cost/(put[0]+put[1]-cost):0;T[n].nx[1]=lvl;T[n].nx[2]=cost>0;}PS=sv[0];BS[0]=sv[1];BS[1]=sv[2];}{float z=cost>0?(float)cost/(put[0]+put[1]-cost):0;T[n].spot=st==0?(put[o]>=3000?5:lvl==0?(pl==0?0:1):lvl==1&&put[o]<=100?2:lvl==2?3:4):lvl==0?(pl==1?0:1):put[o]>=3000&&z>.65f?6:lvl==1?(z<=.65f?2:z<=1.4f?3:4):5;}T[n].ai=(float)(STACK-put[o])/(put[0]+put[1]+cost);T[n].pl=pl;T[n].na=a;T[n].street=st;T[n].g=g;T[n].off=nI;nI+=nb*a;cnt[st]++;for(int i=0;i<a;i++){T[n].ch[i]=ch[i];T[n].f[i]=f[i];}return n;}
static double*Rg,*Av;static D*Deals;static int ND;static volatile LONG iters=0;static double t_end,POPP=0;
static double now(){return (double)time(0);}
static inline int bucket(const Nd*n,const D*d,int p){switch(n->street){case 0:return d->pre[p];case 1:return d->fl[p];case 2:return d->tu[p];case 4:return d->g[p];}
 int g=n->g;int k=(g==0||g==3)?0:(g==1)==(p==0)?1:2;return d->r[p][k];}
static inline void strat(const double*r,int n,float*s){float t=0;for(int i=0;i<n;i++){s[i]=r[i]>0?r[i]:0;t+=s[i];}if(t>1e-12f)for(int i=0;i<n;i++)s[i]/=t;else for(int i=0;i<n;i++)s[i]=1.f/n;}
#define NPRE 64
#include "deep3.h"
static float PW[512];static void init_types(){float t=0,a=0;if(getenv("STRONG")){float b=0,c=0,hi=0;for(int i=0;i<NP;i++){float k=PR[i]>=2186?1:0;b+=PWR[i];PWR[i]*=k;c+=PWR[i];if(PR[i]>=2186)hi+=PWR[i];}printf("practice share against opponents rated 2250+ on todays scale: %.2f\n",hi/c);}for(int i=0;i<NP;i++)t+=PWR[i];for(int i=0;i<NP;i++){a+=PWR[i]/t;PW[i]=a;}}
static int poptype(R*r){float x=rf(r);int i=0;while(i<NP-1&&x>=PW[i])i++;return i;}
static float TOUGH=0;static float*TB=0,TF[4]={0};
static float trav(int ni,int p,const D*d,float w,R*r,int pop,float sc,float pi){const Nd*n=&T[ni];if(n->type==SCL)return trav(n->ch[0],p,d,w,r,pop,sc*n->amt,pi);
 if(n->type==FOLD)return n->pl==p?-AM(n,sc):AM(n,sc);
 if(n->type==SHOW){int g=n->g;int x=d->win[g==3?0:g];return (p==0?x:-x)*AM(n,sc);}
 float s[6];
 if(n->type==GUI){int o=1-p;double*ro=Rg+n->off+(o*BG+d->g[o])*2,*ao=Av+(ro-Rg);int oa;if(pop>=0)oa=rf(r)<popsac2(d,o,pop,n);else{strat(ro,2,s);ao[0]+=w*s[0];ao[1]+=w*s[1];oa=rf(r)>=s[0];}
  double*rp=Rg+n->off+(p*BG+d->g[p])*2;strat(rp,2,s);if(pop>=0&&pi>.002f){double*ap=Av+(rp-Rg);ap[0]+=w*pi*s[0];ap[1]+=w*pi*s[1];}float v[2];for(int a=0;a<2;a++)v[a]=trav(n->ch[p==0?a+2*oa:oa+2*a],p,d,w,r,pop,sc,pi*s[a]);float e=s[0]*v[0]+s[1]*v[1];rp[0]+=w*(v[0]-e);rp[1]+=w*(v[1]-e);return e;}
 int na=n->na;int b=bucket(n,d,n->pl);if(pop>=0&&n->pl!=p){if(TB&&n->street<=3&&rf(r)<TF[n->street]){if(rf(r)<.5f)strat(Rg+n->off+b*na,na,s);else{const float*z=TB+n->off+b*na;float t=0;for(int i=0;i<na;i++)t+=z[i];for(int i=0;i<na;i++)s[i]=t>0?z[i]/t:1.f/na;}}else if(!TB&&TOUGH>0&&n->street==3&&rf(r)<TOUGH)strat(Rg+n->off+b*na,na,s);else popstrat(n,d,n->pl,pop,s);float x=rf(r);int i=0;while(i<na-1&&(x-=s[i])>=0)i++;return trav(n->ch[i],p,d,w,r,pop,sc,pi);}double*q=Rg+n->off+b*na;strat(q,na,s);
 if(n->pl!=p){double*a=Av+(q-Rg);for(int i=0;i<na;i++)a[i]+=w*s[i];float x=rf(r);int i=0;while(i<na-1&&(x-=s[i])>=0)i++;return trav(n->ch[i],p,d,w,r,pop,sc,pi);}
 if(pop>=0&&pi>.002f){double*a=Av+(q-Rg);for(int i=0;i<na;i++)a[i]+=w*pi*s[i];}float v[6],e=0;for(int i=0;i<na;i++){v[i]=trav(n->ch[i],p,d,w,r,pop,sc,pi*s[i]);e+=s[i]*v[i];}for(int i=0;i<na;i++)q[i]+=w*(v[i]-e);return e;}
static DWORD WINAPI trth(LPVOID a){R r={0xD1B54A32D192ED03ULL*((size_t)a+3)^GetTickCount()};while(now()<t_end){float w=(iters+1000)*1e-5f;for(int k=0;k<1000;k++){const D*d=&Deals[rn(&r,ND)];for(int p=0;p<2;p++)trav(0,p,d,w,&r,rf(&r)<POPP?poptype(&r):-1,1.f,1.f);}InterlockedIncrement(&iters);}return 0;}
static void save(const char*fn){char tmp[200];sprintf(tmp,"%s.tmp",fn); FILE*f=fopen(tmp,"wb");fwrite(&nT,4,1,f);fwrite(&nI,4,1,f);for(int i=0;i<nT;i++){Nd*n=&T[i];int z[12]={n->type,n->pl,n->na,n->street,n->g,n->off};fwrite(z,4,6,f);fwrite(n->ch,4,6,f);int ff[6];for(int k=0;k<6;k++)ff[k]=n->f[k];fwrite(ff,4,6,f);}float*o=malloc(4L*nI);for(int i=0;i<nI;i++)o[i]=(float)Av[i];fwrite(o,4,nI,f);free(o);fclose(f);remove(fn);rename(tmp,fn);}
static void savereg(const char*fn){char q[200],t[200];sprintf(q,"%s.reg",fn);sprintf(t,"%s.reg.tmp",fn);FILE*f=fopen(t,"wb");int ok=f&&fwrite(&nI,4,1,f)==1&&fwrite(Rg,8,nI,f)==(size_t)nI&&fwrite(Av,8,nI,f)==(size_t)nI;if(f)ok&=fclose(f)==0;if(ok){remove(q);rename(t,q);}else puts("could not save progress");}
#include <windows.h>
static void fastcores(void){struct{unsigned long v,c,s;}q={1,1,0};typedef int(__stdcall*F)(HANDLE,int,void*,unsigned long);F f=(F)(void*)GetProcAddress(GetModuleHandleA("kernel32.dll"),"SetProcessInformation");printf("fast cores: %s\n",f&&f(GetCurrentProcess(),4,&q,sizeof q)?"allowed":"NOT allowed");}
int main(int c,char**v){fastcores();init_eval();if(c>5)POPP=atof(v[5]);if(getenv("TOUGH"))TOUGH=atof(getenv("TOUGH"));printf("river share played by our own strategy %.2f\n",TOUGH);ND=atoi(v[1]);double secs=atof(v[2]);int nt=atoi(v[3]);T=calloc(700000,sizeof(Nd));
 int put[2]={10,20},wg[2]={10,20};int root=build(0,0,put,wg,0,0,0);printf("nodes %d infoset-actions %d; bet nodes pre %d flop %d turn %d river %d gui %d root %d\n",nT,nI,cnt[0],cnt[1],cnt[2],cnt[3],cnt[4],root);fflush(stdout);
 if(ND==0)return 0;if(getenv("TBASE")){FILE*f=fopen(getenv("TBASE"),"rb");int h[2];if(!f||fread(h,4,2,f)!=2||h[0]!=nT||h[1]!=nI){puts("bad base file");return 1;}fseek(f,8+72L*nT,SEEK_SET);TB=malloc(4L*nI);if(fread(TB,4,nI,f)!=(size_t)nI)return 1;fclose(f);sscanf(getenv("TMIX"),"%f,%f,%f,%f",TF,TF+1,TF+2,TF+3);printf("opponents balanced by street %.2f %.2f %.2f %.2f\n",TF[0],TF[1],TF[2],TF[3]);}load_rich(getenv("RICH")?getenv("RICH"):"deep2.bin");init_types();Rg=calloc(nI,8);Av=calloc(nI,8);if(!Rg||!Av){puts("no memory");return 1;}
 if(c>7){FILE*f=fopen(v[7],"rb");int q=0;double a=atof(v[8]),b=atof(v[9]);if(!f||fread(&q,4,1,f)!=1||q!=nI||fread(Rg,8,nI,f)!=(size_t)nI||fread(Av,8,nI,f)!=(size_t)nI){puts("bad warm file");return 1;}fclose(f);for(int i=0;i<nI;i++){Rg[i]*=a;Av[i]=Av[i]>0?Av[i]*b:0;}iters=c>10?atoi(v[10]):0;printf("warm start from %s, first iteration %ldk\n",v[7],(long)iters);fflush(stdout);}
 HANDLE h[64];double t0=now();xdeals(ND,nt,"train");
 printf("deals %d in %.1fs\n",ND,now()-t0);fflush(stdout);t_end=now()+secs;for(int i=0;i<nt;i++)h[i]=CreateThread(0,1<<22,trth,(LPVOID)(size_t)i,0,0);{double every=c>6?atof(v[6]):0,nx=now()+every;int k=0;while(WaitForMultipleObjects(nt,h,1,1000)==WAIT_TIMEOUT)if(every>0&&now()>=nx&&now()<t_end-30){char fn2[200];sprintf(fn2,"%s.snap%d",v[4],++k);save(fn2);savereg(v[4]);printf("snapshot %d at %ldk iterations\n",k,(long)iters);fflush(stdout);nx+=every;}}printf("iterations %ldk\n",(long)iters);
 // sanity: preflop button strategy
 const char*R_="23456789TJQKA";int show[][2]={{12,12},{0,12},{5,5},{0,5},{12,11}};for(int i=0;i<5;i++){int hi=show[i][0]>show[i][1]?show[i][0]:show[i][1],lo=show[i][0]+show[i][1]-hi;int b=lo*13+hi;if(hi==lo)b=lo*13+hi;Nd*n=&T[root];double*a=Av+n->off+b*n->na,t=0;for(int k=0;k<n->na;k++)t+=a[k];printf("%c%co",R_[hi],R_[lo]);for(int k=0;k<n->na;k++)printf(" %d:%.2f",n->f[k],a[k]/t);puts("");}
 save(v[4]);savereg(v[4]);return 0;}
