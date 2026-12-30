// Plays a strategy against the opponent models and records what every action would have earned. Input for adapt_net.py.
// usage: adapt_data <seconds> <threads> <strategy.bin> <out> 0 [more strategies to play against]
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
static float*Rg,*Av;static D*Deals;static int ND;static volatile LONG iters=0;static double t_end;
static double now(){return GetTickCount()/1000.0;}
static inline int bucket(const Nd*n,const D*d,int p){switch(n->street){case 0:return d->pre[p];case 1:return d->fl[p];case 2:return d->tu[p];case 4:return d->g[p];}
 int g=n->g;int k=(g==0||g==3)?0:(g==1)==(p==0)?1:2;return d->r[p][k];}
static inline void strat(const float*r,int n,float*s){float t=0;for(int i=0;i<n;i++){s[i]=r[i]>0?r[i]:0;t+=s[i];}if(t>1e-12f)for(int i=0;i<n;i++)s[i]/=t;else for(int i=0;i<n;i++)s[i]=1.f/n;}
#define NPRE 64
#include "deep3.h"
static float PW[512];static void init_types(){float t=0,a=0;for(int i=0;i<NP;i++)t+=PWR[i];for(int i=0;i<NP;i++){a+=PWR[i]/t;PW[i]=a;}}
static int poptype(R*r){float x=rf(r);int i=0;while(i<NP-1&&x>=PW[i])i++;return i;}

static float*A_[2];static int XT; // A_[0] me, A_[1] the other bot (or null: opponent type XT)
static float*ALT[4];static void probs(const Nd*n,const D*d,int p,int who,float*s,int cl){int g=n->type==GUI,na=g?2:n->na,b=g?0:bucket(n,d,p);
 const float*AW=who&&cl>=NP?ALT[cl-NP]:A_[who]; if(!AW){if(g){s[1]=popsac2(d,p,cl,n);s[0]=1-s[1];}else popstrat(n,d,p,cl,s);return;}
 const float*a=AW+n->off+(g?(p*BG+d->g[p])*2:b*na);float t=0;for(int i=0;i<na;i++)t+=a[i];if(t<=0){for(int i=0;i<na;i++)s[i]=1.f/na;return;}
 float u=0;for(int i=0;i<na;i++){s[i]=a[i]/t;if(s[i]<.07f)s[i]=0;u+=s[i];}for(int i=0;i<na;i++)s[i]/=u;}
#define AMT(n,sc) AM(n,sc)
static __thread double CV[16],CNN[16];static double TV[64][16],TN[64][16];static double S1[64][512],S2[64][512];static long CN[64][512];static int NT;
static float ev2(int ni,int me,const D*d,int cl,float sc,float w,int st){const Nd*n=&T[ni];if(n->type==SCL)return ev2(n->ch[0],me,d,cl,sc*n->amt,w,st);
 if(n->type==FOLD){float v=AMT(n,sc);int k=st*2+(n->pl==me);if(n->pl==me)v=-v;CV[k]+=w*v;CNN[k]+=w;return v;}
 if(n->type==SHOW){int x=d->win[n->g==3?0:n->g];float a=AMT(n,sc),c=a*20,v=(me==0?x:-x)*a;int k=c<=100?8:c<=400?9:c<=1500?10:c<4000?11:12;CV[k]+=w*v;CNN[k]+=w;return v;}
 float s[6],q[2],e=0;if(n->type==GUI){probs(n,d,0,me!=0,s,cl);probs(n,d,1,me!=1,q,cl);for(int a=0;a<2;a++)for(int b=0;b<2;b++)if(s[a]*q[b]>0)e+=s[a]*q[b]*ev2(n->ch[a+2*b],me,d,cl,sc,w*s[a]*q[b],3);return e;}
 probs(n,d,n->pl,n->pl!=me,s,cl);for(int i=0;i<n->na;i++)if(s[i]>1e-4f)e+=s[i]*ev2(n->ch[i],me,d,cl,sc,w*s[i],n->street);return e;}
static DWORD WINAPI evth(LPVOID a){int k=(int)(size_t)a;memset(CV,0,sizeof CV);memset(CNN,0,sizeof CNN);for(int i=k;i<ND;i+=NT){const D*d=&Deals[i];int c=(i/NT)%NP;float w=PWR[c]>=1?1:0;double x=10.*(ev2(0,0,d,c,1,w,0)+ev2(0,1,d,c,1,w,0));S1[k][c]+=x;S2[k][c]+=x*x;CN[k][c]++;}memcpy(TV[k],CV,sizeof CV);memcpy(TN[k],CNN,sizeof CNN);return 0;}
static float*load(const char*fn){FILE*f=fopen(fn,"rb");int h[2];fread(h,4,2,f);if(h[0]!=nT||h[1]!=nI){printf("%s does not match this tree\n",fn);exit(1);}fseek(f,8+72L*nT,SEEK_SET);float*a=malloc(4L*nI);fread(a,4,nI,f);fclose(f);return a;}
static float EPS=0;
static void fastcores(void){struct{unsigned long v,c,s;}q={1,1,0};typedef int(__stdcall*F)(HANDLE,int,void*,unsigned long);F f=(F)(void*)GetProcAddress(GetModuleHandleA("kernel32.dll"),"SetProcessInformation");printf("fast cores: %s\n",f&&f(GetCurrentProcess(),4,&q,sizeof q)?"allowed":"NOT allowed");}
static inline int nd_ok(int nb,int cap){return nb<cap;}
typedef struct{int deal,node;unsigned char seat,opp,na,pad;unsigned char pr[6];short pad2;float q[6];}A_R; // 44 bytes
static A_R**BUF;static int*BN;static long long HN[64];static double ERR[64];static double TE;static u64 SEED0;
static int OC[16][512][28][3];
static int NB=0;static float BAL=.35f;static float*ALT[4];
static double nows(){return GetTickCount()/1000.;}
static DWORD WINAPI advth(LPVOID a){int k=(int)(size_t)a;R r={0x9E3779B97F4A7C15ULL*(k+3)^SEED0};for(int i=0;i<20;i++)rnd(&r);int cap=BN[k],nb=0;A_R*B=BUF[k];
 while(nd_ok(nb,cap)&&nows()<TE){int di=rn(&r,ND);const D*d=&Deals[di];int me=rnd(&r)&1,cl=NB&&rf(&r)<BAL?NP+rn(&r,NB):poptype(&r),ni=0;float sc=1;HN[k]++;
  for(;;){const Nd*n=&T[ni];if(n->type==SCL){sc*=n->amt;ni=n->ch[0];continue;}if(n->type==FOLD||n->type==SHOW)break;float s[6],q[2];
   if(n->type==GUI){probs(n,d,0,me!=0,s,cl);probs(n,d,1,me!=1,q,cl);int oa=rf(&r)>=(me==0?q[0]:s[0]);A_R*z=&B[nb++];memset(z,0,sizeof*z);z->deal=di;z->node=ni;z->seat=me;z->opp=cl&255;z->pad=cl>>8;z->na=2;float*mp=me==0?s:q,*op=me==0?q:s;for(int x=0;x<2;x++){z->pr[x]=(u8)(mp[x]*255+.5f);float v=0;for(int y=0;y<2;y++)if(op[y]>0)v+=op[y]*ev2(n->ch[me==0?x+2*y:y+2*x],me,d,cl,sc,0,3);z->q[x]=20*v;}
    int ma=rf(&r)>=mp[0];ni=n->ch[me==0?ma+2*oa:oa+2*ma];continue;}
   int p=n->pl;probs(n,d,p,p!=me,s,cl);float u=rf(&r);int x=0;while(x<n->na-1&&(u-=s[x])>=0)x++;if(p!=me)OC[k][cl][n->street*7+n->spot][n->f[x]==0?0:n->f[x]==1?1:2]++;
   if(p==me){A_R*z=&B[nb++];memset(z,0,sizeof*z);z->deal=di;z->node=ni;z->seat=me;z->opp=cl&255;z->pad=cl>>8;z->na=n->na;for(int y=0;y<n->na;y++){z->pr[y]=(u8)(s[y]*255+.5f);z->q[y]=20*ev2(n->ch[y],me,d,cl,sc,0,n->street);}
    if(rf(&r)<EPS){x=rn(&r,n->na);if(n->f[x]==0)x=rn(&r,n->na);}}
   ni=n->ch[x];}}
 BN[k]=nb;return 0;}
int main(int c,char**v){fastcores();init_eval();T=calloc(700000,sizeof(Nd));int put[2]={10,20},wg[2]={10,20};build(0,0,put,wg,0,0,0);double secs=atof(v[1]);NT=atoi(v[2]);SEED0=(u64)GetTickCount()<<24;load_rich(getenv("RICH")?getenv("RICH"):"deepa.bin,deepb.bin,deepc.bin");init_types();A_[0]=load(v[3]);A_[1]=0;for(int i=6;i<c&&NB<4;i++)ALT[NB++]=load(v[i]);ND=5000000;xdeals(ND,12,"train");if(c>5)EPS=atof(v[5]);
 BUF=malloc(64*sizeof*BUF);BN=malloc(256);int cap=(int)(secs*3000);for(int i=0;i<NT;i++){BN[i]=cap;BUF[i]=malloc((cap+64)*sizeof(A_R));if(!BUF[i]){puts("no memory");return 1;}}TE=nows()+secs;HANDLE h[64];for(int i=0;i<NT;i++)h[i]=CreateThread(0,1<<22,advth,(LPVOID)(size_t)i,0,0);WaitForMultipleObjects(NT,h,1,INFINITE);
 FILE*f=fopen(v[4],"wb");long long n=0,m=0;for(int i=0;i<NT;i++){fwrite(BUF[i],sizeof(A_R),BN[i],f);n+=BN[i];m+=HN[i];}fclose(f);char fn[200];sprintf(fn,"%s.opp",v[4]);f=fopen(fn,"wb");for(int i=1;i<NT;i++)for(int j=0;j<512*84;j++)((int*)OC[0])[j]+=((int*)OC[i])[j];int q=NP+NB;fwrite(&q,4,1,f);fwrite(OC[0],4,q*84,f);fclose(f);sprintf(fn,"%s.nodes",v[4]);f=fopen(fn,"wb");for(int i=0;i<nT;i++){Nd*x=&T[i];float z[56]={x->type,x->street,x->pl,x->na,x->g,x->spot,x->ai};for(int k=0;k<6;k++)z[7+k]=x->f[k];if(x->type==BET)situvec(x,z+13);fwrite(z,4,56,f);}fclose(f);printf("%lld hands, %lld decisions\n",m,n);return 0;}
