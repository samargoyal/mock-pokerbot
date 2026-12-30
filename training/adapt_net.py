'''adapt_net.py <data from adapt_data> <epochs> <out>: small network that predicts what each action earns against this style of opponent, on top of the table.'''
import numpy as np, torch, sys, time, os
torch.set_num_threads(int(os.environ.get('T','4'))); fn=sys.argv[1]; EP=int(sys.argv[2]); T0=time.time(); rng=np.random.default_rng(1)
A=np.fromfile(fn,dtype=[('deal','i4'),('node','i4'),('seat','u1'),('opp','u1'),('na','u1'),('pad','u1'),('pr','u1',6),('p2','i2'),('q','f4',6)]); HANDS=float(os.environ['HANDS'])
N=np.fromfile(fn+'.nodes','f4').reshape(-1,56); n=5000000; D=np.dtype([('pre','u1',2),('fl','u1',2),('tu','u1',2),('g','u2',2),('r','u1',(2,3)),('win','i1',3)],align=True)
REAL=float(os.environ.get('REAL','.65')); PWW=float(os.environ.get('PWW','1')); WD=float(os.environ.get('WDD','.01')); LRR=float(os.environ.get('LRR','2e-3'))
A=A[(N[A['node'],0]==0)&(N[A['node'],1]>0)]; nd=N[A['node']]; o=np.argsort(A['deal']); d=np.empty(len(A),D); d[o]=np.memmap('xdeals5_train_5000000.bin',dtype=D,mode='r',shape=(n,))[A['deal'][o]]
# style: how often each opponent folds, bets and raises compared with the others in the same kind of spot
b=open(fn+'.opp','rb').read(); NP=int(np.frombuffer(b,'i4',1)[0]); O=np.frombuffer(b,'i4',offset=4).reshape(NP,28,3).astype(float); base=O.sum(0)/np.maximum(1,O.sum((0,2)))[:,None]; tot=O.sum(2); res=O-tot[:,:,None]*base
FA=lambda st:[st*7+s for s in range(2,7)]; UN=lambda st:[st*7,st*7+1]
grp=[(FA(1),0),(FA(2)+FA(3),0),(UN(1),2),(UN(2)+UN(3),2),(FA(1)+FA(2)+FA(3),2),([0,1],2),([2,3],0)]
NR=NP-int(os.environ.get('NB','0')); raw=np.stack([res[:,c,a].sum(1)/np.maximum(1,tot[:,c].sum(1)) for c,a in grp],1); mu,sd=raw[:NR].mean(0),raw[:NR].std(0); STY=np.clip((raw-mu)/sd,-2.5,2.5).astype('f4'); print('spread of the habits between opponents',sd.round(3),'decisions a match',(tot.sum(0)[[c for c,_ in grp][0]].sum()/HANDS*1000).round())
OPP=A['opp'].astype(int)+256*A['pad'].astype(int); s=A['seat'].astype(int); I=np.arange(len(A)); st=nd[:,1].astype(int); g=nd[:,4].astype(int); k=np.where((g==0)|(g==3),0,np.where((g==1)==(s==0),1,2))
EQ=[0.12,0.17,0.21,0.25,0.29,0.33,0.36,0.39,0.42,0.45,0.48,0.51,0.54,0.57,0.6,0.63,0.66,0.69,0.72,0.75,0.78,0.81,0.84,0.865,0.89,0.91,0.93,0.95,0.97]; RV=[.04,.08,.12,.16,.2,.24,.28,.32,.36,.4,.44,.48,.52,.56,.59,.62,.65,.68,.71,.74,.765,.79,.815,.84,.86,.88,.9,.92,.935,.95,.963,.975,.985,.992,.997]
mid=lambda c:(np.r_[0,c]+np.r_[c,1])/2; ME,MR=mid(EQ),mid(RV); bf=np.where(st==1,d['fl'][I,s],d['tu'][I,s]).astype(int); br=d['r'][I,s,k].astype(int); e=np.where(st==3,MR[br],ME[np.minimum(bf//6,29)]); sg=np.where(st==3,0,bf%6)/5.
KN=np.array([.15,.3,.45,.6,.7,.8,.88,.94]); hand=np.c_[e,np.maximum(0,e[:,None]-KN)*4,sg,k==1,k==2]
pr=A['pr']/255.; pr/=pr.sum(1,keepdims=True); f=nd[:,7:13]; na=A['na'].astype(int); ok=np.arange(6)[None]<na[:,None]; cat=np.where(f==0,0,np.where(f==1,1,np.where(f==9999,5,np.where(f<=65,2,np.where(f<=150,3,4))))); q=A['q'].astype('f4'); V=(pr*q).sum(1); pot=40*np.exp(nd[:,13+1]*3)*1.; 
Y=np.where(ok,(q-V[:,None])/(pot[:,None]+40),0); PC=np.zeros((len(A),6)); [np.add.at(PC,(I,cat[:,j]),pr[:,j]*ok[:,j]) for j in range(6)]
SIT=nd[:,13:52]; ST=np.eye(3)[st-1]; X=np.c_[SIT,ST,hand,PC].astype('f4'); WHO=OPP%138; NEW=os.environ.get('NEW')=='1'; te=(WHO%5==int(os.environ.get('FOLD','0'))) if NEW else A['deal']%5==0; print('inputs',X.shape,'%.0fs'%(time.time()-T0),flush=True)
class Net(torch.nn.Module):
    def __init__(z,ni,ns,h1=96,h2=48): super().__init__(); z.a=torch.nn.Linear(ni+ns,h1); z.b=torch.nn.Linear(h1,h2); z.c=torch.nn.Linear(h2,6)
    def forward(z,x): return z.c(torch.relu(z.b(torch.relu(z.a(x)))))
def fit(S,seed=1):
    torch.manual_seed(seed); XX=torch.tensor(np.c_[X,S].astype('f4')); y=torch.tensor(Y.astype('f4')); c=torch.tensor(cat); m=torch.tensor(ok); w=torch.tensor(np.minimum(1,(pot+40)/2000)**PWW,dtype=torch.float32); net=Net(X.shape[1],S.shape[1]); opt=torch.optim.AdamW(net.parameters(),lr=LRR,weight_decay=WD); tr=torch.tensor(np.where(~te)[0]); B=2048; T=EP*(len(tr)//B); t=0
    for _ in range(EP):
        p=tr[torch.randperm(len(tr))]
        for i in range(0,len(p)-B+1,B):
            j=p[i:i+B]; t+=1; opt.param_groups[0]['lr']=LRR*(1-t/T)+1e-5; o=net(XX[j]).gather(1,c[j]); L=(((o-y[j])**2*m[j]).sum(1)*w[j]).mean(); opt.zero_grad(); L.backward(); opt.step()
    with torch.no_grad(): P=net(XX).gather(1,c).numpy()
    return net,P
def score(P,nm):
    r=[]
    for beta in (1,3,8,25):
        z=np.where(ok,np.log(pr+.02)+beta*(P-np.where(ok,P,-9).max(1,keepdims=True)),-99); z=np.exp(z-z.max(1,keepdims=True))*ok; z=np.where(z<.05*z.max(1,keepdims=True),0,z); z/=z.sum(1,keepdims=True); G=((z*q).sum(1)-V)*te/(HANDS*.2)*1000; r.append('b%d '%beta+' '.join('%+.0f'%G[st==x].sum() for x in (1,2,3))+' = %+.0f (%.0f)'%(G.sum(),(G**2).sum()**.5))
    print('%-22s'%nm,' | '.join(r),'%.0fs'%(time.time()-T0),flush=True)
if __name__=='__main__':
    # what the bot would have seen: h hands into the match, each habit = its true value plus chance, pulled to average when little was seen
    pn=np.array([tot[:,c].sum()/HANDS for c,_ in grp]); bp=np.array([(O[:,c,a].sum()/tot[:,c].sum()) for c,a in grp]); C=OPP; h=rng.uniform(0,1000,len(A))
    def seen(h):
        n_=h[:,None]*pn; v=bp*(1-bp); obs=(raw-mu)[C]+rng.normal(size=(len(A),7))*np.sqrt(v/np.maximum(n_,1e-3)); return np.clip(obs*(n_/(n_+v/sd**2))/sd,-2.5,2.5).astype('f4')
    S=seen(h); net,P=fit(S); score(P,'learning as it goes')
    bal=OPP>=NR; GG=[]
    for beta in (8,25,50):
        z=np.where(ok,np.log(pr+.02)+beta*(P-np.where(ok,P,-9).max(1,keepdims=True)),-99); z=np.exp(z-z.max(1,keepdims=True))*ok; z=np.where(z<.05*z.max(1,keepdims=True),0,z); z/=z.sum(1,keepdims=True); G=((z*q).sum(1)-V)*te/(HANDS*.2)*1000; print('strength',beta,'against balanced %+.0f, against real-style %+.0f'%(G[bal].sum()/max(.01,1-REAL),G[~bal].sum()/REAL),flush=True)
    out=sys.argv[3]; w=lambda v,f:f.write(np.ascontiguousarray(v).astype('f4').tobytes())
    with open(out,'wb') as f:
        f.write(np.array([NP,X.shape[1]+7,96,48],'i4').tobytes()); w((raw-mu),f); w(sd,f); w(pn,f); w(bp,f)
        for l in (net.a,net.b,net.c): w(l.weight.detach().numpy(),f); w(l.bias.detach().numpy(),f)
    np.savez(out+'.npz',base=base,mu=mu,sd=sd,pn=pn,bp=bp,**{k:v.detach().numpy() for k,v in net.state_dict().items()})
