'''score.py <files from play_matches.py>: average chips a match, with the margin of error.'''
import json,glob,sys,numpy as np
for p in sys.argv[1:]:
    x=[]
    for f in glob.glob(p):
        d=json.load(open(f)); x+=[sum((1 if m['me']=='A' else -1)*h[5] for h in m['H']) for m in (d if isinstance(d,list) else d.values())]
    x=np.array(x); print(p,len(x),'matches %+.0f +- %.0f'%(x.mean(),x.std()/len(x)**.5) if len(x) else 'none')
