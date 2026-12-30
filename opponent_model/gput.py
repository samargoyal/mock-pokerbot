'''gput.py <matches.json>: chips each player has in before keep/sacrifice, per hand (cached in gput/<id>.npy).'''
import sys, json, re, os, numpy as np
M = json.load(open(sys.argv[1])); D = os.path.dirname(os.path.abspath(__file__)) + '/gput'; os.makedirs(D, exist_ok=True)
for k, m in M.items():
    if not m['ok'] or os.path.exists(f'{D}/{k}.npy'): continue
    P = np.zeros(len(m['H']), np.int32)
    for hi, h in enumerate(m['H']):
        btn = h[0]; ot = 'B' if btn == 'A' else 'A'; put = {btn: 10, ot: 20}
        for st, q in enumerate(h[3].split('/')):
            if q[:1] == 'x': break
            base = {'A': 0, 'B': 0} if st == 0 else dict(put); pl = btn if st == 0 else ot
            for t in re.findall(r'f|k|c|r\d+', q):
                x = 'B' if pl == 'A' else 'A'
                if t[0] == 'r': put[pl] = base[pl] + int(t[1:])
                elif t == 'c' or t == 'k': put[pl] = put[x]
                pl = x
        P[hi] = max(put.values())
    np.save(f'{D}/{k}.npy', P)
print(len(os.listdir(D)))
