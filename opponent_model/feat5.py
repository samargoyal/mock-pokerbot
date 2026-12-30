'''feat5.py <matches.json>: our own strength at each opponent decision (and our keep / sacrifice strengths). -> feat5/<id>.npz r: per row; g: per keep/sacrifice row'''
import sys, os, json, re, numpy as np
K = os.environ.get('POKERBOTS_KIT') or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'engine-guillotine'); sys.path[:0] = [K, os.path.join(K, 'bots'), os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'bot'), os.path.dirname(os.path.abspath(__file__))]
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = HERE + '/feat5'
def one(a):
    import pokerbot as B
    mid, m = a; F = np.load(HERE + f'/feat/{mid}.npz')['r']; rng = np.random.default_rng(int(mid) + 9); me = m['me']; sm, MK = B.score_masks, B.MASK; PE = np.load(HERE + '/feat/pre.npy'); R = np.zeros(len(F), np.float32); GG = []; hn = F[:, 19].astype(int); start = np.searchsorted(hn, np.arange(len(m['H']) + 1)); cards = lambda s: [B.cid(s[i:i + 2]) for i in range(0, len(s), 2)]
    for h, hd in enumerate(m['H']):
        oh, bd = cards(hd[1] if me == 'A' else hd[2]), cards(hd[4]); g = re.search(r'x(k|\w\w),(k|\w\w)([-+])(\w\w)', hd[3]); memo = {}
        def eq(st):
            if st in memo: return memo[st]
            if st == 0: x, y = sorted((c >> 2 for c in oh), reverse=True); e = PE[x * 13 + y if oh[0] & 3 == oh[1] & 3 else y * 13 + x]
            elif st < 3: e = float(B.rollout(oh, bd[:st + 2], 300, rng)[0])
            else:
                ms, os_ = (g[1], g[2]) if me == 'A' else (g[2], g[1]); dm = B.cid(g[4]); both = g[3] == '-'; b = [c for c in bd if c != dm] if both else bd; hh = [c for c in oh if both or ms == 'k' or c != B.cid(ms)]; dead = set(oh) | set(bd) | ({B.cid(os_)} if os_ != 'k' else set()); live = np.array([c for c in range(52) if c not in dead]); mb = MK[b].sum(0); e = B.winrate(B.score_one(hh + b), sm(mb + (MK[live] if os_ != 'k' and not both else B.pairs_of(live))))
            memo[st] = e; return e
        for i in range(start[h], start[h + 1]): R[i] = eq(int(F[i, 0]))
        if g: b = [c for c in bd if c != B.cid(g[4])]; live = np.array([c for c in range(52) if c not in oh and c not in bd]); op = B.pairs_of(live); m4, m5 = MK[b].sum(0), MK[bd].sum(0); ths = sm(np.concatenate([m4 + op, m5 + op, m5 + MK[live]])); n = len(op); GG.append([B.winrate(B.score_one(oh + b), ths[:n]), B.winrate(max(B.score_one([c] + bd) for c in oh), ths[n:2 * n]), B.winrate(B.score_one(oh + bd), ths[2 * n:]), h])
        # the opponent's third number: how good keeping is when only we sacrifice
        if g: oo = cards(hd[2] if me == 'A' else hd[1]); live = np.array([c for c in range(52) if c not in oo and c not in bd]); GG[-1].append(B.winrate(B.score_one(oo + bd), sm(m5 + MK[live])))
    np.savez(OUT + f'/{mid}.npz', r=R, g=np.array(GG, np.float32)); return len(R)
if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); M = json.load(open(sys.argv[1])); T = [(k, m) for k, m in M.items() if os.path.exists(HERE + f'/feat/{k}.npz') and not os.path.exists(OUT + f'/{k}.npz')]
    with ProcessPoolExecutor(12) as ex: print(len(T), 'matches', sum(ex.map(one, T)), 'rows')
