'''feat.py <matches.json>: every opponent decision in every complete match -> model/feat/<id>.npz (kept, so new matches are added quickly).
row: street, spot, strength, action (0 fold, 1 check/call, 2 raise), size, facing a bet, 11 situation numbers, z1, z2, hand number'''
import sys, os, json, re, math
from concurrent.futures import ProcessPoolExecutor
K = os.environ.get('POKERBOTS_KIT') or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'engine-guillotine'); sys.path[:0] = [K, os.path.join(K, 'bots'), os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'bot')]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'feat')
def one(a):
    import numpy as np, pokerbot as B
    mid, m, PE = a; rng = np.random.default_rng(int(mid)); me = m['me']; opp = 'B' if me == 'A' else 'A'; R = []
    cards = lambda s: [B.cid(s[i:i + 2]) for i in range(0, len(s), 2)]
    for hn, h in enumerate(m['H']):
        oh, bd = cards(h[2] if me == 'A' else h[1]), cards(h[4]); g = re.search(r'x(k|\w\w),(k|\w\w)([-+])(\w\w)', h[3]); memo = {}
        def eq(st):
            if st in memo: return memo[st]
            if st == 0:
                x, y = sorted((c >> 2 for c in oh), reverse=True); e = PE[x * 13 + y if oh[0] & 3 == oh[1] & 3 else y * 13 + x]
            elif st < 3: e = float(B.rollout(oh, bd[:st + 2], 300, rng)[0])
            else:
                os_, ms = (g[2], g[1]) if me == 'A' else (g[1], g[2]); dm = B.cid(g[4]); b, hh, gone, single = bd, oh, [], False
                if g[3] == '-': b = [c for c in bd if c != dm]; gone = [dm]
                else:
                    if os_ != 'k': x = B.cid(os_); hh = [c for c in oh if c != x]; gone.append(x)
                    if ms != 'k': single = True; gone.append(B.cid(ms))
                live = np.array([c for c in range(52) if c not in hh and c not in b and c not in gone])
                e = float(B.winrate(B.score_one(hh + b), B.score_masks(B.MASK[b].sum(axis=0) + (B.MASK[live] if single else B.pairs_of(live)))))
            memo[st] = e; return e
        btn = h[0]; st = 0; put = {'A': 10 if btn == 'A' else 20, 'B': 20 if btn == 'A' else 10}; prev = 0; tot = {'A': 0, 'B': 0}; z1 = z2 = 0.
        for s in h[3].split('/'):
            if s[:1] == 'x': st = 3; continue
            base = {'A': 0, 'B': 0} if st == 0 else dict(put); ps = 40 if st == 0 else put['A'] + put['B']; bs = dict(tot)
            pl = btn if st == 0 else ('B' if btn == 'A' else 'A'); ag = lvl = 0; z = 0.; i = 0
            for t in re.findall(r'f|k|c|r\d+', s):
                o = 'B' if pl == 'A' else 'A'; cost = put[o] - put[pl]; pot = put['A'] + put['B']; to = nz = 0
                if t[0] == 'r': to = base[pl] + int(t[1:]); nz = (to - put[o]) / (pot + cost)
                if pl == opp:
                    if st == 0: sp = 5 if put[o] >= 3000 else 0 if cost == 10 and lvl == 0 else 1 if lvl == 0 else 2 if lvl == 1 and put[o] <= 100 else 3 if lvl == 2 else 4
                    else: sp = (0 if i == 0 else 1) if lvl == 0 else 6 if put[o] >= 3000 and z > .65 else (2 if z <= .65 else 3 if z <= 1.4 else 4) if lvl == 1 else 5
                    R.append([st, sp, eq(st), 0 if t == 'f' else 1 if t[0] != 'r' else 2, 99 if to >= 5000 else nz, cost > 0, pl == btn, math.log(ps / 40) / 3, cost > 0,
                              math.log(1 + z) if cost > 0 else 0, lvl / 2, put[o] >= 3000, bs[o] / 3, bs[pl] / 3, prev == 2, prev == 1, tot[pl] > bs[pl], min(2.5, z1), min(2.5, z2), hn])
                if t[0] == 'r': z = nz; put[pl] = to; ag = 1 if pl == me else 2; tot[pl] += 1; lvl += 1
                elif t != 'f': put[pl] = put[o]
                pl = o; i += 1
            prev = ag
            if st > 0: z2 = z1; z1 = math.log(1 + z) if ag else 0.
            if st < 3: st += 1
    np.savez(os.path.join(OUT, mid + '.npz'), r=np.array(R, dtype=np.float32)); return len(R)
def pre():
    import numpy as np, pokerbot as B
    f = os.path.join(OUT, 'pre.npy')
    if os.path.exists(f): return np.load(f)
    # the trainer's own pre-flop strength: both keep their cards and the top board card is cut
    rng = np.random.default_rng(5); E = np.full(169, .5); n = 60000
    for x in range(13):
        for y in range(x + 1):
            for suited in ((1, 0) if x != y else (0,)):
                h = [x * 4, y * 4 + (0 if suited else 1)]; live = np.array([c for c in range(52) if c not in h])
                d = live[np.argsort(rng.random((n, 50)), axis=1)[:, :7]]; bd = d[:, 2:]; k = np.argmax(bd >> 2, axis=1)
                m = B.MASK[bd].sum(axis=1) - B.MASK[bd[np.arange(n), k]]; mine = B.score_masks(m + B.MASK[h].sum(axis=0)); th = B.score_masks(m + B.MASK[d[:, :2]].sum(axis=1))
                E[x * 13 + y if suited else y * 13 + x] = (mine > th).mean() + .5 * (mine == th).mean()
    np.save(f, E); return E
if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); M = json.load(open(sys.argv[1], encoding='utf-8')); PE = pre()
    todo = [(k, m, PE) for k, m in M.items() if m['ok'] and m.get('opp') and m.get('rt') and not os.path.exists(os.path.join(OUT, k + '.npz'))][:int(sys.argv[2]) if len(sys.argv) > 2 else None]
    import time; t = time.time()
    with ProcessPoolExecutor(int(os.environ.get('W', 3))) as ex: n = sum(ex.map(one, todo, chunksize=2))
    print(len(todo), 'matches', n, 'decisions %.0fs' % (time.time() - t)); print('AA %.3f 72o %.3f' % (PE[12 * 13 + 12], PE[0 * 13 + 5]))
