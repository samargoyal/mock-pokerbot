'''feat3.py <matches.json>: extra facts about the opponent's hand for every row of feat/<id>.npz -> feat3/<id>.npz
chance of trips or better, made-hand rank now, plain equity (no cut card, no sacrifice), hand type, board type, strength one street earlier, overcards/flush cards'''
import sys, os, json, re, numpy as np
K = os.environ.get('POKERBOTS_KIT') or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'engine-guillotine'); sys.path[:0] = [K, os.path.join(K, 'bots'), os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'bot'), os.path.dirname(os.path.abspath(__file__))]
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = HERE + r'\feat3'
def one(a):
    import pokerbot as B
    mid, m = a; F = np.load(HERE + rf'\feat\{mid}.npz')['r']; rng = np.random.default_rng(int(mid)); me = m['me']; R = np.zeros((len(F), 9), np.float32); GG = []; sm, MK = B.score_masks, B.MASK
    cards = lambda s: [B.cid(s[i:i + 2]) for i in range(0, len(s), 2)]; hn = F[:, 19].astype(int); start = np.searchsorted(hn, np.arange(len(m['H']) + 1))
    for h, hd in enumerate(m['H']):
        rows = range(start[h], start[h + 1])
        g = re.search(r'x(k|\w\w),(k|\w\w)([-+])(\w\w)', hd[3])
        if not g and (not len(rows) or F[start[h + 1] - 1, 0] == 0): continue
        oh, bd = cards(hd[2] if me == 'A' else hd[1]), cards(hd[4]); memo = {}; pe = F[start[h], 2] if len(rows) else 0
        def ex(st):
            if st in memo: return memo[st]
            if st < 3:
                b = bd[:st + 2]; live = np.array([c for c in range(52) if c not in oh and c not in b]); mb = MK[b].sum(0); mine = B.score_one(oh + b); th = sm(mb + B.pairs_of(live)); hs = B.winrate(mine, th)
                n = 150; dr = np.array([rng.permutation(live)[:7 - len(b)] for _ in range(n)]); full = mb + MK[dr[:, 2:]].sum(1); eqp = B.winrate(sm(full + MK[oh].sum(0)), sm(full + MK[dr[:, :2]].sum(1))); sg = B.rollout(oh, b, 200, rng)[1]
            else:
                o_ = g[2] if me == 'A' else g[1]; dm = B.cid(g[4]); b = [c for c in bd if c != dm] if g[3] == '-' else bd; both = g[3] == '-'; hh = [c for c in oh if both or o_ == 'k' or c != B.cid(o_)]; mine = B.score_one(hh + b); hs = float(o_ != 'k' and not both); eqp = float((g[1] if me == 'A' else g[2]) != 'k' and not both); sg = 0.
            su = [c & 3 for c in b]; mx = max(su.count(q) for q in range(4)); hc = hh if st == 3 else oh; own = max(su.count(c & 3) + sum((x & 3) == (c & 3) for x in hc) for c in hc); memo[st] = [sg, hs, eqp, (mine >> 20) / 4, (B.score_one(b) >> 20) / 4, mx / 5, own / 5]; return memo[st]
        es = {int(F[i, 0]): F[i, 2] for i in rows}
        for i in rows:
            st = int(F[i, 0])
            if st: v = ex(st); R[i, :6] = v[:6]; R[i, 8] = v[6]; R[i, 6] = es.get(st - 1, F[i, 2]); R[i, 7] = pe
        if g:
            b = [c for c in bd if c != B.cid(g[4])]; live = np.array([c for c in range(52) if c not in oh and c not in bd]); op = B.pairs_of(live); m4, m5 = MK[b].sum(0), MK[bd].sum(0); ths = sm(np.concatenate([m4 + op, m5 + op])); n = len(op); kk = B.score_one(oh + b); s2 = [B.score_one([c] + bd) for c in oh]; o_ = g[2] if me == 'A' else g[1]
            GG.append([B.winrate(kk, ths[:n]), B.winrate(max(s2), ths[n:]), kk >> 20, max(s2) >> 20, hd[0] != me, o_ != 'k', B.cid(o_) == oh[int(s2[0] >= s2[1])] if o_ != 'k' else 1, h])
    # pre-flop rows: ranks, suited, pair
    for i in np.where(F[:, 0] == 0)[0]: hd = m['H'][int(F[i, 19])]; a, b = cards(hd[2] if me == 'A' else hd[1]); hi, lo = max(a >> 2, b >> 2), min(a >> 2, b >> 2); R[i, :5] = [hi / 12, lo / 12, (a & 3) == (b & 3), hi == lo, (hi - lo) / 12]
    np.savez(rf'{OUT}\{mid}.npz', r=R, g=np.array(GG, np.float32)); return len(R)
if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); M = json.load(open(sys.argv[1])); T = [(k, m) for k, m in M.items() if os.path.exists(HERE + rf'\feat\{k}.npz') and not os.path.exists(rf'{OUT}\{k}.npz')]
    T.sort(key=lambda t: -t[1]['rt'])
    with ProcessPoolExecutor(int(os.environ.get('W', 7))) as ex:
        n = 0
        for i, c in enumerate(ex.map(one, T)): n += c
    print(len(T), 'matches', n, 'rows')
