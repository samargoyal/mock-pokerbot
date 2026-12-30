HANDS = np.array([(a, b) for a in range(52) for b in range(a + 1, 52)])
HMASK = MASK[HANDS].sum(axis=1)
HAS = np.zeros((52, len(HANDS)), dtype=bool)
HAS[HANDS[:, 0], np.arange(len(HANDS))] = HAS[HANDS[:, 1], np.arange(len(HANDS))] = True
_lo, _hi = HANDS[:, 0] >> 2, HANDS[:, 1] >> 2
PREB = np.where((HANDS[:, 0] & 3) == (HANDS[:, 1] & 3), _hi * 13 + _lo, _lo * 13 + _hi)
EEQ, ESG, EGK, EGS, EGO = (np.array(v, dtype=np.float32) for v in (EQ, SG, GK, GS, GO))


def singles(m5, out):
    '''Masks of the board plus each single card; cards already out just repeat the board.'''
    m = m5 + MASK
    m[out] = m5
    return m


def beats(x, y):
    '''Share of y each x beats, ties as half.'''
    y = np.sort(y)
    return (np.searchsorted(y, x, 'left') + np.searchsorted(y, x, 'right')) / (2 * max(1, len(y)))


def all_buckets(board, runs, rng):
    '''The flop or turn bucket of every two-card hand (the same features as rollout), from shared run-outs.'''
    live = np.array([c for c in range(52) if c not in board])
    eq, strong, cnt = np.zeros(len(HANDS)), np.zeros(len(HANDS)), np.zeros(len(HANDS))
    need = 5 - len(board)
    if need == 1:
        extra = rng.permutation(live)[:runs, None]
    else:
        extra = np.array([rng.choice(live, need, replace=False) for _ in range(runs)])
    rows = []
    for ex in extra:
        bd = list(board) + [int(c) for c in ex]
        idx = np.nonzero(~HAS[bd].any(axis=0))[0]
        m5 = MASK[bd].sum(axis=0)
        rows.append((idx, m5 - MASK[bd[doomed_index(bd)]] + HMASK[idx], m5 + HMASK[idx], singles(m5, bd)))
    sc = score_masks(np.concatenate([m for r in rows for m in r[1:]]))
    o = 0
    for idx, *_ in rows:
        n = len(idx)
        k, b5, one = sc[o:o + n], sc[o + n:o + 2 * n], sc[o + 2 * n:o + 2 * n + 52]
        o += 2 * n + 52
        one = one[HANDS[idx]].max(axis=1)
        sac = (one >> 20) > (k >> 20)
        ns = ~sac
        q = sac.mean()
        e = np.where(sac, q * beats(k, k[sac]) + (1 - q) * beats(one, b5[ns]), (1 - q) * beats(k, k[ns]) + q * beats(b5, one[sac]))
        same = np.where(sac, q, 1 - q)
        eq[idx] += e
        strong[idx] += same * (k >> 20 >= 3) + (1 - same) * (np.where(sac, one, b5) >> 20 >= 3)
        cnt[idx] += 1
    c = np.maximum(cnt, 1)
    return np.searchsorted(EEQ, (eq / c).astype(np.float32), 'right') * 6 + np.searchsorted(ESG, (strong / c).astype(np.float32), 'right')


def all_cut_buckets(board):
    '''The guillotine bucket of every two-card hand.'''
    k = doomed_index(board)
    live = np.array([c for c in range(52) if c not in board])
    idx = np.nonzero(~HAS[board].any(axis=0))[0]
    m5 = MASK[board].sum(axis=0)
    n = len(idx)
    sc = score_masks(np.concatenate([m5 - MASK[board[k]] + HMASK[idx], m5 + HMASK[idx], singles(m5, board)]))
    cut, full, one = sc[:n], sc[n:2 * n], sc[2 * n:]
    out = np.zeros(len(HANDS), dtype=int)
    a = np.searchsorted(EGK, beats(cut, cut).astype(np.float32), 'right')
    b = np.searchsorted(EGS, beats(one[HANDS[idx]].max(axis=1), full).astype(np.float32), 'right')
    c = np.searchsorted(EGO, beats(full, one[live]).astype(np.float32), 'right')
    out[idx] = (a * 8 + b) * 6 + c
    return out


class River:
    '''One river betting round solved with CFR+. cards[i] = (a, b), b = -1 for a player left with one card. Player 0 acts first.'''

    def __init__(self, cards, strength, pot, stack, path, sizes=(.5, 1.0), raise_sizes=(1.0,), depth=3):
        self.c, self.n, self.pot, self.stack = np.asarray(cards), len(cards), float(pot), float(stack)
        self.order = np.argsort(strength, kind='stable')
        s = np.asarray(strength)[self.order]
        self.lo, self.hi = np.searchsorted(s, s, 'left'), np.searchsorted(s, s, 'right')
        self.sc = self.c[self.order]
        self.two = (self.sc[:, 1] >= 0).astype(float)
        pos = [np.where((self.sc == k).any(1))[0] for k in range(52)]
        pos = [p for p in pos if len(p)]
        m = max(len(p) for p in pos)
        self.P = np.array([np.pad(p, (0, m - len(p)), constant_values=self.n) for p in pos])
        self.real = self.P < self.n
        st = np.append(s, np.iinfo(np.int64).max)
        self.clo = np.array([np.searchsorted(st[p], st[p], 'left') for p in self.P])
        self.chi = np.array([np.minimum(np.searchsorted(st[p], st[p], 'right'), r.sum()) for p, r in zip(self.P, self.real)])
        self.flat = self.P[self.real]
        self.nodes, self.here = [], None
        self.root = self.build(0, 0., 0., 0, sizes, raise_sizes, depth, False, path)

    def build(self, pl, mine, theirs, lvl, sizes, rs, depth, checked, path):
        '''mine / theirs: chips put in on the river by the player to act / the other one. path: what really happened from here on.'''
        i = len(self.nodes)
        self.nodes.append(None)
        if path is not None and not path:
            self.here, path = i, None
        real = path[0] if path else None
        kids, names, call = [], [], theirs - mine
        if call > 0:
            kids.append(('fold', pl, mine)); names.append('fold')
            kids.append(('show', theirs)); names.append('call')
        elif checked:
            kids.append(('show', mine)); names.append('check')
        else:
            kids.append(self.build(1 - pl, theirs, mine, lvl, sizes, rs, depth, True, path[1:] if real == 'check' else None)); names.append('check')
        if theirs < self.stack and (lvl < depth or real):
            amounts = []
            if real and real != 'check':
                amounts.append(float(real))
            if lvl < depth:
                for f in tuple(sizes if lvl == 0 else rs) + (None,):
                    to = self.stack if f is None else theirs + f * (self.pot + 2 * theirs)
                    to = self.stack if to > .75 * self.stack else to
                    if all(abs(to - x) > .12 * x for x in amounts):
                        amounts.append(to)
            for to in amounts:
                on = real and real != 'check' and to == float(real)
                kids.append(self.build(1 - pl, theirs, to, lvl + 1, sizes, rs, depth, False, path[1:] if on else None)); names.append(to)
        self.nodes[i] = dict(pl=pl, kids=kids, names=names, R=np.zeros((len(kids), self.n)), S=np.zeros((len(kids), self.n)))
        return i

    # everything below works in strength order
    def showdown(self, opp, half):
        t = np.concatenate([[0.], np.cumsum(opp)])
        c = np.zeros((len(self.P), self.P.shape[1] + 1))
        np.cumsum(np.append(opp, 0.)[self.P], 1, out=c[:, 1:])
        d = np.take_along_axis(c, self.clo, 1) - c[:, -1:] + np.take_along_axis(c, self.chi, 1)
        return half * (t[self.lo] - t[-1] + t[self.hi] - np.bincount(self.flat, d[self.real], self.n))

    def alive(self, opp):
        per = np.append(opp, 0.)[self.P].sum(1, keepdims=True) * self.real
        return opp.sum() - np.bincount(self.flat, per[self.real], self.n) + opp * self.two

    def value(self, k, me, opp):
        if k[0] == 'show':
            return self.showdown(opp, self.pot / 2 + k[1])
        v = self.alive(opp) * (self.pot / 2 + k[2])
        return -v if k[1] == me else v

    def strat(self, nd, avg=False):
        q = nd['S'] if avg else nd['R']
        t = q.sum(0)
        return np.where(t > 1e-12, q / np.maximum(t, 1e-12), 1. / len(q))

    def walk(self, k, me, mine, opp, it):
        if isinstance(k, tuple):
            return self.value(k, me, opp)
        nd = self.nodes[k]
        s = self.strat(nd)
        if nd['pl'] != me:
            return sum(self.walk(c, me, mine, opp * s[a], it) for a, c in enumerate(nd['kids']))
        v = np.array([self.walk(c, me, mine * s[a], opp, it) for a, c in enumerate(nd['kids'])])
        e = (s * v).sum(0)
        nd['R'] = np.maximum(nd['R'] + v - e, 0)
        nd['S'] += it * mine * s
        return e

    def solve(self, r0, r1, iters, seconds):
        self.r = [np.asarray(r0, float)[self.order], np.asarray(r1, float)[self.order]]
        t = time.perf_counter()
        for it in range(1, iters + 1):
            for me in (0, 1):
                self.walk(self.root, me, self.r[me], self.r[1 - me], it)
            if time.perf_counter() - t > seconds:
                break
        return it


