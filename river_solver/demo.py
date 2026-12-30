'''demo.py: the solver on its own. Solves one river betting round (CFR+, numpy) for two weighted ranges of two-card hands.
Run it to measure speed and how close to unbeatable the answer is.'''
import time
import numpy as np


class River:
    '''strength[i]: value of hand i (higher wins). cards[i] = (a, b). Player 0 acts first. pot: chips in the middle, stack: chips behind.'''

    def __init__(self, cards, strength, pot, stack, sizes=(.5, 1.0), raise_sizes=(1.0,), depth=3):
        self.c, self.n, self.pot, self.stack = np.asarray(cards), len(cards), float(pot), float(stack)
        self.order = np.argsort(strength, kind='stable')
        s = np.asarray(strength)[self.order]
        self.lo, self.hi = np.searchsorted(s, s, 'left'), np.searchsorted(s, s, 'right')
        self.sc = self.c[self.order]
        # per card: positions (in strength order) of the hands holding it, to take out blocked hands
        self.pos = [np.where((self.sc == k).any(1))[0] for k in range(52)]
        self.pos = [p for p in self.pos if len(p)]
        m = max(len(p) for p in self.pos)
        self.P = np.array([np.pad(p, (0, m - len(p)), constant_values=self.n) for p in self.pos])
        self.real = self.P < self.n
        st = np.append(s, np.inf)
        self.clo = np.array([np.searchsorted(st[p], st[p], 'left') for p in self.P])
        self.chi = np.array([np.minimum(np.searchsorted(st[p], st[p], 'right'), r.sum()) for p, r in zip(self.P, self.real)])
        self.nodes = []
        self.root = self.build(0, 0., 0., 0, sizes, raise_sizes, depth, False)

    def build(self, pl, mine, theirs, lvl, sizes, rs, depth, checked):
        '''mine / theirs: chips put in on the river by the player to act / the other one.'''
        i = len(self.nodes)
        self.nodes.append(None)
        kids, names, call = [], [], theirs - mine
        if call > 0:
            kids.append(('fold', pl, mine)); names.append('fold')
            kids.append(('show', theirs)); names.append('call')
        elif checked:
            kids.append(('show', mine)); names.append('check')
        else:
            kids.append(self.build(1 - pl, theirs, mine, lvl, sizes, rs, depth, True)); names.append('check')
        if lvl < depth and theirs < self.stack:
            tried = set()
            for f in tuple(sizes if lvl == 0 else rs) + (None,):
                to = self.stack if f is None else theirs + f * (self.pot + 2 * theirs)
                to = self.stack if to > .75 * self.stack else to
                if to in tried:
                    continue
                tried.add(to)
                kids.append(self.build(1 - pl, theirs, to, lvl + 1, sizes, rs, depth, False)); names.append('to %d' % to)
        self.nodes[i] = dict(pl=pl, kids=kids, names=names, R=np.zeros((len(kids), self.n)), S=np.zeros((len(kids), self.n)))
        return i

    # everything below works in strength order
    def showdown(self, opp, half):
        t = np.concatenate([[0.], np.cumsum(opp)])
        win, lose = t[self.lo], t[-1] - t[self.hi]
        o = np.append(opp, 0.)[self.P]
        c = np.concatenate([np.zeros((len(o), 1)), np.cumsum(o, 1)], 1)
        w = np.take_along_axis(c, self.clo, 1)
        l = c[:, -1:] - np.take_along_axis(c, self.chi, 1)
        d = np.bincount(self.P[self.real], ((w - l) * self.real)[self.real], self.n)
        return half * (win - lose - d)

    def alive(self, opp):
        o = np.append(opp, 0.)[self.P]
        per = o.sum(1, keepdims=True) * self.real
        return opp.sum() - np.bincount(self.P[self.real], per[self.real], self.n) + opp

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

    def best(self, k, me, opp):
        if isinstance(k, tuple):
            return self.value(k, me, opp)
        nd = self.nodes[k]
        if nd['pl'] != me:
            s = self.strat(nd, True)
            return sum(self.best(c, me, opp * s[a]) for a, c in enumerate(nd['kids']))
        return np.max([self.best(c, me, opp) for c in nd['kids']], 0)

    def solve(self, r0, r1, iters=100, seconds=None):
        self.r = [np.asarray(r0, float)[self.order], np.asarray(r1, float)[self.order]]
        t = time.perf_counter()
        for it in range(1, iters + 1):
            for me in (0, 1):
                self.walk(self.root, me, self.r[me], self.r[1 - me], it)
            if seconds and time.perf_counter() - t > seconds:
                break
        return it

    def gap(self):
        '''Chips per hand a perfect opponent would win from this answer, averaged over both seats, as a share of the pot.'''
        joint = (self.r[0] * self.alive(self.r[1])).sum()
        return sum((self.r[p] * self.best(self.root, p, self.r[1 - p])).sum() for p in (0, 1)) / joint / 2 / self.pot


if __name__ == '__main__':
    import eval7
    rng = np.random.default_rng(1)
    deck = [eval7.Card(r + s) for r in '23456789TJQKA' for s in 'cdhs']

    # check the fast showdown against a plain count
    ids = rng.permutation(52)
    board, live = ids[:5], np.sort(ids[5:])
    C = np.array([(a, b) for i, a in enumerate(live) for b in live[i + 1:]])
    st = np.array([eval7.evaluate([deck[a], deck[b]] + [deck[x] for x in board]) for a, b in C])
    g = River(C, st, 100, 400)
    w = rng.random(len(C))[g.order]
    s = st[g.order]
    ok = ~((g.sc[:, None, :, None] == g.sc[None, :, None, :]).any((2, 3)))
    slow = ((np.sign(s[:, None] - s[None, :]) * ok) * w[None, :]).sum(1)
    print('showdown matches a plain count:', np.allclose(slow, g.showdown(w, 1.)), '| blocked hands:', np.allclose((ok * w[None, :]).sum(1), g.alive(w)))

    for pot, stack in ((800, 4600), (2000, 4000), (4000, 3000)):
        for iters in (25, 50, 100, 200):
            g = River(C, st, pot, stack)
            t = time.perf_counter()
            g.solve(rng.random(len(C)), rng.random(len(C)), iters)
            t = time.perf_counter() - t
            print('pot %d stack %d: %d spots, %d rounds, %.0f ms, beatable by %.2f%% of the pot' % (pot, stack, len(g.nodes), iters, t * 1000, 100 * g.gap()))
